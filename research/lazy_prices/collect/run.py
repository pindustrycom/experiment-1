"""Collect lazy-prices similarity scores for every company in the S&P 500 at any time since 2004.

  python run.py ciks <membership_intervals.parquet> <out>          label -> SEC CIK (ciks.csv, with how each was found)
  python run.py collect <membership_intervals.parquet> <out> K N   shard K of N: rows_K.csv (one row per filing)

Shards split companies by CIK so several runners can share the work (each stays under sec.gov's rate limit on its own
IP). A company already in done_K.txt is skipped, so a rerun picks up where a timed-out run stopped.
"""
from __future__ import annotations

import json
import logging
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

import edgar
import former

log = logging.getLogger("lazy.run")
SINCE = pd.Timestamp("2004-01-01")
COLUMNS = ["cik", "form", "accn", "filed", "report", "words", "rf_words", "prev_accn", "prev_words", "cos", "jac", "sent_jac", "new_frac",
           "rf_cos", "rf_jac", "rf_sent_jac", "rf_new_frac"]


def read_rows(path: Path) -> pd.DataFrame:
    """Rows file to a table. Early runs appended batches with only the columns that batch had (always a prefix of
    COLUMNS, in order), so each line is read by its field count."""
    import csv
    recs = []
    with path.open() as f:
        for line in csv.reader(f):
            if not line or line[0] == "cik":
                continue
            recs.append(dict(zip(COLUMNS, line, strict=False)))
    df = pd.DataFrame(recs, columns=COLUMNS).replace("", None)
    num = [c for c in COLUMNS if c not in ("form", "accn", "filed", "report", "prev_accn")]
    df[num] = df[num].apply(pd.to_numeric, errors="coerce")
    return df


def load_iv(path: Path) -> pd.DataFrame:
    iv = pd.read_parquet(path)
    iv["start"], iv["end"] = pd.to_datetime(iv["start"]), pd.to_datetime(iv["end"])
    return iv[iv["end"].isna() | (iv["end"] > SINCE)].reset_index(drop=True)


def ciks(iv: pd.DataFrame, out: Path) -> pd.DataFrame:
    js = edgar.get("https://www.sec.gov/files/company_tickers.json").json()
    current = {v["ticker"].upper().replace("-", "."): int(v["cik_str"]) for v in js.values()}
    found = {}
    for t in iv.loc[iv["end"].isna(), "ticker"].unique():
        c = current.get(t.replace("-", "."))
        if c:
            found[t] = c
    gone = iv[~iv["ticker"].isin(found)]
    more, how = former.resolve(gone.assign(end=gone["end"].fillna(pd.Timestamp.today())), current, out / "cache")
    found.update(more)
    how["current_members"] = int(iv["end"].isna().sum())
    df = pd.DataFrame(sorted(found.items()), columns=["label", "cik"])
    df.to_csv(out / "ciks.csv", index=False)
    (out / "ciks_report.json").write_text(json.dumps(how, indent=1, default=str))
    log.info("CIKs for %d of %d labels; report %s", len(df), iv["ticker"].nunique(), {k: v for k, v in how.items() if k != "unmatched"})
    return df


def windows(iv: pd.DataFrame, cm: pd.DataFrame) -> dict[int, list[tuple[pd.Timestamp, pd.Timestamp]]]:
    """Filing dates that matter for each CIK: while a member (plus a month after it left)."""
    today = pd.Timestamp.today().normalize()
    m = iv.merge(cm, left_on="ticker", right_on="label")
    out: dict[int, list] = {}
    for r in m.itertuples():
        s = max(r.start, SINCE)
        e = (r.end if pd.notna(r.end) else today) + pd.Timedelta(days=31)
        out.setdefault(int(r.cik), []).append((s, e))
    return out


def collect(iv: pd.DataFrame, out: Path, shard: int, n: int, workers: int = 8) -> None:
    cm = pd.read_csv(out / "ciks.csv")
    win = windows(iv, cm)
    mine = sorted(c for c in win if c % n == shard)
    done_f, rows_f = out / f"done_{shard}.txt", out / f"rows_{shard}.csv"
    done = {int(x) for x in done_f.read_text().split()} if done_f.exists() else set()
    todo = [c for c in mine if c not in done]
    log.info("shard %d/%d: %d companies, %d left", shard, n, len(mine), len(todo))
    lock = threading.Lock()
    t0, nrows = time.time(), 0

    def one(c: int) -> int:
        try:
            rows = edgar.company(c, win[c])
        except Exception as ex:  # noqa: BLE001 - one bad company must not stop the shard
            log.warning("company %s: %s", c, ex)
            return 0
        with lock:
            if rows:
                df = pd.DataFrame(rows).reindex(columns=COLUMNS)
                df.to_csv(rows_f, mode="a", header=not rows_f.exists(), index=False)
            with done_f.open("a") as f:
                f.write(f"{c}\n")
        return len(rows)

    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(one, c) for c in todo]
        for k, fu in enumerate(as_completed(futs), 1):
            nrows += fu.result()
            if k % 10 == 0 or k == len(todo):
                log.info("shard %d: %d/%d companies, %d filings, %.0f min", shard, k, len(todo), nrows, (time.time() - t0) / 60)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    cmd, ivp, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    iv = load_iv(ivp)
    if cmd == "ciks":
        ciks(iv, out)
    elif cmd == "collect":
        collect(iv, out, int(sys.argv[4]), int(sys.argv[5]))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()

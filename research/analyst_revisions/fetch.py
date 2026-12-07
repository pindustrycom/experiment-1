"""Fetch analyst rating / price-target revision history for every S&P 500 member since 2010 (point-in-time list from
github.com/Johnbrick123/sp500-data). Runs in GitHub Actions (Yahoo is not reachable from the research sandbox).

Sources (all free):
  * Yahoo quoteSummary upgradeDowngradeHistory via yfinance: one row per broker action with its date, firm, from/to
    grade, action (up/down/main/init/reit) and, where Yahoo has it, prior and current price target.
  * Finnhub (FINNHUB_API_KEY, free tier): /stock/recommendation monthly buy/hold/sell counts; also probes
    /stock/eps-estimate and /stock/upgrade-downgrade to record whether the free tier serves them.
  * Yahoo earnings dates: consensus EPS estimate before each report and reported EPS.
Writes data/events.csv.gz, data/earnings.csv.gz, data/finnhub_rec.csv.gz, data/coverage.json.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf

OUT = Path(__file__).parent / "data"
URL = "https://github.com/Johnbrick123/sp500-data/releases/download/data/membership_intervals.parquet"


def tickers() -> pd.DataFrame:
    f = OUT / "membership_intervals.parquet"
    if not f.exists():
        f.write_bytes(requests.get(URL, timeout=60).content)
    iv = pd.read_parquet(f)
    iv["end"] = pd.to_datetime(iv["end"])
    iv = iv[iv["end"].isna() | (iv["end"] > "2010-01-01")]
    rows = []
    for lab in sorted(set(iv["ticker"])):
        m = re.match(r"^(.*)-(\d{6})$", lab)
        rows.append({"label": lab, "yahoo": m.group(1) if m else lab, "dead": m.group(2) if m else ""})
    return pd.DataFrame(rows)


def yahoo(sym: str) -> pd.DataFrame:
    for k in range(4):
        try:
            u = yf.Ticker(sym).upgrades_downgrades
            return u.reset_index() if u is not None and len(u) else pd.DataFrame()
        except Exception as ex:  # noqa: BLE001
            msg = str(ex)
            if "Too Many" in msg or "429" in msg:
                time.sleep(30 * (k + 1))
                continue
            return pd.DataFrame({"error": [msg[:120]]})
    return pd.DataFrame({"error": ["rate limited"]})


def earnings(sym: str) -> pd.DataFrame:
    """Past report dates with the consensus EPS estimate just before the report and the reported EPS (Sharma's ARS
    factor uses the standardized surprise, SUE)."""
    for k in range(3):
        try:
            e = yf.Ticker(sym).get_earnings_dates(limit=64)
            return e.reset_index() if e is not None and len(e) else pd.DataFrame()
        except Exception as ex:  # noqa: BLE001
            if "Too Many" in str(ex) or "429" in str(ex):
                time.sleep(30 * (k + 1))
                continue
            return pd.DataFrame()
    return pd.DataFrame()


def finnhub(path: str, sym: str, key: str):
    r = requests.get(f"https://finnhub.io/api/v1/{path}", params={"symbol": sym, "token": key}, timeout=30)
    if r.status_code == 429:
        time.sleep(61)
        r = requests.get(f"https://finnhub.io/api/v1/{path}", params={"symbol": sym, "token": key}, timeout=30)
    return r.status_code, (r.json() if r.headers.get("content-type", "").startswith("application/json") else r.text[:200])


def main() -> None:
    OUT.mkdir(exist_ok=True)
    tk = tickers()
    only = sys.argv[1:]  # optional subset for a quick look
    if only:
        tk = tk[tk["yahoo"].isin(only)]
    cov: dict = {"labels": len(tk)}
    frames, earn, errs = [], [], 0
    for i, r in enumerate(tk.itertuples()):
        d = yahoo(r.yahoo.replace(".", "-"))
        if "error" in d.columns:
            errs += 1
        elif len(d):
            d.insert(0, "label", r.label)
            frames.append(d)
        e = earnings(r.yahoo.replace(".", "-"))
        if len(e):
            e.insert(0, "label", r.label)
            earn.append(e)
        if i % 50 == 0:
            print(f"yahoo {i}/{len(tk)} labels, {len(frames)} with data, {errs} errors", flush=True)
        time.sleep(0.4)
    ev = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    ev.to_csv(OUT / "events.csv.gz", index=False)
    er = pd.concat(earn, ignore_index=True) if earn else pd.DataFrame()
    er.to_csv(OUT / "earnings.csv.gz", index=False)
    cov.update(earnings_labels=int(er["label"].nunique()) if len(er) else 0, earnings_rows=len(er))
    cov.update(yahoo_labels_with_data=int(ev["label"].nunique()) if len(ev) else 0, yahoo_rows=len(ev), yahoo_errors=errs,
               yahoo_columns=list(map(str, ev.columns)))
    if len(ev):
        dcol = [c for c in ev.columns if "Date" in c][0]
        dt = pd.to_datetime(ev[dcol])
        cov["yahoo_by_year"] = dt.dt.year.value_counts().sort_index().astype(int).to_dict()
        if "currentPriceTarget" in ev.columns:
            cov["pt_by_year"] = dt[ev["currentPriceTarget"].fillna(0) > 0].dt.year.value_counts().sort_index().astype(int).to_dict()

    key = os.environ.get("FINNHUB_API_KEY", "")
    if key:
        probe = {}
        for path in ("stock/eps-estimate", "stock/upgrade-downgrade", "stock/price-target", "stock/revenue-estimate"):
            s, j = finnhub(path, "AAPL", key)
            probe[path] = {"status": s, "sample": str(j)[:200]}
        cov["finnhub_probe"] = probe
        recs = []
        live = tk[tk["dead"] == ""]["yahoo"].tolist()
        for i, sym in enumerate(live):
            s, j = finnhub("stock/recommendation", sym, key)
            if s == 200 and isinstance(j, list):
                recs += j
            time.sleep(1.05)
            if i % 100 == 0:
                print(f"finnhub {i}/{len(live)}", flush=True)
        rec = pd.DataFrame(recs)
        rec.to_csv(OUT / "finnhub_rec.csv.gz", index=False)
        cov["finnhub_rec_rows"] = len(rec)
        if len(rec):
            cov["finnhub_rec_periods"] = [str(rec["period"].min()), str(rec["period"].max()), int(rec["period"].nunique())]
    (OUT / "coverage.json").write_text(json.dumps(cov, indent=1, default=str))
    print(json.dumps(cov, indent=1, default=str))


if __name__ == "__main__":
    main()

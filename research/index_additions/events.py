"""Build the S&P 500 add/drop event list with announcement dates.

Effective dates: the point-in-time membership file (github.com/Johnbrick123/sp500-data, release "data":
membership_intervals.parquet; start = first day as a member, end = first day out).

Announcement dates, two sources:
  * 2022-01 .. 2026-10: S&P DJI press releases, as parsed by github.com/dao528/Dream-Team-Final-Project
    (data/clean/spdji_sp500_actions.csv: ticker, action, effective date, release time in ET). Exact.
  * additions before 2022: a volume detector. S&P announces after the close, so the next session trades far above
    normal volume. The announcement day is the day before the highest abnormal-volume session in the 15 sessions before the
    index funds trade (E-1), abnormal = volume / median volume of the 60 sessions before that window. Its accuracy is
    measured on the 2022+ events where the true date is known (printed). Because the detector looks at the volume of
    the session after the announcement, trades on detected dates enter at that session's CLOSE, never its open.
    On 2022+ it finds the exact day for 58% of additions; when it is wrong it can land before the real announcement,
    which flatters the run-up trade (it then catches part of the jump). Deletions are too noisy (14% exact: many are
    takeovers), so pre-2022 deletions get no announcement date; their post-effective bounce test needs none.
(S&P DJI's own press site answers 403 to cloud machines, so the older releases cannot be read from here.)

    python events.py SP500_DIR SPDJI_ACTIONS_CSV OUT_CSV
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

START = "2000-01-01"
WIN = 15
BASE_N = 60


def base(t: str) -> str:
    return re.sub(r"-\d{6}$", "", t)


def detect(vol: pd.Series, idx: pd.DatetimeIndex, eff_i: int) -> int | None:
    """Index of the detected announcement day (the session before the volume spike)."""
    lo = eff_i - 1 - WIN
    if lo - BASE_N < 0:
        return None
    v = vol.iloc[lo:eff_i - 1].values  # sessions E-1-WIN .. E-2 (exclude E-1, the index-fund close)
    b = np.nanmedian(vol.iloc[lo - BASE_N:lo].values)
    if not np.isfinite(b) or b <= 0 or np.isnan(v).all():
        return None
    k = int(np.nanargmax(v / b))
    return lo + k - 1  # the spike session is lo+k; the announcement came the evening before


def build(sp: Path, act_path: Path) -> pd.DataFrame:
    iv = pd.read_parquet(sp / "membership_intervals.parquet")
    iv["start"], iv["end"] = pd.to_datetime(iv["start"]), pd.to_datetime(iv["end"])
    ev = [{"ticker": t, "kind": "add", "effective": s} for t, s in iv[["ticker", "start"]].itertuples(index=False)
          if s >= pd.Timestamp(START)]
    ev += [{"ticker": t, "kind": "drop", "effective": e} for t, e in iv[["ticker", "end"]].itertuples(index=False)
           if pd.notna(e) and e >= pd.Timestamp(START)]
    df = pd.DataFrame(ev)
    tick = sorted(set(df["ticker"]))
    px = pd.read_parquet(sp / "prices.parquet", columns=["date", "ticker", "volume"],
                         filters=[("ticker", "in", tick), ("date", ">=", pd.Timestamp("1999-01-01"))])
    vol = px.drop_duplicates(["date", "ticker"], keep="last").pivot(index="date", columns="ticker", values="volume")
    idx = vol.index
    act = pd.read_csv(act_path, parse_dates=["effective_date", "published_et"])
    act["kind"] = act["action"].map({"Addition": "add", "Deletion": "drop"})
    act = act.sort_values("published_et")
    rows = []
    for e in df.itertuples(index=False):
        r = {"ticker": e.ticker, "kind": e.kind, "effective": e.effective, "announce_true": pd.NaT,
             "announce_det": pd.NaT, "url": None}
        m = act[(act["ticker"] == base(e.ticker)) & (act["kind"] == e.kind)
                & ((act["effective_date"] - e.effective).abs() <= pd.Timedelta(days=5))]
        if len(m):
            r["announce_true"] = m["published_et"].iloc[0].normalize()
            r["url"] = m["url"].iloc[0]
        if e.ticker in vol.columns and e.kind == "add":
            i = idx.searchsorted(e.effective)
            if i < len(idx):
                k = detect(vol[e.ticker], idx, i)
                if k is not None:
                    r["announce_det"] = idx[k]
        rows.append(r)
    out = pd.DataFrame(rows)
    out["announce"] = out["announce_true"].fillna(out["announce_det"])
    out["date_source"] = np.where(out["announce_true"].notna(), "spdji",
                                  np.where(out["announce_det"].notna(), "volume", None))
    return out.sort_values(["effective", "kind", "ticker"])


def accuracy(df: pd.DataFrame, sp: Path) -> pd.DataFrame:
    """Detected vs true announcement date, in trading sessions, on the 2022+ events."""
    idx = pd.read_parquet(sp / "prices.parquet", columns=["date"], filters=[("ticker", "==", "SPY")])["date"]
    idx = pd.DatetimeIndex(sorted(idx))
    g = df.dropna(subset=["announce_true", "announce_det"]).copy()
    g["err"] = [idx.searchsorted(d) - idx.searchsorted(t) for d, t in zip(g["announce_det"], g["announce_true"])]
    return g.groupby("kind")["err"].agg(n="size", exact=lambda s: (s == 0).mean(),
                                        within1=lambda s: (s.abs() <= 1).mean(), median="median")


if __name__ == "__main__":
    sp, act, outp = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    df = build(sp, act)
    df.to_csv(outp, index=False)
    print(df.groupby(["kind", "date_source"]).size())
    print("volume detector vs S&P release dates (2022+), error in sessions:")
    print(accuracy(df, sp).round(3))

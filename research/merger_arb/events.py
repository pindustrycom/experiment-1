"""Find announced takeovers of S&P 500 members, 2009-2026, from EDGAR filings plus the announcement price jump.

A deal episode starts with a target-side merger filing (PREM14A, DEFM14A, PREM14C, DEFM14C, SC 14D9, SC 13E3, or a
SC TO-T listed under the company) by a company that is in the point-in-time S&P 500 set when the filing is made.
Filings less than a year apart are one episode. Merger proxies come weeks to months after the announcement, so the
announcement day is the largest abnormal one-day return (stock minus beta x SPY) between 130 trading days before the
first filing and 3 days after it. An episode counts as a takeover when that jump is at least MIN_JUMP: acquirers file
merger proxies too, and they do not jump. The outcome is read later from the prices: a stock that stops trading within
two years of the announcement was taken over (completed), one that keeps trading was not (broken or still pending).

    python events.py PANEL.pkl FILINGS.csv CIKS.csv MEMBERSHIP.parquet OUT.csv
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

TARGET_FORMS = ["PREM14A", "DEFM14A", "PREM14C", "DEFM14C", "SC 14D9", "SC 13E3", "SC TO-T"]
MIN_JUMP = 0.10
GAP_DAYS = 365
LOOKBACK = 130


def episodes(fil: pd.DataFrame) -> pd.DataFrame:
    fil = fil.sort_values(["ticker", "date"])
    out = []
    for t, g in fil.groupby("ticker"):
        start, last, forms = None, None, []
        for d, fm in g[["date", "form"]].itertuples(index=False):
            if start is None or (d - last).days > GAP_DAYS:
                if start is not None:
                    out.append((t, start, last, ",".join(sorted(set(forms)))))
                start, forms = d, []
            last = d
            forms.append(fm)
        out.append((t, start, last, ",".join(sorted(set(forms)))))
    return pd.DataFrame(out, columns=["ticker", "first_filing", "last_filing", "forms"])


def abnormal(adj: pd.DataFrame, spy: pd.Series) -> pd.DataFrame:
    r = adj.pct_change(fill_method=None)
    m = spy.pct_change()
    cov = r.rolling(250, min_periods=120).cov(m)
    beta = (cov.div(m.rolling(250, min_periods=120).var(), axis=0)).shift(1).clip(0, 3).fillna(1.0)
    return r - beta.mul(m, axis=0)


def main(panel: str, filings: str, ciks: str, membership: str, out: str) -> None:
    p = pd.read_pickle(panel)
    adj = p["adj"]
    f = pd.read_csv(filings, parse_dates=["date"])
    ck = pd.read_csv(ciks)
    f = f[f["form"].isin(TARGET_FORMS)].merge(ck, on="cik")
    iv = pd.read_parquet(membership)
    iv["end"] = pd.to_datetime(iv["end"]).fillna(pd.Timestamp("2100-01-01"))
    iv["start"] = pd.to_datetime(iv["start"])
    f = f.merge(iv, on="ticker")
    f = f[(f["date"] >= f["start"] - pd.Timedelta(days=30)) & (f["date"] <= f["end"] + pd.Timedelta(days=5))]
    f = f[f["ticker"].isin(adj.columns)].drop_duplicates(["ticker", "date", "form"])
    ep = episodes(f)
    ab = abnormal(adj, adj["SPY"])
    days = adj.index
    rows = []
    for e in ep.itertuples(index=False):
        s = adj[e.ticker]
        i1 = days.searchsorted(e.first_filing)
        lo, hi = max(i1 - LOOKBACK, 0), min(i1 + 3, len(days) - 1)
        w = ab[e.ticker].iloc[lo:hi + 1].dropna()
        if w.empty:
            continue
        a = w.idxmax()
        jump = float(w.max())
        last = s.last_valid_index()
        ia, il = days.get_loc(a), days.get_loc(last)
        pre = s.iloc[max(ia - 21, 0):ia].dropna()
        rows.append({
            "ticker": e.ticker, "first_filing": e.first_filing.date(), "forms": e.forms, "announce": a.date(),
            "jump_abn": round(jump, 4), "ret_day": round(float(s.loc[a] / s.iloc[ia - 1] - 1), 4) if ia > 0 else np.nan,
            "last_trade": last.date(), "days_to_last": il - ia,
            "pre_vol": round(float(pre.pct_change().std() * np.sqrt(252)), 3) if len(pre) > 5 else np.nan,
            "post_vol": round(float(s.iloc[ia + 1:ia + 22].pct_change().std() * np.sqrt(252)), 3),
        })
    ev = pd.DataFrame(rows)
    ev["takeover"] = ev["jump_abn"] >= MIN_JUMP
    end = days[-1]
    ev["outcome"] = np.where(ev["days_to_last"] <= 504, "completed",
                             np.where(pd.to_datetime(ev["last_trade"]) >= end - pd.Timedelta(days=5)
                                      if True else False, "trading", "delisted_late"))
    ev.to_csv(out, index=False)
    print(len(ev), "episodes,", int(ev["takeover"].sum()), "with a jump >=", MIN_JUMP)
    print(ev[ev["takeover"]]["outcome"].value_counts())


if __name__ == "__main__":
    main(*sys.argv[1:6])

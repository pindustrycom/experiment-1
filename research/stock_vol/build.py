"""Build the monthly panel for the S&P 500 stock-vol study from two free datasets.

    python build.py IV_CSV PIT_DIR OUT_DIR

- IV_CSV: huggingface.co/datasets/gauss314/options-IV-SP500 data_IV_USA.csv (daily, 2019-10-14 to 2023-07-28, ~3,900
  US optionable stocks): ATM IV and six other moneyness buckets, historical vol, option volume / open interest.
- PIT_DIR: github.com/Johnbrick123/sp500-data membership_intervals.parquet + prices.parquet (point-in-time S&P 500,
  dead names suffixed -YYYYMM), so the universe each month is the index as it was then (Sharma ch.3).
Output: OUT_DIR/daily_rv.parquet (daily log returns of members) and OUT_DIR/panel.parquet (one row per member-month).
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

IV_COLS = ["DITM_IV", "ITM_IV", "sITM_IV", "ATM_IV", "sOTM_IV", "OTM_IV", "DOTM_IV", "hv_20",
           "calls_contracts_traded", "puts_contracts_traded", "calls_open_interest", "puts_open_interest"]


# today's label -> the ticker the options data used before a rename (2019-2023)
ALIAS = {"META": "FB", "ELV": "ANTM", "BALL": "BLL", "CPAY": "FLT", "EG": "RE", "RVTY": "PKI", "WTW": "WLTW", "BNY": "BK",
         "BBWI": "LB", "WBD": "DISCA", "VTRS": "MYL", "HWM": "ARNC", "J": "JEC", "TFC": "BBT", "GEN": "NLOK", "LUMN": "CTL",
         "MRSH": "MMC", "TT": "IR", "RTX": "UTX", "LIN": "LIN", "BKR": "BHGE", "AMCR": "AMCR", "DOW": "DOW", "FOX": "FOX"}


def base(t: str) -> str:
    """Dead labels look like XYZ-201908; the options data uses the plain ticker."""
    p = t.rsplit("-", 1)
    return p[0] if len(p) == 2 and p[1].isdigit() and len(p[1]) == 6 else t


def main(iv_csv, pit, out):
    iv = pd.read_csv(iv_csv, usecols=["symbol", "date", *IV_COLS], parse_dates=["date"])
    mem = pd.read_parquet(f"{pit}/membership_intervals.parquet")
    mem["start"], mem["end"] = pd.to_datetime(mem.start), pd.to_datetime(mem.end).fillna(pd.Timestamp("2100-01-01"))
    mem = mem[(mem.end > "2018-01-01") & (mem.start < "2023-09-01")]
    px = pd.read_parquet(f"{pit}/prices.parquet", columns=["date", "ticker", "adj_close", "close"])
    px["date"] = pd.to_datetime(px.date)
    px = px[(px.date >= "2009-01-01") & (px.date <= "2023-09-30") & px.ticker.isin(mem.ticker)]
    p = px.pivot_table(index="date", columns="ticker", values="adj_close").sort_index()
    r = np.log(p).diff()
    r = r.where(r.abs() < 1.0)                                    # drop data glitches (|log ret| > 100%)
    r.to_parquet(f"{out}/daily_rv.parquet")

    days = r.index[(r.index >= "2019-10-31") & (r.index <= "2023-07-31")]
    month_ends = pd.Series(days, index=days).groupby(days.to_period("M")).last().to_list()
    ivd = iv.set_index(["date", "symbol"]).sort_index()
    cnt = iv.groupby("date").size()
    iv_days = pd.Series(cnt.index[cnt >= 0.8 * cnt.median()])        # skip days with a partial download
    rows = []
    for i, t in enumerate(month_ends):
        members = mem[(mem.start <= t) & (mem.end > t)].ticker
        t_iv = iv_days[iv_days <= t].iloc[-1]                     # last options day on or before the month end
        snap = ivd.xs(t_iv, level="date")
        prev_iv = iv_days[iv_days <= t - pd.Timedelta(days=28)]
        prev = ivd.xs(prev_iv.iloc[-1], level="date")["ATM_IV"] if len(prev_iv) else None
        nxt = month_ends[i + 1] if i + 1 < len(month_ends) else r.index[r.index.to_period("M") == t.to_period("M") + 1][-1]
        fwd = r.loc[(r.index > t) & (r.index <= nxt)]
        for tk in members:
            if tk not in r.columns:
                continue
            b = base(tk)
            row = {"date": t, "ticker": tk, "symbol": b}
            if b not in snap.index and ALIAS.get(b, b) in snap.index:
                b = ALIAS[b]
            if b in snap.index:
                row.update(snap.loc[b, IV_COLS].to_dict())
                row["ATM_IV_prev"] = prev.get(b, np.nan) if prev is not None else np.nan
            hist = r[tk].loc[:t].dropna()
            if len(hist) < 260:
                continue
            for k, n in (("rv1", 1), ("rv5", 5), ("rv22", 22), ("rv66", 66)):
                row[k] = float((hist.iloc[-n:] ** 2).mean() * 252)    # annualized variance
            f = fwd[tk]
            row["ret_next"] = float(np.expm1(f.sum())) if f.notna().any() else np.nan
            row["rv_next"] = float((f.dropna() ** 2).mean() * 252) if f.notna().sum() >= 10 else np.nan
            row["n_next"] = int(f.notna().sum())
            row["ret_12_1"] = float(np.expm1(hist.iloc[-252:-21].sum()))
            rows.append(row)
    panel = pd.DataFrame(rows)
    panel.to_parquet(f"{out}/panel.parquet")
    have = panel.ATM_IV.notna().groupby(panel.date).mean()
    print(f"{len(month_ends)} months, {panel.ticker.nunique()} members, {len(panel)} rows; "
          f"IV matched per month: median {have.median():.1%}, min {have.min():.1%}")


if __name__ == "__main__":
    main(*sys.argv[1:4])

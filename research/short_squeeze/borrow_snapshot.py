"""Borrow fees today (IBKR short-stock file, 2026-12-07) by days-to-cover bucket.

iBorrowDesk only serves ~1 year of daily history per ticker and throttled us to 18 tickers in 25 minutes,
so there is no free borrow-fee history long enough to backtest. This snapshot gives the cost a short seller
pays across short-interest buckets (used as the borrow charge in si_study.py) and how many names are
'hard to borrow' (fee >= 10%/yr) right now.
"""
import glob, sys
import numpy as np, pandas as pd
from common import DATA, load_si

f = sorted(glob.glob(f"{DATA}/ib_usa_*.txt"))[-1]
ib = pd.read_csv(f, sep="|", skiprows=1, dtype=str).rename(columns=lambda c: c.strip("#"))
ib = ib[ib.CUR == "USD"]
ib["fee"] = pd.to_numeric(ib.FEERATE, errors="coerce"); ib["avail"] = pd.to_numeric(ib.AVAILABLE.str.replace(">", ""), errors="coerce")
ib = ib.drop_duplicates("SYM").set_index("SYM")
si = load_si()
s = si["si"].index[-1]
x = pd.DataFrame({"dtc": (si["si"].loc[s] / si["adv"].loc[s]), "adv": si["adv"].loc[s]}).dropna()
x = x[x.adv >= 100000].join(ib[["fee", "avail"]], how="inner")
x["bucket"] = pd.qcut(x.dtc.rank(method="first"), 10, labels=[f"D{i}" for i in range(1, 11)])
t = x.groupby("bucket", observed=True).agg(names=("fee", "size"), median_fee=("fee", "median"), mean_fee=("fee", "mean"),
                                           hard_to_borrow_pct=("fee", lambda v: 100 * (v >= 10).mean()),
                                           median_dtc=("dtc", "median"))
print("settlement", s.date(), "snapshot", f.split("_")[-1][:8], "names", len(x))
print(t.round(2).to_string())
out = sys.argv[1] if len(sys.argv) > 1 else "results"
t.round(3).to_csv(f"{out}/borrow_by_dtc_decile.csv")

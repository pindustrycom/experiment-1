"""Run the opening-range and FVG variants on SPY / QQQ 1-min RTH bars (exp7-data release, 2019-01..2026-10).
Writes results/etf_variants.csv (one row per variant) and results/etf_daily.csv (daily returns per variant)."""
import os, sys
import numpy as np
import pandas as pd
from scipy import stats
import orb_es, fvg
from common import tstat

ROOT = os.environ.get("EXP7", "/tmp/exp7-data")
os.makedirs("results", exist_ok=True)

variants = []
for sym in ["SPY", "QQQ"]:
    d = orb_es.load_etf(sym, ROOT)
    bh = d.groupby(d.index.date)["close"].last().pct_change()
    bh.index = pd.to_datetime(bh.index)
    oc = d.groupby(d.index.date).agg(o=("open", "first"), c=("close", "last"))
    oc = (oc.c / oc.o - 1); oc.index = pd.to_datetime(oc.index)
    runs = {
        f"{sym} ORB30 both 1:1 (Quant Process ep4)": lambda: orb_es.run(d, 600, 1.0),
        f"{sym} ORB30 long-only 1:1": lambda: orb_es.run(d, 600, 1.0, long_only=True),
        f"{sym} ORB30 long-only 2:1": lambda: orb_es.run(d, 600, 2.0, long_only=True),
        f"{sym} ORB30 long-only hold to close": lambda: orb_es.run(d, 600, None, long_only=True),
        f"{sym} ORB15 long-only 2:1 (IVB-style)": lambda: orb_es.run(d, 585, 2.0, long_only=True),
        f"{sym} ORB15 long-only mid stop 2:1": lambda: orb_es.run(d, 585, 2.0, long_only=True, stop_mode="mid"),
        f"{sym} ORB60 both 2:1": lambda: orb_es.run(d, 630, 2.0),
    }
    d5 = fvg.to5(d)
    runs[f"{sym} FVG 5m both 2:1"] = lambda: fvg.run(d5, 2.0)
    runs[f"{sym} FVG 5m long-only 2:1"] = lambda: fvg.run(d5, 2.0, sides=(1,))
    for name, f in runs.items():
        r = f()
        r = r.reset_index() if "day" not in r.columns else r
        daily = r.groupby("day")["ret"].sum().reindex(bh.index).fillna(0.0)
        variants.append((name, sym, r, daily, bh, oc))
        print(name, len(r), flush=True)

rows, dailies = [], {}
for name, sym, r, daily, bh, oc in variants:
    dailies[name] = daily
    pre, post = daily[daily.index < "2024-01-01"], daily[daily.index >= "2024-01-01"]
    x = pd.concat([daily, bh], axis=1).dropna(); x.columns = ["s", "b"]
    lr = stats.linregress(x.b, x.s)
    resid = x.s - lr.slope * x.b
    rows.append(dict(variant=name, trades=len(r), win=round((r.R > 0).mean(), 3), mean_R=round(r.R.mean(), 3),
                     bp_per_trade=round(r.ret.mean() * 1e4, 2), t_trade=round(tstat(r.ret), 2),
                     ann_ret_pct=round(daily.mean() * 252 * 100, 2),
                     sharpe=round(daily.mean() / daily.std() * np.sqrt(252), 2),
                     sharpe_2019_23=round(pre.mean() / pre.std() * np.sqrt(252), 2),
                     sharpe_2024_26=round(post.mean() / post.std() * np.sqrt(252), 2),
                     beta=round(lr.slope, 3), alpha_t=round(tstat(resid), 2),
                     bh_ann_pct=round(bh.mean() * 252 * 100, 2),
                     bh_sharpe=round(bh.mean() / bh.std() * np.sqrt(252), 2),
                     open_close_sharpe=round(oc.mean() / oc.std() * np.sqrt(252), 2)))
pd.DataFrame(rows).to_csv("results/etf_variants.csv", index=False)
pd.DataFrame(dailies).to_csv("results/etf_daily.csv")
print(pd.DataFrame(rows).to_string())

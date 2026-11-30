"""8AM ORB (gist defaults) + variants + random-direction control on 1-min Nasdaq-100 CFD, 2018-2026.
Account: $50k, 2 NQ contracts (gist). Benchmark: QQQ buy-and-hold scaled to the same $50k, and the same
dollar exposure held in NQ all day is NOT comparable (2 NQ ~ $800k notional), so we also report per-trade t."""
import os
import numpy as np
import pandas as pd
import orb8am
from common import load_cfd, daily_stats, tstat, holm

os.makedirs("results", exist_ok=True)
df = load_cfd("USATECHIDXUSD")
CAP = 50_000
variants = {
    "8AM ORB gist defaults": dict(),
    "no ATR fallback (09:30 only)": dict(atr_fallback=False),
    "move stop to break-even": dict(be=True),
    "RR 2": dict(rr=2.0),
    "RR 1": dict(rr=1.0),
    "no zone-size filter": dict(zone_max=1e9),
    "fade the direction": dict(direction_rule="fade"),
    "zone 09:30-09:45 instead of 08:00": dict(zone_start="09:30"),
    "point rules scaled to price (2025 = 21000)": dict(scale_ref=21000),
}
res, rows = {}, []
for name, kw in variants.items():
    t = orb8am.run(df, **kw)
    res[name] = t
    tr = t[t.why.isin(["stop", "target", "time", "be"])]
    pnl = t["pnl"]
    for per, sl in [("all", slice(None)), ("2018-2023", slice(None, "2023-12-31")), ("2024-2026", slice("2024-01-01", None))]:
        p = pnl.loc[sl]; q = tr.loc[sl]
        s = daily_stats(p, CAP)
        rows.append(dict(variant=name, period=per, trades=len(q), win=round((q.pts > 0).mean(), 3),
                         pf=round(q.pnl[q.pnl > 0].sum() / -q.pnl[q.pnl < 0].sum(), 2) if (q.pnl < 0).any() else np.nan,
                         avg_trade_usd=round(q.pnl.mean(), 1), t_trade=round(tstat(q.pnl), 2), **s))
    print(name, "done", flush=True)
# random-direction control: same entries/exits machinery, coin-flip side, 100 seeds
rnd = []
for sd in range(100):
    t = orb8am.run(df, direction_rule="random", seed=sd)
    rnd.append(t.pnl.sum())
rnd = np.array(rnd)
tab = pd.DataFrame(rows)
base = res["8AM ORB gist defaults"].pnl.sum()
tab.to_csv("results/orb8am_variants.csv", index=False)
res["8AM ORB gist defaults"].to_csv("results/orb8am_trades.csv")
pd.Series(rnd).to_csv("results/orb8am_random_totals.csv", index=False)
allp = tab[tab.period == "all"].copy()
from scipy import stats
allp["p"] = [2 * stats.t.sf(abs(x), 200) for x in allp.t_trade]
allp["holm"] = holm(allp.p)
print(tab.to_string())
print(allp[["variant", "t_trade", "p", "holm"]].to_string())
# buy-and-hold Nasdaq-100 (QQQ-like) on the same $50k, daily close-to-close from the CFD's 16:14 bar
from common import session_day
cl = df["close"].groupby(session_day(df.index).values).last()
bh = (cl.pct_change() * CAP).dropna()
bench = []
for per, sl in [("all", slice(None)), ("2018-2023", slice(None, "2023-12-31")), ("2024-2026", slice("2024-01-01", None))]:
    bench.append(dict(variant="buy & hold Nasdaq-100 1x", period=per, **daily_stats(bh.loc[sl], CAP)))
pd.DataFrame(bench).to_csv("results/orb8am_benchmark.csv", index=False)
print(pd.DataFrame(bench).to_string())
g = res["8AM ORB gist defaults"].pnl.reindex(bh.index).fillna(0)
from scipy import stats as st2
lr = st2.linregress(bh / CAP, g / CAP)
print("gist vs B&H: beta", round(lr.slope, 3), "alpha t", round(tstat(g / CAP - lr.slope * bh / CAP), 2))
print("gist total $", round(base), "random-direction totals: median", round(np.median(rnd)), "share above gist",
      (rnd >= base).mean())

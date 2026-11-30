"""One table of every rule tried, with Holm correction across all of them (results/all_tests.csv)."""
import pandas as pd
from scipy import stats
from common import holm

e = pd.read_csv("results/etf_variants.csv")
o = pd.read_csv("results/orb8am_variants.csv"); o = o[o.period == "all"]
rows = [dict(test=r.variant, data="SPY/QQQ 1-min RTH 2019-2026", trades=r.trades, win=r.win,
             net_per_trade=f"{r.bp_per_trade} bp", t=r.t_trade, sharpe=r.sharpe,
             sharpe_2019_23=r.sharpe_2019_23, sharpe_2024_26=r.sharpe_2024_26) for r in e.itertuples()]
o2 = pd.read_csv("results/orb8am_variants.csv")
for r in o.itertuples():
    pre = o2[(o2.variant == r.variant) & (o2.period == "2018-2023")].sharpe.iloc[0]
    post = o2[(o2.variant == r.variant) & (o2.period == "2024-2026")].sharpe.iloc[0]
    rows.append(dict(test="NQ 8AM ORB: " + r.variant, data="Nasdaq-100 CFD 1-min 24h 2018-2026", trades=r.trades,
                     win=r.win, net_per_trade=f"${r.avg_trade_usd}", t=r.t_trade, sharpe=r.sharpe,
                     sharpe_2019_23=pre, sharpe_2024_26=post))
t = pd.DataFrame(rows)
t["p_two_sided"] = [2 * stats.norm.sf(abs(x)) for x in t.t]
t["holm"] = holm(t.p_two_sided).round(3)
t["passes"] = (t.holm < 0.05) & (t.t > 0)
t.to_csv("results/all_tests.csv", index=False)
print(t.to_string())

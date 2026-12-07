"""Part 3b: blend Kalshi price and the VIX model (logit weights fitted on <2025 only), trade the 2025+ holdout."""
import numpy as np, pandas as pd, statsmodels.api as sm
from common import WORK, OUT, taker_fee, holm, day_ttest
S = pd.read_parquet(f"{WORK}/index_model.parquet")
lg = lambda x: np.log(np.clip(x, .01, .99) / (1 - np.clip(x, .01, .99)))
rows = []
for h, d in S.groupby("h"):
    ins, oos = d[~d.oos], d[d.oos]
    r = sm.Logit(ins.y.values, sm.add_constant(np.column_stack([lg(ins.p), lg(ins.q)]))).fit(disp=0)
    c = r.predict(sm.add_constant(np.column_stack([lg(oos.p), lg(oos.q)])))
    for fm in (0.035, 0.07):
        for m in (0.0, 0.02, 0.05):
            fy = taker_fee(oos.ask_yes, "index", fm); fn = taker_fee(oos.ask_no, "index", fm)
            by = (c - oos.ask_yes - fy > m) & oos.ask_yes.notna()
            bn = ((1 - c) - oos.ask_no - fn > m) & oos.ask_no.notna() & ~by
            pnl = pd.concat([(oos.y - oos.ask_yes - fy)[by], ((1 - oos.y) - oos.ask_no - fn)[bn]])
            cost = pd.concat([oos.ask_yes[by], oos.ask_no[bn]]); day = pd.concat([oos.day[by], oos.day[bn]])
            if len(pnl) < 20: continue
            g = pd.DataFrame({"day": day, "pnl": pnl, "cost": cost}).groupby("day").sum()
            t, p = day_ttest((g.pnl / g.cost).values)
            rows.append(dict(horizon=h, fee_mult=fm, margin=m, w_kalshi=r.params[1], w_model=r.params[2], trades=len(pnl),
                             days=len(g), ret_per_usd=pnl.sum() / cost.sum(), t=t, p=p))
R = pd.DataFrame(rows); R["holm"] = holm(R.p.fillna(1)); R.to_csv(f"{OUT}/index_combo_oos.csv", index=False)
print(R.round(4).to_string())

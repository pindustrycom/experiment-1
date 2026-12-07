"""Part 2: fee-aware rules on Kalshi snapshot prices, in-sample (<2025) vs out-of-sample (2025-01 .. 2026-01).

Each rule buys 1 contract per qualifying market at the last trade price before the horizon, pays the taker fee
plus SLIP dollars of slippage (trade prices sit between bid and ask; a taker pays the ask), and holds to settlement.
Daily basket return = sum(PnL)/sum(cost) over markets closing that day; Newey-West t over days; Holm over all rules.
"""
import os, numpy as np, pandas as pd
from common import WORK, OUT, taker_fee, holm, day_ttest

EXEC = os.environ.get("EXEC", "next")  # next: pay the next real taker price on our side after the signal
SLIP = float(os.environ.get("SLIP", "0.0" if EXEC == "next" else "0.01"))
FEEMULT = os.environ.get("FEEMULT")  # set to 0.07 to charge index series the full rate
S = pd.read_parquet(f"{WORK}/snapshots.parquet")
S["day"] = pd.to_datetime(S.close_time).dt.tz_convert("America/New_York").dt.date
S["oos"] = pd.to_datetime(S.close_time) >= pd.Timestamp("2025-01-01", tz="UTC")

def run(d, side):
    """side: 'yes' buys YES at p, 'no' buys NO at 1-p."""
    q = (d.ask_yes if side == "yes" else d.ask_no) if EXEC == "next" else (d.p if side == "yes" else 1 - d.p)
    d = d[q.notna()]; q = q[q.notna()]
    win = d.y if side == "yes" else 1 - d.y
    fee = taker_fee(q, d.grp.iloc[0], float(FEEMULT) if FEEMULT else None)
    cost = q + SLIP; pnl = win - cost - fee
    day = pd.DataFrame({"day": d.day, "pnl": pnl, "cost": cost}).groupby("day").sum()
    return day.pnl / day.cost, pnl.sum() / cost.sum(), len(d)

rules = []
for x in (0.05, 0.10, 0.20):
    rules.append((f"fade YES longshots p<={x:.2f}", lambda d, x=x: d[d.p <= x], "no"))
    rules.append((f"fade NO longshots (buy YES) p>={1-x:.2f}", lambda d, x=x: d[d.p >= 1 - x], "yes"))
rules.append(("buy NO on every contract", lambda d: d[(d.p > 0.02) & (d.p < 0.98)], "no"))
rules.append(("buy YES on every contract", lambda d: d[(d.p > 0.02) & (d.p < 0.98)], "yes"))

rows = []
for (g, h), d in S.groupby(["grp", "h"]):
    for name, f, side in rules:
        for per, dd in (("in", d[~d.oos]), ("oos", d[d.oos])):
            sel = f(dd)
            if len(sel) < 20:
                continue
            daily, tot, n = run(sel, side)
            t, p = day_ttest(daily.values)
            rows.append(dict(group=g, horizon=h, rule=name, period=per, markets=n, days=len(daily),
                             ret_per_usd=round(tot, 4), mean_daily=round(daily.mean(), 4), t=round(t, 2), p=p))
R = pd.DataFrame(rows)
for per in ("in", "oos"):
    m = R.period == per; R.loc[m, "holm"] = holm(R.loc[m, "p"].fillna(1))
# a rule "passes" only if it is positive and Holm<0.05 in-sample AND positive with Holm<0.05 out-of-sample
piv = R.pivot_table(index=["group", "horizon", "rule"], columns="period",
                    values=["ret_per_usd", "t", "holm", "markets"]).reset_index()
piv.columns = ["_".join([c for c in col if c]) for col in piv.columns]
piv["passes"] = (piv.ret_per_usd_in > 0) & (piv.holm_in < 0.05) & (piv.ret_per_usd_oos > 0) & (piv.holm_oos < 0.05)
tag = f"_{EXEC}_slip{SLIP}" + (f"_fee{FEEMULT}" if FEEMULT else "")
R.to_csv(f"{OUT}/rules_long{tag}.csv", index=False); piv.to_csv(f"{OUT}/rules{tag}.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
print(piv.sort_values("t_oos", ascending=False).round(3).head(40).to_string())
print("passing:", piv.passes.sum(), "of", len(piv))

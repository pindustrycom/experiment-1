"""Part 1: Kalshi calibration of market-related contracts (2021-06 .. 2026-01).

Data: TrevorJS/kalshi-trades on Hugging Face (every public Kalshi trade + market results), filtered to
finance/economics series (see common.GROUPS). For every settled market we take the last traded YES price
before fixed horizons ahead of close, and ask: does a contract trading at p win p% of the time?
Also the trade-level taker vs maker return by price bucket (the known Kalshi longshot bias).
"""
import duckdb, numpy as np, pandas as pd, json
from common import WORK, OUT, SERIES2GROUP, taker_fee

c = duckdb.connect(); c.execute("PRAGMA threads=4")
c.execute(f"create view m as select * from '{WORK}/fin_markets.parquet'")
c.execute(f"create view t as select * from '{WORK}/fin_trades.parquet'")
grp = pd.DataFrame({"series": list(SERIES2GROUP), "grp": list(SERIES2GROUP.values())})
c.register("grp", grp)

# --- trade level: taker return by price paid ---
tl = c.sql("""
select g.grp, case when t.taker_side='yes' then t.yes_price else t.no_price end as paid,
       case when (t.taker_side='yes') = (m.result='yes') then 1 else 0 end as win,
       t.count as n, year(t.created_time) yr
from t join m using(ticker) join grp g on g.series=m.series
where t.created_time < m.close_time""").df()
tl["bucket"] = pd.cut(tl.paid, [0, 5, 10, 20, 35, 50, 65, 80, 90, 95, 99], labels=False)
lab = ["1-5", "6-10", "11-20", "21-35", "36-50", "51-65", "66-80", "81-90", "91-95", "96-99"]
rows = []
for (g, b), d in tl.groupby(["grp", "bucket"]):
    w = d.n.sum(); p = (d.paid * d.n).sum() / w / 100; wr = (d.win * d.n).sum() / w
    fee = taker_fee(p, g)
    rows.append(dict(group=g, price=lab[int(b)], contracts_m=w / 1e6, avg_price=round(p, 3), win_rate=round(wr, 3),
                     taker_gross_per_usd=round((wr - p) / p, 3), taker_net_per_usd=round((wr - p - fee) / p, 3)))
trade_tab = pd.DataFrame(rows)
trade_tab.to_csv(f"{OUT}/taker_by_price.csv", index=False)
print(trade_tab.to_string())

# overall taker vs maker
tot = []
for g, d in tl.groupby("grp"):
    w = d.n.sum(); cost = (d.paid * d.n).sum() / 100; pay = (d.win * d.n).sum()
    fees = (taker_fee(d.paid / 100, g) * d.n).sum()
    tot.append(dict(group=g, contracts_m=w / 1e6, taker_gross_pct=100 * (pay - cost) / cost,
                    taker_net_pct=100 * (pay - cost - fees) / cost, fees_pct_of_cost=100 * fees / cost))
tot = pd.DataFrame(tot); print(tot.round(2).to_string()); tot.to_csv(f"{OUT}/taker_totals.csv", index=False)

# --- snapshot calibration at horizons before close ---
H = {"1d": 86400, "4h": 4 * 3600, "1h": 3600, "15m": 900}
snaps = []
FRESH = {"1d": 7200, "4h": 1800, "1h": 600, "15m": 300}   # signal trade must be this recent
for name, sec in H.items():
    fr = FRESH[name]; ex = max(fr, 600)
    d = c.sql(f"""
    with tt as (select t.*, m.close_time, m.close_time - interval {sec} second t0 from t join m using(ticker)
                where t.created_time > m.close_time - interval {sec + fr} second
                  and t.created_time < least(m.close_time, m.close_time - interval {sec} second + interval {ex} second))
    select m.ticker, m.event_ticker, m.series, g.grp, m.close_time, (m.result='yes')::int y,
           arg_max(tt.yes_price, tt.created_time) filter (where tt.created_time <= tt.t0) p,
           arg_min(tt.yes_price, tt.created_time) filter (where tt.created_time > tt.t0 and tt.taker_side='yes') ask_yes,
           arg_min(tt.no_price,  tt.created_time) filter (where tt.created_time > tt.t0 and tt.taker_side='no')  ask_no
    from tt join m using(ticker) join grp g on g.series=m.series
    group by all having p is not null""").df()
    d["h"] = name; snaps.append(d)
S = pd.concat(snaps); S["p"] = S.p / 100; S["ask_yes"] /= 100; S["ask_no"] /= 100
S.to_parquet(f"{WORK}/snapshots.parquet")

def calib_stats(d):
    from statsmodels.api import Logit, add_constant
    p = d.p.clip(0.01, 0.99); x = np.log(p / (1 - p))
    out = dict(n=len(d), brier=((d.p - d.y) ** 2).mean(), mean_p=d.p.mean(), mean_y=d.y.mean())
    try:
        r = Logit(d.y.values, add_constant(x.values)).fit(disp=0,
                cov_type="cluster", cov_kwds={"groups": pd.factorize(d.close_time.dt.date)[0]})
        out.update(intercept=r.params[0], slope=r.params[1], slope_se=r.bse[1], p_slope_eq_1=float(
            2 * (1 - __import__("scipy").stats.norm.cdf(abs((r.params[1] - 1) / r.bse[1])))))
    except Exception as e:
        out.update(err=str(e))
    return out

rows = []
for (g, h), d in S.groupby(["grp", "h"]):
    rows.append(dict(group=g, horizon=h, **calib_stats(d)))
cal = pd.DataFrame(rows); cal.to_csv(f"{OUT}/calibration.csv", index=False)
print(cal.round(3).to_string())

# reliability table (decile buckets) per group at 1h
rel = []
for (g, h), d in S.groupby(["grp", "h"]):
    d = d.assign(b=pd.cut(d.p, [-.01, .05, .1, .2, .35, .5, .65, .8, .9, .95, 1.01], labels=lab))
    for b, e in d.groupby("b", observed=True):
        rel.append(dict(group=g, horizon=h, price=b, n=len(e), mean_p=round(e.p.mean(), 3), win_rate=round(e.y.mean(), 3)))
pd.DataFrame(rel).to_csv(f"{OUT}/reliability.csv", index=False)

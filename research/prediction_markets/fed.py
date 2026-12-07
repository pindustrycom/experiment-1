"""Part 4: Kalshi Fed decision markets, one row per meeting.

For each FOMC event (FEDDECISION: hold / cut 25 / cut >25 / hike; FED: upper bound above X) we take the favourite
outcome (highest last price) at 30d, 7d and 1d before close and price an entry at the volume-weighted price that
YES takers actually paid on that outcome in the 24h before the snapshot, then hold to the decision.
Meetings, not contracts, are the independent units (one decision per meeting).
"""
import numpy as np, pandas as pd, duckdb
from scipy.stats import binomtest
from common import WORK, OUT, taker_fee
c = duckdb.connect()
c.execute(f"create view m as select * from '{WORK}/fin_markets.parquet' where series in ('FEDDECISION')")
c.execute(f"create view t as select * from '{WORK}/fin_trades.parquet'")
rows = []
for name, days in (("30d", 30), ("7d", 7), ("1d", 1)):
    d = c.sql(f"""
      with x as (select m.event_ticker, m.ticker, m.yes_sub_title, m.result, m.close_time,
                   arg_max(t.yes_price, t.created_time) filter (where t.created_time <= m.close_time - interval {days} day) last_p,
                   sum(t.yes_price * t.count) filter (where t.taker_side='yes' and t.created_time <= m.close_time - interval {days} day
                        and t.created_time > m.close_time - interval {days + 1} day) / nullif(sum(t.count) filter (where t.taker_side='yes'
                        and t.created_time <= m.close_time - interval {days} day and t.created_time > m.close_time - interval {days + 1} day),0) vwap_yes
                 from m join t using(ticker) group by all)
      select * from x where last_p is not null""").df()
    for ev, e in d.groupby("event_ticker"):
        f = e.sort_values("last_p").iloc[-1]
        px = (f.vwap_yes if pd.notna(f.vwap_yes) else f.last_p + 1) / 100
        win = int(f.result == "yes"); fee = taker_fee(px, "fed")
        rows.append(dict(meeting=ev, horizon=name, favourite=f.yes_sub_title, last_p=f.last_p / 100, entry=px, won=win,
                         ret=(win - px - fee) / px, sum_probs=e.last_p.sum() / 100))
R = pd.DataFrame(rows); R.to_csv(f"{OUT}/fed_meetings.csv", index=False)
pd.set_option("display.width", 200); print(R.round(3).to_string())
S = []
for h, d in R.groupby("horizon"):
    bt = binomtest(int(d.won.sum()), len(d), d.entry.mean(), alternative="greater")
    S.append(dict(horizon=h, meetings=len(d), avg_entry=d.entry.mean(), hit_rate=d.won.mean(), mean_ret=d.ret.mean(),
                  total_ret_per_usd=(d.won - d.entry - taker_fee(d.entry, 'fed')).sum() / d.entry.sum(), p_binom=bt.pvalue))
S = pd.DataFrame(S); S.to_csv(f"{OUT}/fed_summary.csv", index=False); print(S.round(4).to_string())

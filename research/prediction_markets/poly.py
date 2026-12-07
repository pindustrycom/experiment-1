"""Part 5: Polymarket finance/economics markets (on-chain fills 2022-11 .. 2026-10-04) and Kalshi vs Polymarket on
Fed decisions.

5a calibration + the same longshot/favourite rules as Kalshi: signal = last fill before the horizon, entry = USD-
   weighted price of fills in the next 2 hours on our side (+1c slippage), Polymarket charged no trading fee on these.
5b cross-venue: hourly grid over the 60 days before each FOMC meeting that both venues listed (Sep 2024 .. Oct 2025).
   Gap = Kalshi YES price - Polymarket YES price for the same outcome; "arb" buys YES on the cheap venue and NO on the
   dear one (pays 1 whatever happens) at last prices + 1c slippage per leg + Kalshi taker fee.
"""
import json, os, re, numpy as np, pandas as pd, duckdb
from common import WORK, OUT, taker_fee, holm, day_ttest
POLY = os.environ.get("POLY", "/home/user/data/poly")
c = duckdb.connect(); c.execute("PRAGMA threads=4")
c.execute(f"create view tr as select timestamp::bigint ts, market_id, price, usd_amount, side from '{WORK}/poly_trades.parquet'")
c.execute(f"""create table pm as select id market_id, question, event_title, volume, end_date, outcome_prices from '{POLY}/markets.parquet'
              where id in (select distinct market_id from tr)""")
pm = c.sql("select * from pm").df()
def won(s):
    try: v = json.loads(s.replace("'", '"')); return 1 if float(v[0]) > 0.5 else 0
    except Exception: return np.nan
pm["y"] = pm.outcome_prices.map(won)
def grp(r):
    t = (r.event_title + " " + r.question).lower()
    if re.search(r"fed |fomc|interest rate|rate cut|rate hike", t) and "ecb" not in t: return "fed"
    if re.search(r"s&p|spx|nasdaq|\bspy\b|\bqqq\b", t): return "index"
    if re.search(r"cpi|inflation|jobs|payroll|unemployment|gdp|recession", t): return "macro"
    return "other"
pm["grp"] = pm.apply(grp, axis=1)
pm = pm.dropna(subset=["y"]); c.register("pmx", pm[["market_id", "grp", "y", "end_date"]])

# --- 5a snapshots ---
H = {"30d": 30 * 86400, "7d": 7 * 86400, "1d": 86400, "1h": 3600}
snaps = []
for name, sec in H.items():
    d = c.sql(f"""
      with x as (select tr.*, epoch(p.end_date)::bigint - {sec} t0, p.grp, p.y, p.end_date from tr join pmx p using(market_id))
      select market_id, any_value(grp) grp, any_value(y) y, any_value(end_date) end_date,
             arg_max(price, ts) filter (where ts <= t0 and ts > t0 - greatest({sec}, 86400)) p,
             sum(price * usd_amount) filter (where ts > t0 and ts <= t0 + 7200) / nullif(sum(usd_amount) filter (where ts > t0 and ts <= t0 + 7200), 0) vwap
      from x group by 1 having p is not null""").df()
    d["h"] = name; snaps.append(d)
S = pd.concat(snaps); S.to_parquet(f"{WORK}/poly_snapshots.parquet")
S["day"] = pd.to_datetime(S.end_date).dt.date; S["oos"] = pd.to_datetime(S.end_date) >= pd.Timestamp("2025-01-01", tz="UTC")
cal = []
for (g, h), d in S.groupby(["grp", "h"]):
    cal.append(dict(group=g, horizon=h, markets=len(d), mean_p=d.p.mean(), win_rate=d.y.mean(), brier=((d.p - d.y) ** 2).mean(),
                    longshot_p=d.p[d.p <= .1].mean(), longshot_win=d.y[d.p <= .1].mean(), n_longshot=(d.p <= .1).sum(),
                    fav_p=d.p[d.p >= .9].mean(), fav_win=d.y[d.p >= .9].mean(), n_fav=(d.p >= .9).sum()))
cal = pd.DataFrame(cal); cal.to_csv(f"{OUT}/poly_calibration.csv", index=False)
pd.set_option("display.width", 250); print(cal.round(3).to_string())
rows = []
for (g, h), d in S.groupby(["grp", "h"]):
    d = d[d.vwap.notna()]
    for x in (0.05, 0.10, 0.20):
        for side, sel in (("no", d.p <= x), ("yes", d.p >= 1 - x)):
            for per in (False, True):
                e = d[sel & (d.oos == per)]
                if len(e) < 20: continue
                q = e.vwap if side == "yes" else 1 - e.vwap
                win = e.y if side == "yes" else 1 - e.y
                cost = q + 0.01; pnl = win - cost
                day = pd.DataFrame({"day": e.day, "pnl": pnl, "cost": cost}).groupby("day").sum()
                t, p = day_ttest((day.pnl / day.cost).values)
                rows.append(dict(group=g, horizon=h, rule=("fade YES longshots p<=" if side == "no" else "buy YES favourites p>=") + f"{x if side=='no' else 1-x:.2f}",
                                 period="oos" if per else "in", markets=len(e), ret_per_usd=pnl.sum() / cost.sum(), t=t, p=p))
R = pd.DataFrame(rows)
for per in ("in", "oos"):
    m = R.period == per; R.loc[m, "holm"] = holm(R.loc[m, "p"].fillna(1))
R.to_csv(f"{OUT}/poly_rules.csv", index=False)
piv = R.pivot_table(index=["group", "horizon", "rule"], columns="period", values=["ret_per_usd", "t", "holm", "markets"]).reset_index()
piv.columns = ["_".join([c for c in col if c]) for col in piv.columns]
piv["passes"] = (piv.get("ret_per_usd_in", 0) > 0) & (piv.get("holm_in", 1) < .05) & (piv.ret_per_usd_oos > 0) & (piv.holm_oos < .05)
print(piv.sort_values("t_oos", ascending=False).round(3).head(20).to_string()); print("poly rules passing:", piv.passes.sum(), "of", len(piv))

# --- 5b Kalshi vs Polymarket on FOMC outcomes ---
def k_out(s):
    s = s.lower()
    if s.startswith("no ") or "maintain" in s or "0bps" in s: return "hold"
    if "cut 25" in s: return "cut25"
    if "cut >25" in s: return "cut50+"
    if "hike" in s and "0bps" not in s: return "hike"
    return "hold"
def p_out(q):
    q = q.lower()
    if "no change" in q: return "hold"
    if "decrease" in q and "25 bps" in q: return "cut25"
    if "decrease" in q: return "cut50+"
    if "increase" in q or "raise" in q: return "hike"
    return None
MON = {"JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6, "JUL": 7, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12}
km = c.sql(f"select ticker, event_ticker, yes_sub_title, result, close_time from '{WORK}/fin_markets.parquet' where series='FEDDECISION'").df()
km["out"] = km.yes_sub_title.map(k_out); km["meet"] = pd.to_datetime(km.close_time).dt.strftime("%Y-%m")
pf = pm[pm.event_title.str.lower().str.match(r"^fed (decision|interest rates)") & pm.question.str.contains("Fed (?:decreases|increases)|No change", regex=True)].copy()
pf["out"] = pf.question.map(p_out); pf["meet"] = pd.to_datetime(pf.end_date).dt.strftime("%Y-%m")
meets = sorted(set(km.meet) & set(pf.meet)); print("overlapping meetings:", meets)
c.register("km", km[["ticker", "meet", "out"]]); c.register("pf", pf[["market_id", "meet", "out"]])
kt = c.sql(f"""select k.meet, k.out, epoch(t.created_time)::bigint ts, t.yes_price/100.0 p, t.count from '{WORK}/fin_trades.parquet' t join km k using(ticker)""").df()
pt = c.sql("select f.meet, f.out, f.market_id, tr.ts, tr.price p, tr.usd_amount from tr join pf f using(market_id)").df()
rows = []
for mt in meets:
    end = int(pd.to_datetime(km[km.meet == mt].close_time.max()).timestamp()) - 3600
    for o in ("hold", "cut25", "cut50+", "hike"):
        a = kt[(kt.meet == mt) & (kt.out == o) & (kt.ts > end - 60 * 86400) & (kt.ts <= end)].copy()
        bb = pt[(pt.meet == mt) & (pt.out == o) & (pt.ts > end - 60 * 86400) & (pt.ts <= end)].copy()
        if a.empty or bb.empty: continue
        # hourly volume-weighted prices; Polymarket outcomes split over two markets (50 / 75+) are summed per hour
        a["h"] = a.ts // 3600; bb["h"] = bb.ts // 3600
        ka = a.groupby("h").apply(lambda e: np.average(e.p, weights=e["count"]), include_groups=False)
        pb_m = bb.groupby(["h", "market_id"]).apply(lambda e: np.average(e.p, weights=e.usd_amount + 1e-9), include_groups=False)
        nm = bb.groupby("h").market_id.nunique(); full = nm[nm == bb.market_id.nunique()].index
        pb = pb_m.groupby(level=0).sum().reindex(full)
        both = ka.index.intersection(pb.index)
        y = int(km[(km.meet == mt) & (km.out == o)].result.eq("yes").any())
        for h in both:
            rows.append(dict(meet=mt, out=o, ts=h * 3600, days_left=(end - h * 3600) / 86400, kalshi=ka[h], poly=pb[h], y=y))
X = pd.DataFrame(rows); X["gap"] = X.kalshi - X.poly
# arb: YES on cheaper venue, NO on dearer venue; costs at last price + 1c each leg + Kalshi taker fee on the Kalshi leg
def arb(r):
    if r.kalshi < r.poly:   # buy YES Kalshi, NO Polymarket
        k = r.kalshi + .01; p = (1 - r.poly) + .01; return 1 - k - p - taker_fee(k, "fed")
    k = (1 - r.kalshi) + .01; p = r.poly + .01; return 1 - k - p - taker_fee(k, "fed")
X["arb"] = X.apply(arb, axis=1); X.to_csv(f"{OUT}/fed_cross_venue_hourly.csv", index=False)
summ = X.groupby("meet").agg(hours=("ts", "nunique"), mean_abs_gap=("gap", lambda g: g.abs().mean()),
                             p95_abs_gap=("gap", lambda g: g.abs().quantile(.95)), arb_hours=("arb", lambda a: (a > 0).sum()),
                             best_arb=("arb", "max")).reset_index()
print(summ.round(4).to_string()); summ.to_csv(f"{OUT}/fed_cross_venue_summary.csv", index=False)
print("overall mean |gap|", X.gap.abs().mean().round(4), "share of hour-outcomes with arb>0:", (X.arb > 0).mean().round(4),
      "mean arb when >0:", X.arb[X.arb > 0].mean().round(4))
# who was right: Brier at 30/7/1 days before
acc = []
for dl in (30, 7, 1):
    e = X[(X.days_left - dl).abs() < 1]
    acc.append(dict(days_left=dl, n=len(e), brier_kalshi=((e.kalshi - e.y) ** 2).mean(), brier_poly=((e.poly - e.y) ** 2).mean()))
acc = pd.DataFrame(acc); print(acc.round(4).to_string()); acc.to_csv(f"{OUT}/fed_cross_venue_brier.csv", index=False)
# directional: on hours where |gap| > 3c, does the outcome side with Kalshi or Polymarket?  bet the cheaper venue's YES
big = X[X.gap.abs() > .03].copy()
big["bet_ret"] = np.where(big.gap < 0, (big.y - big.kalshi - .01 - taker_fee(big.kalshi + .01, "fed")) / (big.kalshi + .01),
                          (big.y - big.poly - .01) / (big.poly + .01))
print("gap>3c hour-outcomes:", len(big), "meetings:", big.meet.nunique(), "mean return buying the cheaper venue:", big.bet_ret.mean().round(4))

"""Options-flow reel (@bridgingcycles, Dec 2026): test the claims that can be tested with our data.

Claims (from the caption Joaquin pasted):
  1. Net drift: call premium piling in while price goes sideways -> look for longs.   (needs historical flow: not testable here)
  2. Gamma: near big strikes on expiration day price pins or snaps through.
  3. Vanna: after volatility is crushed, dealers buy back hedges, so dips get bought.
  4. Charm: hedges decay through the day, so NQ grinds one way into the close.
  5. Big expirations release it all; levels that held all month stop working.

Data: QQQ and SPY Tiingo IEX 1-min bars 2019-01..2026-10 (exp7-data release), daily QQQ/SPY/^VXN/^VIX closes
(papers-data release). NQ is proxied by QQQ (same index). Costs: 2 bp per round trip on the ETF.

    python flow.py EXP7_DIR PRICES_DIR OUT_DIR
"""
import sys, json, glob
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
import statsmodels.api as sm

EXP7, PRICES, OUT = map(Path, sys.argv[1:4])
OUT.mkdir(parents=True, exist_ok=True)
COST = 2e-4  # round trip, fraction


def daily_px(t):
    return pd.read_csv(PRICES / f"{t}.csv", index_col="date", parse_dates=True)


def panel(tk, days):
    d = pd.concat(pd.read_csv(f) for f in sorted(glob.glob(str(EXP7 / tk / "*.csv"))))
    d["t"] = pd.to_datetime(d["date"], utc=True).dt.tz_convert("America/New_York")
    d["day"] = d["t"].dt.tz_localize(None).dt.normalize()
    d["hm"] = d["t"].dt.strftime("%H:%M")
    d = d[d["day"].isin(days)]
    g = d.groupby("day")
    last = g["hm"].max()
    full = last[last >= "15:59"].index                     # drop half days
    d = d[d["day"].isin(full)]
    def at(hm, col="open"):                                 # price at the start of the minute hm
        x = d[d["hm"] == hm].set_index("day")[col]
        return x[~x.index.duplicated()]
    P = pd.DataFrame({"open": at("09:30"), "p1000": at("10:00"), "p1100": at("11:00"), "p1500": at("15:00"),
                      "p1530": at("15:30"), "close": at("15:59", "close")}).dropna()
    P["lo_to_1100"] = d[d["hm"] < "11:00"].groupby("day")["low"].min()
    return P


def nw_t(x, lags=5):
    x = pd.Series(x).dropna()
    if len(x) < 10:
        return np.nan
    m = sm.OLS(x.values, np.ones(len(x))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return float(m.tvalues[0])


def summarize(name, r, n_days_total, hold):
    """r: per-day net return of the rule on days it trades (0 on days it doesn't is implied)."""
    r = r.dropna()
    yrs = n_days_total / 252
    full = r.reindex(hold.index).fillna(0.0)
    ann = (1 + full).prod() ** (1 / yrs) - 1
    sh = full.mean() / full.std() * np.sqrt(252) if full.std() > 0 else np.nan
    a = sm.OLS(full.values, sm.add_constant(hold.values)).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    return {"test": name, "trades": int((r != 0).sum()), "mean_bp": round(r.mean() * 1e4, 2),
            "t": round(nw_t(r), 2), "gross_bp": round((r.mean() + COST) * 1e4, 2),
            "gross_t": round(nw_t(r + COST), 2),
            "gross_t_2023": round(nw_t(r[r.index >= "2023-01-01"] + COST), 2), "hit": round(float((r > 0).mean()), 3), "ann_pct": round(ann * 100, 2),
            "sharpe": round(float(sh), 2), "alpha_ann_pct": round(a.params[0] * 252 * 100, 2),
            "alpha_t": round(float(a.tvalues[0]), 2), "n_2023": int((r.index >= "2023-01-01").sum()),
            "p": float(2 * stats.norm.sf(abs(nw_t(r + COST))))}  # p tests the pattern itself (gross)


def opex_days(days):
    days = pd.DatetimeIndex(sorted(days))
    out = []
    for (y, m), _ in pd.Series(1, index=days).groupby([days.year, days.month]):
        fr = pd.date_range(f"{y}-{m:02d}-01", periods=31, freq="D")
        fr = fr[(fr.month == m) & (fr.weekday == 4)]
        third = fr[2]
        prev = days[days <= third]
        if len(prev):
            out.append(prev[-1])                          # holiday Friday -> Thursday
    return pd.DatetimeIndex(out)


rows, extra = [], {}
vxn = daily_px("^VXN")["close"]
for tk, voltk in (("QQQ", "^VXN"), ("SPY", "^VIX")):
    D = daily_px(tk)
    P = panel(tk, D.index)
    P["prev_close"] = D["close"].shift(1).reindex(P.index)   # daily close (same session close as 1-min)
    P = P.dropna(subset=["prev_close"])
    hold = (P["close"] / P["prev_close"] - 1)               # close-to-close, the buy-and-hold day
    N = len(P)
    yrs = N / 252
    extra[tk] = {"days": N, "start": str(P.index[0].date()), "end": str(P.index[-1].date()),
                 "hold_ann_pct": round(((1 + hold).prod() ** (1 / yrs) - 1) * 100, 2),
                 "hold_sharpe": round(hold.mean() / hold.std() * np.sqrt(252), 2)}
    lh = P["close"] / P["p1500"] - 1
    l30 = P["close"] / P["p1530"] - 1

    # --- Charm: "grinds one way into the close" ---------------------------------------------------
    rows.append(summarize(f"{tk} charm: long last hour every day", lh - COST, N, hold))
    s = np.sign(P["p1500"] / P["open"] - 1)
    rows.append(summarize(f"{tk} charm: follow open->15:00 direction, last hour", s * lh - COST, N, hold))
    s = np.sign(P["p1530"] / P["prev_close"] - 1)
    rows.append(summarize(f"{tk} charm: follow prev close->15:30, last 30 min", s * l30 - COST, N, hold))
    s = np.sign(P["p1000"] / P["prev_close"] - 1)
    rows.append(summarize(f"{tk} charm: first 30 min (incl. overnight) -> last 30 min (Gao et al.)", s * l30 - COST, N, hold))

    # --- Vanna: after a vol crush, dips get bought ------------------------------------------------
    V = daily_px(voltk)["close"]
    crush = (V / V.shift(1) - 1 <= -0.10).shift(1).reindex(P.index).fillna(False).astype(bool)  # known at prior close
    oc = P["close"] / P["open"] - 1
    rows.append(summarize(f"{tk} vanna: long open->close the day after a 10% {voltk} drop", oc[crush] - COST, N, hold))
    dip = (P["lo_to_1100"] / P["open"] - 1 <= -0.005)       # traded down 0.5% from the open by 11:00
    r11 = P["close"] / P["p1100"] - 1
    rows.append(summarize(f"{tk} vanna: buy 11:00 dip, day after vol crush", r11[crush & dip] - COST, N, hold))
    rows.append(summarize(f"{tk} baseline: buy 11:00 dip, any day", r11[dip] - COST, N, hold))
    a, b = r11[crush & dip], r11[dip & ~crush]
    extra[f"{tk}_vanna_dip_diff"] = {"crush_dip_bp": round(a.mean() * 1e4, 1), "other_dip_bp": round(b.mean() * 1e4, 1),
                                     "n_crush": int(len(a)), "welch_t": round(float(stats.ttest_ind(a, b, equal_var=False).statistic), 2)}
    rows[-1]["p"] = rows[-1]["p"]  # baseline is a comparison, kept in the Holm family anyway

    # --- Gamma: pin or snap near big strikes on monthly expiration --------------------------------
    ox = opex_days(P.index)
    fri = P.index[P.index.weekday == 4]
    is_ox = P.index.isin(ox)
    g = {}
    for K in (1.0, 5.0):
        dist = lambda p: (p - K * np.round(p / K)).abs() / K   # 0 = on a strike, 0.5 = halfway
        dc, d3 = dist(P["close"]), dist(P["p1500"])
        o, f = is_ox, P.index.isin(fri) & ~is_ox
        t_lvl = stats.ttest_ind(dc[o], dc[f], equal_var=False)
        chg = dc - d3
        t_chg = stats.ttest_ind(chg[o], chg[f], equal_var=False)
        near = d3 < 0.15                                     # within 15% of a strike gap at 15:00
        g[f"K{int(K)}"] = {"opex_close_dist": round(dc[o].mean(), 3), "other_fri_close_dist": round(dc[f].mean(), 3),
                           "uniform": 0.25, "t_level": round(float(t_lvl.statistic), 2), "p_level": float(t_lvl.pvalue),
                           "opex_dist_change_15_to_close": round(chg[o].mean(), 3),
                           "other_fri_dist_change": round(chg[f].mean(), 3), "t_change": round(float(t_chg.statistic), 2),
                           "p_change": float(t_chg.pvalue),
                           "near_at_1500_still_near_opex": round(float((dc[o & near] < 0.15).mean()), 3),
                           "near_at_1500_still_near_other": round(float((dc[f & near] < 0.15).mean()), 3),
                           "n_opex": int(o.sum()), "n_other_fri": int(f.sum())}
    lhabs = lh.abs()
    t_snap = stats.ttest_ind(lhabs[is_ox], lhabs[P.index.isin(fri) & ~is_ox], equal_var=False)
    g["last_hour_abs_move_bp"] = {"opex": round(lhabs[is_ox].mean() * 1e4, 1),
                                  "other_fri": round(lhabs[P.index.isin(fri) & ~is_ox].mean() * 1e4, 1),
                                  "t": round(float(t_snap.statistic), 2), "p": float(t_snap.pvalue)}
    # --- "Big expirations release it all": realized vol the week after monthly opex ------------------
    rv = hold.abs()
    wk_after = pd.Series(False, index=P.index)
    for d0 in ox:
        nxt = P.index[P.index > d0][:5]
        wk_after.loc[nxt] = True
    t_rel = stats.ttest_ind(rv[wk_after], rv[~wk_after], equal_var=False)
    g["week_after_opex_abs_daily_move_bp"] = {"after": round(rv[wk_after].mean() * 1e4, 1),
                                              "other": round(rv[~wk_after].mean() * 1e4, 1),
                                              "t": round(float(t_rel.statistic), 2), "p": float(t_rel.pvalue)}
    extra[f"{tk}_gamma"] = g
    for k, v in (("pin K5 level", g["K5"]["p_level"]), ("pin K5 change", g["K5"]["p_change"]),
                 ("pin K1 level", g["K1"]["p_level"]), ("snap last hour", g["last_hour_abs_move_bp"]["p"]),
                 ("release week after opex", g["week_after_opex_abs_daily_move_bp"]["p"])):
        rows.append({"test": f"{tk} gamma: {k}", "p": v})

T = pd.DataFrame(rows)
# Holm across every test in the family
order = T["p"].argsort().values
m = len(T)
adj = np.empty(m)
run = 0.0
for i, idx in enumerate(order):
    run = max(run, min(1.0, (m - i) * T["p"].iloc[idx]))
    adj[idx] = run
T["p_holm"] = adj.round(4)
T["p"] = T["p"].round(4)
T.to_csv(OUT / "tests.csv", index=False)
json.dump(extra, open(OUT / "extra.json", "w"), indent=1, default=float)
pd.set_option("display.width", 250, "display.max_columns", 20, "display.max_colwidth", 70)
print(T.to_string(index=False))
print(json.dumps(extra, indent=1, default=float))

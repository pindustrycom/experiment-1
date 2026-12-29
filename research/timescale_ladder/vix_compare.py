"""Does the ladder's SPY vol forecast beat the options market (VIX)? And does it time a short-vol trade better?

    python vix_compare.py LADDER_OUT_DIR VIX_CSV OUT_DIR

LADDER_OUT_DIR is ladder.py's output (ladder.pkl: every period's realized variance and every model's forecast).
VIX_CSV: daily ^VIX closes (papers-data release, prices/^VIX.csv). VIX is 30-calendar-day implied vol of the S&P 500.

1. Forecast race, month and day scales, test 2023-01 onwards (same split as ladder.py):
   - VIX at the previous close, as implied variance for the period ((VIX/100)^2 x 30/365 for a month, /252 for a day),
     rescaled by one constant fitted on 2019-2022 (realized variance here is intraday 1-minute plus the overnight gap,
     not the close-to-close variance VIX targets), exactly as ladder.py rescales every model;
   - the ladder (HAR + full ladder), HAR, and an encompassing mix: log rv on log VIX and log ladder, fitted 2019-2022.
   QLIKE (lower = better) and Diebold-Mariano t (Newey-West).
2. Trade: short a one-month SPX variance swap struck at VIX^2 at each month start (synthetic: P&L = (K - RV) / K,
   RV = close-to-close daily SPY returns, annualized x252). Always, or only when VIX^2 > the ladder's (or HAR's)
   forecast of the month, both in the same close-to-close units (each model's forecast times the 2019-2022 ratio of
   close-to-close to intraday+gap variance). Synthetic: the PR #13 tradeable versions (VX futures, ETPs) kept about
   60% of the synthetic Sharpe.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

TEST = pd.Timestamp("2023-01-01")


def nw_t(d, lags):
    d = np.asarray(d, float)
    n, m = len(d), d.mean()
    e = d - m
    v = e @ e / n
    for k in range(1, lags + 1):
        v += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    return float(m / np.sqrt(v / n))


def qlike(rv, v):
    return rv / v - np.log(rv / v) - 1


def main(lad, vix_csv, out):
    L = pd.read_pickle(f"{lad}/ladder.pkl")
    S, M = L["S"], L["models"]
    vix = pd.read_csv(vix_csv, parse_dates=["date"]).set_index("date")["close"].sort_index()
    res = {}
    for lvl, scale, lags in (("month", 30 / 365, 3), ("day", 1 / 252, 5)):
        f = S[lvl].copy()
        f["v_lad"] = np.exp(M["HAR + full ladder"][lvl]["h_hat_full"])
        f["v_har"] = np.exp(M["HAR (own 1/5/22 periods)"][lvl]["h_hat_full"])
        # VIX known at the close before the period starts
        f["vix"] = vix.reindex(pd.date_range(vix.index[0], f.start.max() + pd.Timedelta(days=1))).ffill(limit=3).shift(1).reindex(f.start).to_numpy()
        f = f[f.vix.notna() & np.isfinite(f.v_lad) & np.isfinite(f.v_har)].copy()
        f["v_vix_raw"] = (f.vix / 100) ** 2 * scale
        tr, te = f.start < TEST, f.start >= TEST
        f["v_vix"] = f.v_vix_raw * np.mean(f.rv[tr] / f.v_vix_raw[tr])
        # encompassing mix on logs, train only
        X = np.c_[np.ones(len(f)), np.log(f.v_vix_raw), np.log(f.v_lad)]
        b = np.linalg.lstsq(X[tr.to_numpy()], np.log(f.rv[tr]), rcond=None)[0]
        mix = np.exp(X @ b)
        f["v_mix"] = mix * np.mean(f.rv[tr] / mix[tr.to_numpy()])
        t = f[te]
        out_l = {"test_periods": int(te.sum()), "mix_coef_log_vix_log_ladder": [float(b[1]), float(b[2])]}
        base = {k: qlike(t.rv, t[k]) for k in ("v_vix", "v_lad", "v_har", "v_mix")}
        for k, q in base.items():
            out_l[k[2:]] = {"qlike": float(q.mean()), "vs_vix_%": float(100 * (q.mean() / base["v_vix"].mean() - 1)),
                            "dm_t_vs_vix": nw_t(q - base["v_vix"], lags) if k != "v_vix" else None,
                            "log_r2": float(1 - ((np.log(t.rv) - np.log(t[k])) ** 2).sum() / ((np.log(t.rv) - np.log(t.rv).mean()) ** 2).sum())}
        res[lvl] = out_l
        if lvl == "month":
            mon = f
    # ---- trade: monthly synthetic short variance swap
    d = S["day"].copy()
    d["mkey"] = d.start.dt.year * 100 + d.start.dt.month
    cc = d.groupby("mkey").agg(rv_cc=("r", lambda x: (x ** 2).sum()), n=("r", "size"))
    mon = mon.join(cc, on="key")
    tr = mon.start < TEST
    ratio = np.mean(mon.rv_cc[tr] / mon.rv[tr])                       # close-to-close vs intraday+gap, train
    mon["K"] = (mon.vix / 100) ** 2                                    # annual variance strike
    mon["rv_ann"] = mon.rv_cc * 252 / mon.n
    mon["pnl"] = (mon.K - mon.rv_ann) / mon.K
    for k in ("lad", "har"):
        mon[f"f_{k}"] = mon[f"v_{k}"] * ratio * 252 / mon.n           # forecast in the strike's units
        mon[f"on_{k}"] = mon.K > mon[f"f_{k}"]
    t = mon[mon.start >= TEST]
    trade = {}
    for name, w in (("always", np.ones(len(t))), ("ladder_gate", t.on_lad.to_numpy()), ("har_gate", t.on_har.to_numpy())):
        x = t.pnl.to_numpy() * w
        trade[name] = {"months_on": int(np.sum(w)), "mean_pct_of_strike": float(100 * x.mean()), "t": nw_t(x, 3),
                       "worst_pct": float(100 * x.min()), "share_months_won_when_on": float((t.pnl[w > 0] > 0).mean()) if np.sum(w) else None}
    # placebo: random gates that trade as many months as the ladder gate
    rng = np.random.default_rng(0)
    k, pl = int(t.on_lad.sum()), []
    for _ in range(5000):
        w = np.zeros(len(t))
        w[rng.choice(len(t), k, replace=False)] = 1
        pl.append(nw_t(t.pnl.to_numpy() * w, 3))
    trade["placebo_share_t_above_ladder"] = float(np.mean(np.array(pl) >= trade["ladder_gate"]["t"]))
    # gate quality: when on vs off
    trade["pnl_when_ladder_on"] = float(100 * t.pnl[t.on_lad].mean()) if t.on_lad.any() else None
    trade["pnl_when_ladder_off"] = float(100 * t.pnl[~t.on_lad].mean()) if (~t.on_lad).any() else None
    trade["train_2019_22_always_pct"] = float(100 * mon.pnl[tr].mean())
    res["trade_monthly_var_swap"] = trade
    res["vrp"] = {"vix2_over_realized_test": float((t.K / t.rv_ann).median()), "share_months_rv_below_strike": float((t.pnl > 0).mean())}
    mon.to_csv(f"{out}/vix_compare_monthly.csv", index=False)
    with open(f"{out}/vix_compare.json", "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main(*sys.argv[1:4])

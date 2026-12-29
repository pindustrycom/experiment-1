"""Vol signals on point-in-time S&P 500 stocks, 2019-10 to 2023-07 (free data, build.py panel).

    python study.py OUT_DIR

Part A - measuring vol: does the options market's IV, our HAR model on daily returns, or both forecast next month's
realized variance best, stock by stock? Pooled regressions on logs, fitted on an expanding window, scored only out of
sample (from the 13th month).

Part B - vol as a stock factor (Sharma, The Quantamental Revolution, ch.3-5): every month-end, rank members on each
signal (missing -> 50, then re-rank), long the top 5%, short the bottom 5% (equal weight), hold one month. Signs are
fixed in advance from the literature, so "higher score = expected to do better":
  vrp_hv    -(log IV - log 1m historical vol)            Bali & Hovakimian (2009): rich IV vs RV -> lower returns
  vrp_model -(log IV - log HAR forecast vol)             same, with our out-of-sample forecast (from month 13)
  slope     -(low-strike IV - high-strike IV) / ATM IV   Xing, Zhang & Zhao (2010): steep smirk -> lower returns
  curv      -wing IV / ATM IV                            convexity (Yan 2011 style jump-risk premium)
  d_iv      -(change in ATM IV over the month)           An, Ang, Bali & Cakici (2014): rising IV -> lower returns
  low_iv    -ATM IV                                      low-volatility anomaly (Ang et al. 2006)
  pc_vol    -(put volume / call volume)                  Pan & Poteshman (2006): put-heavy -> lower returns
Plus a walk-forward combination (equal weights for the first 24 months, then weights from the expanding mean IC,
perverse factors with spread < 0 and IC <= 0 dropped, max weight 1/3, ch.5). Costs 5 bp per side on turnover.
Beta-neutral version: the short leg scaled by the ratio of 3-year betas to the equal-weight member index.
Multiple testing: Holm over the 8 long-short tests.

The dataset doesn't say whether its moneyness buckets are call or put moneyness; on AAPL and the cross-section the
ITM side carries the higher IV, consistent with call moneyness (ITM = low strike), which is what slope assumes.
"""
from __future__ import annotations

import json
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
TAIL = 0.05
COST = 5e-4
SIGNALS = ["vrp_hv", "vrp_model", "slope", "curv", "d_iv", "low_iv", "pc_vol"]


def nw_t(x, lags=3):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 6:
        return np.nan
    e = x - x.mean()
    s = e @ e / n
    for k in range(1, lags + 1):
        s += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    return float(x.mean() / np.sqrt(s / n))


def holm(p):
    p = pd.Series(p).dropna().sort_values()
    m, adj, run = len(p), {}, 0.0
    for i, (k, v) in enumerate(p.items()):
        run = max(run, min(1.0, (m - i) * v))
        adj[k] = run
    return adj


# ------------------------------------------------------------------------------------------- Part A: forecasting
def forecasts(p):
    p = p.copy()
    lg = lambda x: np.log(np.maximum(x, 1e-6))  # noqa: E731
    p["y"] = lg(p.rv_next)
    p["l_iv"] = lg((p.ATM_IV / 100) ** 2)
    for k in ("rv1", "rv5", "rv22", "rv66"):
        p["l_" + k] = lg(p[k])
    sets = {"iv": ["l_iv"], "har": ["l_rv1", "l_rv5", "l_rv22", "l_rv66"], "har_iv": ["l_rv1", "l_rv5", "l_rv22", "l_rv66", "l_iv"]}
    months = sorted(p.date.unique())
    ok = p.ATM_IV.notna() & p.y.notna() & np.isfinite(p[sets["har_iv"]]).all(1)
    for name in sets:
        p["f_" + name] = np.nan
    for i, t in enumerate(months):
        if i < 12:
            continue
        tr = ok & (p.date < months[i - 1])          # rv_next of month i-1 is known only at month i's end
        te = (p.date == t) & ok
        for name, cols in sets.items():
            X = np.c_[np.ones(tr.sum()), p.loc[tr, cols]]
            b = np.linalg.lstsq(X, p.loc[tr, "y"], rcond=None)[0]
            p.loc[te, "f_" + name] = np.c_[np.ones(te.sum()), p.loc[te, cols]] @ b
    # HAR forecast for every member (vrp_model needs it even where y is missing)
    tr_all = p.date.isin(months[:12]) & ok
    p["f_har_any"] = np.nan
    for i, t in enumerate(months):
        if i < 12:
            continue
        tr = ok & (p.date < months[i - 1])
        cols = sets["har"]
        X = np.c_[np.ones(tr.sum()), p.loc[tr, cols]]
        b = np.linalg.lstsq(X, p.loc[tr, "y"], rcond=None)[0]
        te = (p.date == t) & np.isfinite(p[cols]).all(1)
        p.loc[te, "f_har_any"] = np.c_[np.ones(te.sum()), p.loc[te, cols]] @ b
    del tr_all
    oos = p[p.f_har_iv.notna()]
    out = {"months_oos": int(oos.date.nunique()), "rows_oos": len(oos)}
    for name, f in (("raw_iv2", oos.l_iv), ("raw_rv22", oos.l_rv22), ("iv_fit", oos.f_iv), ("har", oos.f_har), ("har_iv", oos.f_har_iv)):
        e = oos.y - f
        ss_naive = ((oos.y - oos.l_rv22) ** 2).sum()
        qlike = float((np.exp(oos.y - f) - (oos.y - f) - 1).mean())
        out[name] = {"rmse_log": float(np.sqrt((e ** 2).mean())), "r2_vs_rv22": float(1 - (e ** 2).sum() / ss_naive),
                     "bias_log": float(e.mean()), "qlike": qlike,
                     "cross_sectional_rank_corr": float(oos.groupby("date").apply(lambda g: g.y.corr(f.loc[g.index], method="spearman")).mean())}
    # is the IV improvement significant? monthly mean squared-error gain of har_iv over har
    gain = oos.groupby("date").apply(lambda g: ((g.y - g.f_har) ** 2 - (g.y - g.f_har_iv) ** 2).mean())
    out["har_iv_vs_har_mse_gain_t"] = nw_t(gain.to_numpy())
    gain2 = oos.groupby("date").apply(lambda g: ((g.y - g.f_iv) ** 2 - (g.y - g.f_har_iv) ** 2).mean())
    out["har_iv_vs_iv_mse_gain_t"] = nw_t(gain2.to_numpy())
    return p, out


# ------------------------------------------------------------------------------------------- Part B: factors
def signals(p):
    p["vrp_hv"] = -(np.log(p.ATM_IV / 100) - 0.5 * np.log(p.rv22))
    p["vrp_model"] = -(np.log(p.ATM_IV / 100) - 0.5 * p.f_har_any)
    p["slope"] = -(p.ITM_IV - p.OTM_IV) / p.ATM_IV
    p["curv"] = -((p.DITM_IV + p.DOTM_IV) / 2 / p.ATM_IV)
    p["d_iv"] = -np.log(p.ATM_IV / p.ATM_IV_prev)
    p["low_iv"] = -p.ATM_IV
    p["pc_vol"] = -np.log((p.puts_contracts_traded + 1) / (p.calls_contracts_traded + 1))
    return p


def rank50(s):
    r = s.rank(pct=True) * 100
    return r.fillna(50.0).rank(pct=True)


def betas(r, months):
    """3-year (756-day, min 252) beta of each member to the equal-weight member index, at each month end."""
    mkt = r.mean(1)
    out = {}
    for t in months:
        w = r.loc[:t].iloc[-756:]
        m = mkt.loc[w.index]
        v = m.var()
        out[t] = w.apply(lambda x: x.cov(m) / v if x.notna().sum() >= 252 else np.nan)
    return pd.DataFrame(out).T


def portfolio(g, score, beta):
    """Top / bottom 5% tails of the ranked score; returns long, short, ls, beta-neutral ls and the weights."""
    s = rank50(score)
    n = max(int(round(TAIL * len(s))), 5)
    order = s.sort_values()
    lo, hi = order.index[:n], order.index[-n:]
    rl, rs = g.loc[hi, "ret_next"].fillna(0).mean(), g.loc[lo, "ret_next"].fillna(0).mean()
    bl, bs_ = beta.reindex(g.loc[hi, "ticker"]).mean(), beta.reindex(g.loc[lo, "ticker"]).mean()
    k = bl / bs_ if np.isfinite(bl) and np.isfinite(bs_) and bs_ > 0.2 else 1.0
    return rl, rs, set(g.loc[hi, "ticker"]), set(g.loc[lo, "ticker"]), k


def factor_tests(p, r):
    months = sorted(p.date.unique())
    beta = betas(r, months)
    mkt_next = p.groupby("date").ret_next.mean()
    res, monthly, ics = {}, {}, {}
    for sig in SIGNALS + (["combo"] if "combo" in p else []):
        rows, prev_l, prev_s = [], set(), set()
        for t in months:
            g = p[p.date == t].set_index(p[p.date == t].index)
            if sig == "combo":
                if "combo" not in g or g.combo.isna().all():
                    continue
                score = g.combo
            else:
                if g[sig].notna().mean() < 0.5:
                    continue
                score = g[sig]
            rl, rs, L, S, k = portfolio(g, score, beta.loc[t])
            n = max(len(L), 1)
            turn = (len(L - prev_l) + len(S - prev_s)) / n if prev_l else 1.0   # names swapped, both legs (0-2)
            prev_l, prev_s = L, S
            cost = 2 * COST * turn                        # a swapped name is one sale plus one purchase
            ic = g.ret_next.corr(score, method="spearman")
            rows.append({"date": t, "long": rl, "short": rs, "ls": rl - rs - cost, "ls_bn": rl - k * rs - cost,
                         "long_ex": rl - mkt_next.loc[t] - COST * turn, "ic": ic, "turnover": turn})
        x = pd.DataFrame(rows).set_index("date")
        monthly[sig] = x
        ics[sig] = x.ic
        res[sig] = {"months": len(x), "ls_mean_pct_month": float(x.ls.mean() * 100), "ls_t": nw_t(x.ls),
                    "ls_bn_mean_pct_month": float(x.ls_bn.mean() * 100), "ls_bn_t": nw_t(x.ls_bn),
                    "long_vs_ew_pct_month": float(x.long_ex.mean() * 100), "long_vs_ew_t": nw_t(x.long_ex),
                    "ic_mean": float(x.ic.mean()), "ic_t": nw_t(x.ic), "turnover": float(x.turnover.mean()),
                    "ls_ann": float((1 + x.ls).prod() ** (12 / len(x)) - 1),
                    "by_year_ls": x.ls.groupby(x.index.year).sum().round(4).to_dict()}
    return res, monthly


def combo(p, monthly):
    """Walk-forward combination: weights from information known before each month."""
    months = sorted(p.date.unique())
    p["combo"] = np.nan
    for i, t in enumerate(months):
        g = p[p.date == t]
        ranks = pd.DataFrame({s: rank50(g[s]) for s in SIGNALS}, index=g.index)
        past = {s: monthly[s][monthly[s].index < months[i - 1]] if i else monthly[s].iloc[:0] for s in SIGNALS}
        if i < 24:
            w = pd.Series(1.0, index=SIGNALS)
        else:
            ic = pd.Series({s: past[s].ic.mean() for s in SIGNALS})
            spread = pd.Series({s: past[s].ls.mean() for s in SIGNALS})
            w = ic.clip(lower=0).where(~((spread < 0) & (ic <= 0)), 0.0)
            if w.sum() <= 0:
                w = pd.Series(1.0, index=SIGNALS)
        w = w / w.sum()
        for _ in range(5):                       # cap at 1/3, re-spread the excess
            w = w.clip(upper=1 / 3)
            w = w / w.sum() if w.sum() > 0 else w
        p.loc[g.index, "combo"] = ranks @ w.reindex(SIGNALS).fillna(0)
    return p


def main(out):
    p = pd.read_parquet(f"{out}/panel.parquet")
    r = pd.read_parquet(f"{out}/daily_rv.parquet")
    p = p.reset_index(drop=True)
    p, fc = forecasts(p)
    p = signals(p)
    res, monthly = factor_tests(p, r)                   # first pass (single factors) gives the combo its past ICs
    p = combo(p, monthly)
    res, monthly = factor_tests(p, r)
    global TAIL
    robust = {}
    for tail in (0.10, 0.20):                          # wider tails as a robustness check (combo weights unchanged)
        TAIL = tail
        rr, _ = factor_tests(p, r)
        robust[f"tail_{int(tail * 100)}"] = {k: {"ls_mean_pct_month": v["ls_mean_pct_month"], "ls_t": v["ls_t"]} for k, v in rr.items()}
    TAIL = 0.05
    pv = {}
    from scipy.stats import norm
    for k, v in res.items():
        pv[k] = 2 * (1 - norm.cdf(abs(v["ls_t"]))) if np.isfinite(v["ls_t"]) else np.nan
    adj = holm(pv)
    for k in res:
        res[k]["p"] = pv[k]
        res[k]["holm_p"] = adj.get(k, np.nan)
    ew = p.groupby("date").ret_next.mean()
    out_js = {"data": {"months": int(p.date.nunique()), "first": str(p.date.min().date()), "last": str(p.date.max().date()),
                       "members_total": int(p.ticker.nunique()), "rows": len(p),
                       "iv_coverage": float(p.ATM_IV.notna().mean())},
              "ew_universe": {"mean_pct_month": float(ew.mean() * 100), "ann": float((1 + ew).prod() ** (12 / len(ew)) - 1)},
              "forecast": fc, "factors": res, "robust_tails": robust}
    with open(f"{out}/results.json", "w") as fh:
        json.dump(out_js, fh, indent=1, default=float)
    pd.concat({k: v for k, v in monthly.items()}, names=["signal"]).to_csv(f"{out}/factor_monthly.csv")
    print(json.dumps(out_js["forecast"], indent=1, default=float))
    tab = pd.DataFrame(res).T[["months", "ls_mean_pct_month", "ls_t", "holm_p", "ls_bn_mean_pct_month", "ls_bn_t",
                                "long_vs_ew_pct_month", "long_vs_ew_t", "ic_mean", "ic_t", "turnover", "ls_ann"]]
    print(tab.astype(float).round(3).to_string())
    print("EW universe", out_js["ew_universe"])
    print(pd.DataFrame({k: {s: v[s]["ls_t"] for s in v} for k, v in robust.items()}).round(2).to_string())


if __name__ == "__main__":
    main(sys.argv[1])

"""Real merger arbitrage funds and ETFs vs SPY and T-bills (net of their fees and trading costs).

MERFX The Merger Fund (1989), ARBFX The Arbitrage Fund (2000), MNA IQ Merger Arbitrage ETF (2009), MRGR ProShares Merger
ETF (2012), ARB AltShares Merger Arbitrage ETF (2020), EVNT AltShares Event-Driven ETF (2021). Yahoo adjusted closes
(dividends reinvested). T-bills: the 13-week rate (^IRX). Monthly returns.

Tests per fund (Holm across all of them, with the deal backtest's tests added in study.py):
  excess   mean return over T-bills > 0 (Newey-West t)
  alpha    intercept of excess return on SPY excess return (Newey-West t)
Also: beta in up and down SPY months (Mitchell and Pulvino 2001: merger arb pays like a short index put), worst month.

    python funds.py FUNDS.csv OUT.json
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm

FUNDS = ["MERFX", "ARBFX", "MNA", "MRGR", "ARB", "EVNT"]


def monthly(px: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    m = px.resample("ME").last()
    r = m[[c for c in m.columns if c != "^IRX"]].pct_change(fill_method=None)
    rf = (px["^IRX"].resample("ME").mean() / 100 / 12).shift(1)
    return r, rf


def nw(y: pd.Series, X: pd.DataFrame | None = None, lags: int = 3):
    X = np.ones((len(y), 1)) if X is None else sm.add_constant(np.asarray(X, dtype=float), has_constant="add")
    return sm.OLS(y.values, X).fit(cov_type="HAC", cov_kwds={"maxlags": lags})


def stats(r: pd.Series, rf: pd.Series, spy: pd.Series) -> dict:
    d = pd.concat([r, rf, spy], axis=1, keys=["r", "rf", "spy"], sort=True).dropna()
    ex, mex = d["r"] - d["rf"], d["spy"] - d["rf"]
    eq = (1 + d["r"]).cumprod()
    n = len(d) / 12
    f1 = nw(ex)
    f2 = nw(ex, mex.rename("mkt").to_frame())
    up, dn = mex > 0, mex <= 0
    bu = nw(ex[up], mex[up].to_frame()).params[1]
    bd = nw(ex[dn], mex[dn].to_frame()).params[1]
    return {
        "start": str(d.index[0].date()), "end": str(d.index[-1].date()), "years": round(n, 1),
        "cagr": round(eq.iloc[-1] ** (1 / n) - 1, 4),
        "spy_cagr": round((1 + d["spy"]).prod() ** (1 / n) - 1, 4),
        "tbill_cagr": round((1 + d["rf"]).prod() ** (1 / n) - 1, 4),
        "vol": round(d["r"].std() * np.sqrt(12), 4),
        "sharpe": round(ex.mean() / ex.std() * np.sqrt(12), 2),
        "spy_sharpe": round(mex.mean() / mex.std() * np.sqrt(12), 2),
        "max_dd": round(float((eq / eq.cummax() - 1).min()), 4),
        "worst_month": round(float(d["r"].min()), 4), "worst_month_date": str(d["r"].idxmin().date()),
        "excess_pa": round(ex.mean() * 12, 4), "excess_t": round(float(f1.tvalues[0]), 2), "excess_p": float(f1.pvalues[0]),
        "alpha_pa": round(f2.params[0] * 12, 4), "alpha_t": round(float(f2.tvalues[0]), 2), "alpha_p": float(f2.pvalues[0]),
        "beta": round(float(f2.params[1]), 3), "beta_up": round(float(bu), 3), "beta_down": round(float(bd), 3),
    }


def main(path: str, out: str) -> None:
    px = pd.read_csv(path, index_col=0, parse_dates=True)
    r, rf = monthly(px)
    res = {}
    for f in FUNDS:
        res[f] = stats(r[f], rf, r["SPY"])
    common = r[["MERFX", "ARBFX", "MNA", "MRGR"]].dropna().index
    res["common_window"] = {f: stats(r[f].loc[common], rf, r["SPY"]) for f in ["MERFX", "ARBFX", "MNA", "MRGR"]}
    since = r.index >= "2020-06-30"
    res["since_2020"] = {f: stats(r[f][since], rf, r["SPY"]) for f in ["MERFX", "ARBFX", "MNA", "MRGR", "ARB"]}
    res["by_year"] = {f: {str(y): round(float((1 + g).prod() - 1), 4) for y, g in r[f].dropna().groupby(r[f].dropna().index.year)}
                      for f in ["MERFX", "MNA", "SPY"]}
    res["tbill_by_year"] = {str(y): round(float((1 + g).prod() - 1), 4) for y, g in rf.dropna().groupby(rf.dropna().index.year)}
    json.dump(res, open(out, "w"), indent=1)
    t = pd.DataFrame({k: v for k, v in res.items() if k in FUNDS}).T
    print(t[["start", "years", "cagr", "spy_cagr", "tbill_cagr", "vol", "sharpe", "spy_sharpe", "max_dd", "alpha_pa", "alpha_t",
             "beta", "beta_up", "beta_down", "worst_month_date"]].to_string())
    print(pd.DataFrame(res["since_2020"]).T[["cagr", "spy_cagr", "tbill_cagr", "sharpe", "alpha_pa", "alpha_t", "beta"]].to_string())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

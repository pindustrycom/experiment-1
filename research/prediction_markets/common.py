"""Shared helpers for the prediction-market study (paper research only)."""
import math, os
import numpy as np, pandas as pd

WORK = os.environ.get("PM_WORK", "/home/user/work")
OUT = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(OUT, exist_ok=True)

GROUPS = {
    "index": ["INX", "INXD", "INXU", "INXDU", "INXZ", "INXW", "NASDAQ100", "NASDAQ100D", "NASDAQ100U", "NASDAQ100DU",
              "NASDAQ100Z", "NASDAQ100W"],
    "fed": ["FED", "FEDDECISION"],
    "macro": ["CPI", "CPICORE", "CPIYOY", "CPICOREYOY", "PAYROLLS", "U3", "GDP", "PCECORE", "JOBLESSCLAIMS"],
    "rates_fx_oil_gas": ["TNOTED", "TNOTEW", "USDJPY", "USDJPYH", "EURUSD", "EURUSDH", "WTI", "WTIW", "GAS", "AAAGASM",
                         "AAAGASW"],
    "crypto": ["BTC", "BTCD", "ETH", "ETHD"],
}
SERIES2GROUP = {s: g for g, ss in GROUPS.items() for s in ss}


def taker_fee(p, group, mult=None):
    """Kalshi taker fee per contract in dollars: ceil-to-cent of k*P*(1-P) (k=0.07; S&P/Nasdaq series 0.035).
    Rounding is per order; for a 100-contract order the per-contract rounding is negligible, so no ceil here."""
    k = mult if mult is not None else (0.035 if group == "index" else 0.07)
    return k * p * (1 - p)


def holm(pvals):
    p = np.asarray(pvals, float); n = len(p); o = np.argsort(p); adj = np.empty(n); run = 0
    for i, j in enumerate(o):
        run = max(run, (n - i) * p[j]); adj[j] = min(1, run)
    return adj


def day_ttest(daily):
    """t-stat and two-sided p of mean daily PnL with Newey-West (5 lags) standard error."""
    x = np.asarray(daily, float); x = x[~np.isnan(x)]; n = len(x)
    if n < 10:
        return np.nan, np.nan
    m = x.mean(); e = x - m; L = 5
    v = e @ e / n
    for l in range(1, L + 1):
        v += 2 * (1 - l / (L + 1)) * (e[l:] @ e[:-l]) / n
    t = m / math.sqrt(v / n) if v > 0 else np.nan
    from scipy.stats import norm
    return t, 2 * (1 - norm.cdf(abs(t)))

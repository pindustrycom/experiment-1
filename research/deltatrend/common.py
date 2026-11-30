"""Shared loaders and stats for the DeltaTrend tests (research only, paper only)."""
import glob, gzip, os
import numpy as np
import pandas as pd

DATA = os.environ.get("DT_DATA", "/tmp/deltatrend-data")
NY = "America/New_York"


def load_cfd(sym="USATECHIDXUSD", lo=None, hi=None):
    """1-min Dukascopy BID candles -> DataFrame indexed by NY time, prices in index points."""
    fs = sorted(glob.glob(f"{DATA}/{sym}_*.csv.gz"))
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    d["utc"] = pd.to_datetime(d["utc"], utc=True)
    d = d.drop_duplicates("utc").set_index("utc").sort_index()
    med = d["close"].iloc[-50000:].median()
    scale = 10 ** int(np.floor(np.log10(med / 20000 if "TECH" in sym else med / 6000) + 0.5))
    for c in ["open", "high", "low", "close"]:
        d[c] = d[c] / scale
    d.index = d.index.tz_convert(NY)
    if lo: d = d[d.index >= lo]
    if hi: d = d[d.index < hi]
    return d


def session_day(idx):
    """Futures trading day: a bar at/after 18:00 NY belongs to the next calendar day."""
    t = idx.tz_localize(None)
    return (t + pd.to_timedelta((t.hour >= 18).astype(int), unit="D")).normalize()


def tstat(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    return x.mean() / (x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 2 and x.std() > 0 else np.nan


def holm(pvals):
    p = np.asarray(pvals, float); o = np.argsort(p); m = len(p); out = np.empty(m); run = 0
    for k, i in enumerate(o):
        run = max(run, min(1, (m - k) * p[i])); out[i] = run
    return out


def daily_stats(pnl, capital):
    """pnl: Series of $ per trading day (0 on no-trade days). Returns summary dict."""
    r = pnl / capital
    yrs = len(r) / 252
    eq = capital + pnl.cumsum()
    dd = (eq / eq.cummax() - 1).min()
    return dict(days=len(r), total_usd=round(pnl.sum()), cagr_simple=round(pnl.sum() / capital / yrs * 100, 2),
                sharpe=round(r.mean() / r.std() * np.sqrt(252), 2) if r.std() > 0 else np.nan,
                maxdd_pct=round(dd * 100, 1), t=round(tstat(r), 2))

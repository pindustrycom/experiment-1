"""Shared loaders and the test engine for the short squeeze / borrow fee study.

Data (DATA dir, default /tmp/data):
  prices.parquet, membership_intervals.parquet  point-in-time S&P 500 (github.com/Johnbrick123/sp500-data, dead names kept)
  finra_si.parquet (+ finra_si_recent.parquet)  FINRA bi-monthly short interest, all US listed names, 2017-12 onwards
  px_*.parquet                                  yfinance daily adjusted closes for the broad universe + SPY (survivors only)
  shvol_YYYY.parquet, sec_ftd.parquet, iborrowdesk.parquet   daily short volume, fails-to-deliver, IBKR borrow fees
"""
import glob, os, re
import numpy as np, pandas as pd
from scipy import stats

DATA = os.environ.get("SQ_DATA", "/tmp/data")
COST = {"sp500": 5e-4, "broad": 25e-4}   # per side, Sharma ch.9: S&P 500 ~5 bp, full universe ~25 bp


def bdays_after(dates, idx, k):
    """For each date, the k-th trading day in idx strictly after it."""
    pos = idx.searchsorted(pd.DatetimeIndex(dates), side="right") + (k - 1)
    pos = np.clip(pos, 0, len(idx) - 1)
    return idx[pos]


def load_sp500():
    p = pd.read_parquet(f"{DATA}/prices.parquet", columns=["date", "ticker", "adj_close"])
    p = p[p.date >= "2017-01-01"]
    P = p.pivot(index="date", columns="ticker", values="adj_close").sort_index()
    P.index = pd.DatetimeIndex(P.index).astype("datetime64[ns]")
    m = pd.read_parquet(f"{DATA}/membership_intervals.parquet")
    M = pd.DataFrame(False, index=P.index, columns=P.columns)
    for t, s, e in m[["ticker", "start", "end"]].itertuples(index=False):
        if t in M.columns:
            M.loc[(M.index >= s) & (M.index <= (e if pd.notna(e) else M.index[-1])), t] = True
    # FINRA symbol for each label: strip the -YYYYMM dead suffix and the class dash (BRK-B -> BRKB)
    sym = {c: re.sub(r"-\d{6}$", "", c).replace("-", "") for c in P.columns}
    return P, M, sym


def load_broad():
    fs = sorted(glob.glob(f"{DATA}/px_px*.parquet"))
    p = pd.concat([pd.read_parquet(f) for f in fs])
    p["ticker"] = p.ticker.str.replace("-", "", regex=False)
    p = p.dropna(subset=["close"]).drop_duplicates(["date", "ticker"])
    P = p.pivot(index="date", columns="ticker", values="close").sort_index()
    V = p.pivot(index="date", columns="ticker", values="volume").sort_index()
    P.index = V.index = pd.DatetimeIndex(P.index).astype("datetime64[ns]")
    return P, V


FUNDS = (r"(?i)\bETF|\bETN|Exchange.Traded|\bFunds?\b|Fd\b|Series Tr|\bTru$|\bTr\b|Trust Tru|Daily Ta|\b[23]X\b|Inverse|"
         r"Leveraged|iShares|SPDR|Invesco|Vanguard|ProShares|Direxion|Global X|WisdomTree|VanEck|Schwab Str|Defiance|"
         r"GraniteShares|Roundhill|YieldMax|Tidal|Amplify|Pacer|BetaBuilders|Innovator|First Trust|Investment Managers|"
         r"Listed Funds|AdvisorShares|Angel Oak|Neuberger|Nuveen|Eaton Vance|PIMCO|Calamos|Cohen & Steers|abrdn|"
         r"Acquisition|Acquisiti|Equity Partners|Merger Corp|SPAC|Warrant|\bUnits?\b|Rights|Preferred|Pfd|%|Notes|Debent")


def load_si():
    d = pd.read_parquet(f"{DATA}/finra_si.parquet")
    if os.path.exists(f"{DATA}/finra_si_recent.parquet"):
        r = pd.read_parquet(f"{DATA}/finra_si_recent.parquet")
        if len(r):
            r = r[d.columns.intersection(r.columns)]
            d = pd.concat([d, r[~r.settlementDate.isin(d.settlementDate.unique())]])
    d = d[d.marketClassCode.isin(["NYSE", "NNM", "SC", "AMEX", "IEX"])]   # ARCA / BZX listings are almost all ETFs
    # FINRA truncates names at 30 characters; drop funds, ETFs, leveraged products and SPACs by name
    d = d[~d.issueName.fillna("").str.contains(FUNDS, regex=True)]
    d["settlementDate"] = pd.to_datetime(d.settlementDate)
    for c in ["currentShortPositionQuantity", "previousShortPositionQuantity", "averageDailyVolumeQuantity", "daysToCoverQuantity"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.drop_duplicates(["settlementDate", "symbolCode"], keep="last")
    piv = lambda c: d.pivot(index="settlementDate", columns="symbolCode", values=c).sort_index()
    return {"si": piv("currentShortPositionQuantity"), "prev": piv("previousShortPositionQuantity"),
            "adv": piv("averageDailyVolumeQuantity"), "dtc": piv("daysToCoverQuantity")}


def nw_t(x, lags=2):
    """Newey-West t-stat of the mean of x."""
    x = np.asarray(x, float); x = x[~np.isnan(x)]; n = len(x)
    if n < 8:
        return np.nan, np.nan
    e = x - x.mean(); g0 = e @ e / n; s = g0
    for l in range(1, lags + 1):
        s += 2 * (1 - l / (lags + 1)) * (e[l:] @ e[:-l]) / n
    t = x.mean() / np.sqrt(s / n)
    return t, 2 * stats.t.sf(abs(t), n - 1)


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); out = np.empty(m); run = 0
    for i, j in enumerate(o):
        run = max(run, min(1, (m - i) * p[j])); out[j] = run
    return out


def hold_returns(P, dates):
    """Per-ticker buy-and-hold return from each date to the next (delisted names: last traded price, i.e. exit at the last close)."""
    Pf = P.ffill(limit=None)
    A = Pf.loc[dates]
    R = A.shift(-1) / A - 1
    R[P.loc[dates].isna()] = np.nan  # must trade on the formation day
    return R.iloc[:-1]


def book(R, sel, cost, prev=None):
    """Equal-weight return of the selected names per period, net of turnover costs. sel: dict date -> list of tickers."""
    out, last = {}, set()
    for d in R.index:
        names = [t for t in sel.get(d, []) if t in R.columns]
        r = R.loc[d, names].dropna() if names else pd.Series(dtype=float)
        cur = set(names)
        if not cur:
            out[d] = (0.0, 0, 0.0, 0.0, 0.0); last = cur; continue
        turn = 1.0 if not last else 1 - len(cur & last) / max(len(cur), 1)
        g = r.mean() if len(r) else 0.0
        out[d] = (g - 2 * cost * turn, len(cur), turn, g, 2 * cost * turn)
        last = cur
    return pd.DataFrame(out, index=["ret", "n", "turn", "gross", "cost"]).T


def ls(lo, hi):
    """Long lo, short hi: gross spread minus the trading costs of both legs."""
    return (lo.gross - hi.gross) - (lo.cost + hi.cost)


def summarize(name, uni, ex, per_year, extra=None):
    ex = pd.Series(ex).dropna()
    t, p = nw_t(ex.values)
    row = {"test": name, "universe": uni, "periods": len(ex), "start": str(ex.index.min().date()) if len(ex) else "",
           "ann_excess_%": round(100 * ex.mean() * per_year, 2), "ann_vol_%": round(100 * ex.std() * np.sqrt(per_year), 2),
           "hit_%": round(100 * (ex > 0).mean(), 1), "t_nw": round(t, 2), "p": p}
    if extra:
        row.update(extra)
    return row

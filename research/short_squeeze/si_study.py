"""Short interest / days-to-cover tests, FINRA bi-monthly data, 2018-2026.

Timing: FINRA publishes ~7 business days after the settlement date, so each book is formed at the close of the
8th trading day after settlement and held to the next formation date (about half a month). No look-ahead.

Universes:
  sp500  point-in-time S&P 500 members (dead names kept, exit at last traded price), 5 bp per side
  broad  every US-listed common stock with price >= $5 and 20-day $ volume >= $2M (yfinance; survivors only), 25 bp per side

Books (equal weight):
  low_minus_high_dtc  lowest-decile minus highest-decile days to cover (classic: shorts are right), short leg pays borrow
  avoid_high_dtc      universe without the top DTC decile, vs the whole universe equal-weighted (long-only use of the signal)
  top_dtc_long        top DTC decile, vs SPY (naive "buy the most shorted")
  squeeze_long        top DTC decile AND top-tercile 20-day return (high short interest + rising price), vs SPY
  squeeze_strict      top 5% DTC AND 20-day return > +25% (broad only), vs SPY
  short_covering      top DTC decile, short interest falling (bottom tercile change) and price up, vs SPY
  si_rise_ls          short interest change: bottom decile minus top decile (shorts piling in = bad news)
"""
import json, sys
import numpy as np, pandas as pd
from common import (COST, ls, ls, bdays_after, book, hold_returns, holm, load_broad, load_si, load_sp500, summarize)

BORROW = {"sp500": 0.004, "broad": 0.022}   # annual borrow on the high-DTC short leg: IBKR 2026-12-07 mean fee, top decile (borrow_snapshot.py)
PER_YEAR = 24


def deciles(x, q):
    r = x.rank(pct=True)
    return r


def run(uni, P, U, si, spy, DV=None, DV120=None):
    """P: prices (date x FINRA symbol), U: universe mask (same shape)."""
    idx = P.index
    sdates = si["dtc"].index[si["dtc"].index >= idx[0] + pd.Timedelta(days=40)]
    form = pd.DatetimeIndex(bdays_after(sdates, idx, 8)).unique()
    smap = dict(zip(bdays_after(sdates, idx, 8), sdates))
    form = form[form <= idx[-1]]
    R = hold_returns(P, form)
    r20 = P.ffill().loc[form] / P.ffill().shift(20).loc[form] - 1
    spy_r = spy.loc[form].shift(-1) / spy.loc[form] - 1 if spy is not None else None
    sel = {k: {} for k in ["low", "high", "all", "avoid", "sq", "sq5", "cover", "dsi_lo", "dsi_hi"]}
    nuni = []
    for f in form[:-1]:
        s = smap[f]
        u = U.loc[f]; names = u[u].index
        # FINRA floors daysToCover at 1.00, so rank the raw ratio short interest / average daily volume instead
        dtc = (si["si"].loc[s] / si["adv"].loc[s]).reindex(names).replace([np.inf, -np.inf], np.nan).dropna()
        if DV is not None:
            # yfinance prices are split-adjusted, so a $5 filter on them lets reverse-split penny stocks in.
            # $ volume is split-invariant; raw price ~ 20-day $ volume / FINRA's (unadjusted) average daily volume.
            raw_px = (DV.loc[f].reindex(dtc.index) / si["adv"].loc[s].reindex(dtc.index))
            dtc = dtc[raw_px >= 5]
            # FINRA's ADV covers only the half-month, so a volume spike (pump, meme day) makes short interest look tiny.
            # Use ~6 months of volume instead: shares/day ~ 120-day $ volume / raw price.
            dtc = (si["si"].loc[s].reindex(dtc.index) * raw_px[dtc.index] / DV120.loc[f].reindex(dtc.index)).dropna()
        names = dtc.index
        nuni.append(len(names))
        if len(names) < 50:
            continue
        rk = dtc.rank(pct=True)
        mom = r20.loc[f].reindex(names)
        mrk = mom.rank(pct=True)
        dsi = np.log(si["si"].loc[s].reindex(names) / si["prev"].loc[s].reindex(names)).replace([np.inf, -np.inf], np.nan)
        drk = dsi.rank(pct=True)
        sel["low"][f] = list(rk[rk <= 0.1].index); sel["high"][f] = list(rk[rk > 0.9].index)
        sel["all"][f] = list(names); sel["avoid"][f] = list(rk[rk <= 0.9].index)
        sel["sq"][f] = list(rk[(rk > 0.9) & (mrk > 2 / 3)].index)
        sel["sq5"][f] = list(rk[(rk > 0.95) & (mom > 0.25)].index)
        sel["cover"][f] = list(rk[(rk > 0.9) & (drk < 1 / 3) & (mom > 0)].index)
        sel["dsi_lo"][f] = list(drk[drk <= 0.1].index); sel["dsi_hi"][f] = list(drk[drk > 0.9].index)
    c = COST[uni]
    B = {k: book(R, v, c) for k, v in sel.items()}
    rows, series = [], {}
    half = BORROW[uni] / PER_YEAR
    lsr = ls(B["low"], B["high"]) - half
    rows.append(summarize("low_minus_high_dtc", uni, lsr, PER_YEAR, {"avg_names": int(B["high"].n.mean()),
                "ann_gross_excess_%": round(100 * (B["low"].gross - B["high"].gross).mean() * PER_YEAR, 2)})); series["low_minus_high_dtc"] = lsr
    ex = B["avoid"].ret - B["all"].ret
    rows.append(summarize("avoid_high_dtc_vs_universe", uni, ex, PER_YEAR)); series["avoid_high_dtc"] = ex
    bench = spy_r.reindex(R.index) if spy_r is not None else B["all"].ret
    bname = "SPY" if spy_r is not None else "universe EW"
    for k, nm in [("high", "top_dtc_long"), ("sq", "squeeze_long"), ("sq5", "squeeze_strict"), ("cover", "short_covering")]:
        if uni == "sp500" and k == "sq5":
            continue
        b = B[k]; ok = b.n > 0
        ex = (b.ret - bench)[ok]
        rows.append(summarize(f"{nm}_vs_{bname}", uni, ex, PER_YEAR,
                              {"avg_names": round(b.n[ok].mean(), 1), "periods_invested_%": round(100 * ok.mean(), 1),
                               "ann_return_%": round(100 * b.ret[ok].mean() * PER_YEAR, 2),
                               "ann_gross_excess_%": round(100 * (b.gross - bench)[ok].mean() * PER_YEAR, 2),
                               "ann_cost_%": round(100 * b.cost[ok].mean() * PER_YEAR, 2)}))
        series[nm] = ex
        # also vs the universe equal weight (size/beta neutral-ish comparison)
        ex2 = (b.ret - B["all"].ret)[ok]
        rows.append(summarize(f"{nm}_vs_universe", uni, ex2, PER_YEAR, {"avg_names": round(b.n[ok].mean(), 1)}))
    ls2 = ls(B["dsi_lo"], B["dsi_hi"])
    rows.append(summarize("si_fall_minus_si_rise", uni, ls2, PER_YEAR,
                {"ann_gross_excess_%": round(100 * (B["dsi_lo"].gross - B["dsi_hi"].gross).mean() * PER_YEAR, 2)})); series["si_fall_minus_si_rise"] = ls2
    for r in rows:
        r["avg_universe"] = int(np.mean(nuni))
    return rows, pd.DataFrame(series), B, bench


def main(out="results"):
    import os
    os.makedirs(out, exist_ok=True)
    si = load_si()
    rows, eq = [], {}
    spy = None
    try:
        BP, BV = load_broad()
        spy = BP["SPY"].dropna()
    except Exception as e:
        print("no broad prices yet:", e)
    # S&P 500
    P, M, sym = load_sp500()
    P = P.loc["2017-06-01":]; M = M.loc[P.index]
    # one column per FINRA symbol: on each date, take the label that is trading
    P.columns = [sym[c] for c in P.columns]; M.columns = P.columns
    P = P.T.groupby(level=0).first().T; M = M.T.groupby(level=0).max().T
    r, s, B, bench = run("sp500", P, M & P.notna(), si, spy.reindex(P.index).ffill() if spy is not None else None)
    rows += r; s.to_csv(f"{out}/si_sp500_series.csv")
    if spy is not None:
        BP = BP.loc["2017-06-01":]; BV = BV.loc[BP.index]
        dv = (BP * BV).rolling(20).mean()
        U = (BP >= 5) & (dv >= 2e6)
        U = U.drop(columns=[c for c in ["SPY", "RSP", "IWM", "IWC", "QQQ"] if c in U.columns])
        U = dv >= 2e6
        U = U.drop(columns=[c for c in ["SPY", "RSP", "IWM", "IWC", "QQQ"] if c in U.columns])
        r, s, B, bench = run("broad", BP[U.columns], U, si, spy.reindex(BP.index).ffill(), dv, (BP * BV).rolling(120, min_periods=60).mean())
        rows += r; s.to_csv(f"{out}/si_broad_series.csv")
    df = pd.DataFrame(rows)
    df.to_csv(f"{out}/si_tests.csv", index=False)
    print(df.drop(columns=["p"]).to_string())
    return df


if __name__ == "__main__":
    main(*sys.argv[1:])

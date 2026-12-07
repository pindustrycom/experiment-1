"""Short volume (FINRA Reg SHO), fails-to-deliver (SEC) and borrow fee (IBKR via iBorrowDesk) tests.

All three are turned into a daily panel "what was known at the close of day d", then traded on a weekly
(Friday close to Friday close) or half-monthly schedule, equal weight, with the same costs as si_study.py.

  shvol   short volume ratio = off-exchange short volume / volume, 5-day sum, known after the close (FINRA posts ~6pm)
  ftd     fails-to-deliver / 20-day volume, known 15 trading days after the half-month ends (SEC posting lag)
  fee     IBKR borrow fee (%/yr), daily snapshot, known the same day
"""
import glob, os, re, sys
import numpy as np, pandas as pd
from common import COST, ls, DATA, bdays_after, book, hold_returns, load_broad, load_si, load_sp500, summarize

BIG = ["SPY", "RSP", "IWM", "IWC", "QQQ"]


def weekly_dates(idx, start):
    s = pd.Series(idx, index=idx)
    s = s[s >= start]
    return pd.DatetimeIndex(s.groupby([s.index.isocalendar().year, s.index.isocalendar().week]).max().sort_values().values)


def universes():
    out = {}
    P, M, sym = load_sp500()
    P = P.loc["2009-01-01":]; M = M.loc[P.index]
    P.columns = [sym[c] for c in P.columns]; M.columns = P.columns
    P = P.T.groupby(level=0).first().T; M = M.T.groupby(level=0).max().T
    raw = pd.read_parquet(f"{DATA}/prices.parquet", columns=["date", "ticker", "volume"])
    raw = raw[raw.date >= "2009-01-01"]

    raw["ticker"] = raw.ticker.str.replace(r"-\d{6}$", "", regex=True).str.replace("-", "", regex=False)
    V = raw.groupby(["date", "ticker"]).volume.sum().unstack().reindex(index=P.index, columns=P.columns)
    spy = None
    try:
        BP, BV = load_broad()
        spy = BP["SPY"].dropna()
        dv = (BP * BV).rolling(20).mean()
        # split-safe raw price: $ volume / FINRA's unadjusted average daily volume (known 8 trading days after settlement);
        # this also limits the universe to the non-fund names kept by load_si
        adv = load_si()["adv"]
        adv.index = bdays_after(adv.index, BP.index, 8)
        adv = adv[~adv.index.duplicated(keep="last")].reindex(BP.index).ffill(limit=20).reindex(columns=BP.columns)
        U = (dv >= 2e6) & ((dv / adv) >= 5)
        U = U.drop(columns=[c for c in BIG if c in U.columns])
        out["broad"] = (BP[U.columns], BV[U.columns], U)
    except Exception as e:
        print("no broad prices:", e)
    out["sp500"] = (P, V, M & P.notna())
    return out, spy


def shvol_panel(cols, idx):
    fs = sorted(glob.glob(f"{DATA}/shvol_*.parquet"))
    if not fs:
        return None
    d = pd.concat([pd.read_parquet(f) for f in fs])
    d = d[d.Symbol.isin(cols)]
    sv = d.pivot_table(index="Date", columns="Symbol", values="ShortVolume", aggfunc="sum")
    tv = d.pivot_table(index="Date", columns="Symbol", values="TotalVolume", aggfunc="sum")
    sv = sv.reindex(idx); tv = tv.reindex(idx)
    return (sv.rolling(5, min_periods=4).sum() / tv.rolling(5, min_periods=4).sum()).where(tv.rolling(5).sum() > 0)


def ftd_panel(cols, idx, V):
    f = f"{DATA}/sec_ftd.parquet"
    if not os.path.exists(f):
        return None
    d = pd.read_parquet(f)
    sc = [c for c in d.columns if c.startswith("SETTLEMENT")][0]
    qc = [c for c in d.columns if c.startswith("QUANTITY")][0]
    d["date"] = pd.to_datetime(d[sc], format="%Y%m%d", errors="coerce")
    d["q"] = pd.to_numeric(d[qc], errors="coerce")
    d = d.dropna(subset=["date", "q"])
    d = d[d.SYMBOL.isin(cols)]
    # half-month buckets: 1-15 and 16-end; known 15 trading days after the bucket ends
    d["half_end"] = np.where(d.date.dt.day <= 15, d.date.dt.to_period("M").dt.start_time + pd.Timedelta(days=14),
                             d.date.dt.to_period("M").dt.end_time.dt.normalize())
    agg = d.groupby(["half_end", "SYMBOL"]).q.max().unstack()
    vol20 = V.rolling(20, min_periods=10).mean()
    pos = idx.searchsorted(agg.index, side="right") + 14
    keep = pos < len(idx)
    known = pd.DataFrame(agg.values[keep], index=idx[pos[keep]], columns=agg.columns)
    v_at = vol20.reindex(columns=known.columns).reindex(pd.DatetimeIndex(agg.index[keep]), method="ffill")
    known = pd.DataFrame(known.values / v_at.values, index=known.index, columns=known.columns)
    known = known[~known.index.duplicated(keep="last")]
    return known.reindex(idx).ffill(limit=25).reindex(columns=cols)


def fee_panel(cols, idx):
    f = f"{DATA}/iborrowdesk.parquet"
    if not os.path.exists(f):
        return None, None
    d = pd.read_parquet(f)
    d = d[d.kind == "daily"].copy()
    d["date"] = pd.to_datetime(d["date"]).dt.normalize()
    fee = d.pivot_table(index="date", columns="ticker", values="fee", aggfunc="last").reindex(idx).ffill(limit=5)
    av = d.pivot_table(index="date", columns="ticker", values="available", aggfunc="last").reindex(idx).ffill(limit=5)
    return fee.reindex(columns=cols), av.reindex(columns=cols)


def tests_for(name, uni, P, U, X, spy, dates, per_year, hi_rule):
    """X: feature panel aligned to P. hi_rule(xrow) -> boolean Series of 'high' names among the universe."""
    X = X.reindex(index=P.index, columns=P.columns)
    U = U.reindex(index=P.index, columns=P.columns).fillna(False).astype(bool)
    R = hold_returns(P, dates)
    r20 = P.ffill() / P.ffill().shift(20) - 1
    spy_r = (spy.reindex(P.index).ffill().loc[dates].shift(-1) / spy.reindex(P.index).ffill().loc[dates] - 1).reindex(R.index)
    sel = {k: {} for k in ["low", "high", "all", "sq"]}
    for f in R.index:
        u = U.loc[f]; x = X.loc[f].reindex(u[u].index).dropna()
        if len(x) < 30:
            continue
        hi = hi_rule(x)
        lo = x.rank(pct=True) <= 0.1
        m = r20.loc[f].reindex(x.index).rank(pct=True)
        sel["high"][f] = list(x[hi].index); sel["low"][f] = list(x[lo].index); sel["all"][f] = list(x.index)
        sel["sq"][f] = list(x[hi & (m > 2 / 3)].index)
    c = COST[uni]
    B = {k: book(R, v, c) for k, v in sel.items()}
    ok = B["all"].n > 0
    rows = []
    rows.append(summarize(f"{name}_low_minus_high", uni, ls(B["low"], B["high"])[ok], per_year,
                          {"avg_names": round(B["high"].n[ok].mean(), 1), "avg_universe": int(B["all"].n[ok].mean()),
                           "ann_gross_excess_%": round(100 * (B["low"].gross - B["high"].gross)[ok].mean() * per_year, 2)}))
    for k, nm in [("high", "high_long"), ("sq", "squeeze_long")]:
        okk = B[k].n > 0
        rows.append(summarize(f"{name}_{nm}_vs_SPY", uni, (B[k].ret - spy_r)[okk], per_year,
                              {"avg_names": round(B[k].n[okk].mean(), 1), "periods_invested_%": round(100 * okk[ok].mean(), 1),
                               "ann_return_%": round(100 * B[k].ret[okk].mean() * per_year, 2),
                               "ann_gross_excess_%": round(100 * (B[k].gross - spy_r)[okk].mean() * per_year, 2),
                               "ann_cost_%": round(100 * B[k].cost[okk].mean() * per_year, 2)}))
        rows.append(summarize(f"{name}_{nm}_vs_universe", uni, (B[k].ret - B["all"].ret)[okk], per_year))
    return rows


def main(out="results"):
    os.makedirs(out, exist_ok=True)
    unis, spy = universes()
    if spy is None:
        print("need SPY (broad prices) first"); return
    rows = []
    for uni, (P, V, U) in unis.items():
        idx = P.index
        sv = shvol_panel(P.columns, idx)
        if sv is not None:
            d = weekly_dates(idx, sv.dropna(how="all").index.min() + pd.Timedelta(days=30))
            rows += tests_for("shortvol_ratio", uni, P, U & sv.notna(), sv, spy, d, 52, lambda x: x.rank(pct=True) > 0.9)
        ft = ftd_panel(P.columns, idx, V)
        if ft is not None:
            d = weekly_dates(idx, max(idx[0] + pd.Timedelta(days=60), ft.dropna(how="all").index.min()))
            # 'high' = fails above 1% of 20-day volume and in the top decile
            rows += tests_for("ftd", uni, P, U, ft.fillna(0), spy, d, 52,
                              lambda x: (x.rank(pct=True) > 0.9) & (x > 0.01))
        fee, av = fee_panel(P.columns, idx)
        if fee is not None and fee.notna().any().sum() >= 200:   # iBorrowDesk gave 18 tickers x 1 year: too thin, skipped
            d = weekly_dates(idx, fee.dropna(how="all").index.min() + pd.Timedelta(days=30))
            rows += tests_for("borrow_fee", uni, P, U & fee.notna(), fee, spy, d, 52, lambda x: x >= 10)
            fee.stack().describe(percentiles=[.5, .75, .9, .95, .99]).to_csv(f"{out}/fee_distribution_{uni}.csv")
    df = pd.DataFrame(rows)
    df.to_csv(f"{out}/daily_tests.csv", index=False)
    print(df.drop(columns=["p"]).to_string())


if __name__ == "__main__":
    main(*sys.argv[1:])

"""Lazy prices backtest on the point-in-time S&P 500.

  python backtest.py <sp500-data dir with prices.parquet and membership_intervals.parquet> <out dir>

Inputs from data/: similarity.csv.gz (collect/, one row per filing), ciks.csv (label -> CIK), spy.csv.

Method (the paper's, kept simple, Sharma's conventions where they apply):
- A filing's score becomes usable two trading days after its EDGAR filing date (late filings are dated the next day).
- Each score is turned into a percentile among filings of the same form filed in the 365 days before it, so 10-Ks and
  10-Qs are comparable and nothing from the future is used.
- At every month end, every company that is in the index that day and filed in the last 95 days is ranked on its latest
  score. Quintile 1 = "changers" (least similar to last year), quintile 5 = "non-changers". Equal weight, held one month.
- Costs: 5 bp per side on the traded weight (S&P 500 large caps, Sharma ch. 4), charged on every leg.
- Tests: the long-short (Q5 - Q1) monthly return, Newey-West t (3 lags), alpha vs SPY, and a Fama-MacBeth slope with
  momentum, 1-month reversal, volatility, beta and size (dollar volume) as controls. Holm correction across the
  similarity measures. Pre-publication (2005-2015) and post-publication (2016-2026) halves.
- Event study: returns over days +2..+63 and +2..+126 after the filing, minus the equal-weight index, by decile.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

HERE = Path(__file__).parent
DATA = HERE / "data"
COST = 0.0005
MEASURES = {"cos": 1, "jac": 1, "sent_jac": 1, "new_frac": -1, "rf_cos": 1, "rf_sent_jac": 1}   # +1: higher = more similar
SPLIT = "2016-01-01"


def nw_t(x: pd.Series, lags: int = 3) -> tuple[float, float]:
    x = x.dropna()
    if len(x) < 12:
        return np.nan, np.nan
    m = sm.OLS(x.values, np.ones(len(x))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return float(m.params[0]), float(m.tvalues[0])


def alpha(y: pd.Series, x: pd.Series, lags: int = 3) -> tuple[float, float, float]:
    d = pd.concat([y, x], axis=1).dropna()
    m = sm.OLS(d.iloc[:, 0].values, sm.add_constant(d.iloc[:, 1].values)).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return float(m.params[0]), float(m.tvalues[0]), float(m.params[1])


def holm(p: dict[str, float]) -> dict[str, float]:
    keys = sorted(p, key=lambda k: p[k])
    out, run = {}, 0.0
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (len(keys) - i) * p[k]))
        out[k] = run
    return out


def p_two(t: float) -> float:
    from scipy.stats import norm
    return float(2 * norm.sf(abs(t))) if np.isfinite(t) else np.nan


def load(src: Path):
    sim = pd.read_csv(DATA / "similarity.csv.gz", parse_dates=["filed", "report"])
    cm = pd.read_csv(DATA / "ciks.csv")
    iv = pd.read_parquet(src / "membership_intervals.parquet")
    iv["start"], iv["end"] = pd.to_datetime(iv["start"]), pd.to_datetime(iv["end"])
    labels = sorted(set(cm["label"]))
    px = pd.read_parquet(src / "prices.parquet", columns=["date", "ticker", "adj_close", "close", "volume"],
                         filters=[("ticker", "in", labels), ("date", ">=", pd.Timestamp("2003-06-01"))])
    close = px.pivot_table(index="date", columns="ticker", values="adj_close").sort_index()
    dvol = (px["close"] * px["volume"]).groupby([px["date"], px["ticker"]]).sum().unstack()
    spy = pd.read_csv(DATA / "spy.csv", parse_dates=["date"]).set_index("date")["adj_close"]
    return sim, cm, iv, close, dvol, spy


def member_mask(iv: pd.DataFrame, dates: pd.DatetimeIndex, cols) -> pd.DataFrame:
    m = pd.DataFrame(False, index=dates, columns=cols)
    for r in iv[iv["ticker"].isin(cols)].itertuples():
        e = r.end if pd.notna(r.end) else dates[-1] + pd.Timedelta(days=1)
        m.loc[(dates >= r.start) & (dates < e), r.ticker] = True
    return m


def percentiles(sim: pd.DataFrame) -> pd.DataFrame:
    """Each filing's score as a percentile among same-form filings of the previous 365 days (point in time)."""
    sim = sim.sort_values("filed").reset_index(drop=True)
    for k, sign in MEASURES.items():
        out = np.full(len(sim), np.nan)
        for form, g in sim.groupby("form"):
            v, d = (sign * g[k]).values, g["filed"].values
            for j, i in enumerate(g.index):
                if not np.isfinite(v[j]):
                    continue
                lo = np.searchsorted(d, d[j] - np.timedelta64(365, "D"))
                w = v[lo: j + 1]
                w = w[np.isfinite(w)]
                if len(w) >= 50:
                    out[i] = (w < v[j]).mean() + 0.5 * (w == v[j]).mean()
        sim[f"p_{k}"] = out
    return sim


def panel(sim, cm, iv, close, dvol):
    """Month-end panel: label, latest percentiles, next-month return and controls."""
    days = close.index
    me = pd.Series(days, index=days).groupby(days.to_period("M")).last()
    me = me[(me >= "2005-01-01")]
    mem = member_mask(iv, pd.DatetimeIndex(me.values), close.columns)
    ret_m = close.reindex(me.values).pct_change(fill_method=None).shift(-1)       # next month's return
    # a company that stops trading mid-month earns its return to its last price
    last = close.ffill(limit=25).reindex(me.values)
    ret_m = ret_m.fillna(last.pct_change(fill_method=None).shift(-1))
    daily = close.pct_change(fill_method=None)
    mom = close.reindex(me.values).shift(1) / close.reindex(me.values).shift(12) - 1
    rev = close.reindex(me.values).pct_change(fill_method=None)
    vol = daily.rolling(63, min_periods=40).std().reindex(me.values)
    mkt = daily.mean(axis=1)
    beta = (daily.rolling(252, min_periods=150).cov(mkt).div(mkt.rolling(252, min_periods=150).var(), axis=0)).reindex(me.values)
    dv = dvol.rolling(63, min_periods=40).mean().reindex(me.values)
    size = np.log(dv.where(dv > 0))

    # usable date: two trading days after the filing date
    pos = np.searchsorted(days.values, sim["filed"].values)
    sim = sim.assign(usable=days[np.minimum(pos + 2, len(days) - 1)])
    lab = cm.groupby("cik")["label"].apply(list).to_dict()
    pcols = [f"p_{k}" for k in MEASURES]
    rows = []
    for d in me.values:
        live = sim[(sim["usable"] <= d) & (sim["usable"] > d - np.timedelta64(95, "D"))]
        live = live.sort_values("usable").drop_duplicates("cik", keep="last")
        members = mem.loc[d]
        for r in live.itertuples():
            ls = [x for x in lab.get(r.cik, []) if x in members.index and members[x]]
            if not ls:
                continue
            t = min(ls)
            rows.append({"date": d, "ticker": t, "cik": r.cik, "form": r.form, "filed": r.filed,
                         **{c: getattr(r, c) for c in pcols}})
    p = pd.DataFrame(rows)
    for name, f in {"ret": ret_m, "mom": mom, "rev": rev, "vol": vol, "beta": beta, "size": size}.items():
        s = f.stack()
        s.index.names = ["date", "ticker"]
        p = p.merge(s.rename(name).reset_index(), on=["date", "ticker"], how="left")
    # the equal-weight index of all members (not only those with a recent filing): the benchmark the books trade against
    ew = ret_m.where(mem).mean(axis=1)
    return p, ew


def books(p: pd.DataFrame, key: str, q: int = 5) -> pd.DataFrame:
    """Monthly gross and net returns of the quintile books and the long-short."""
    out = {}
    prev_w: dict[str, pd.Series] = {}
    for d, g in p.dropna(subset=[key, "ret"]).groupby("date"):
        if len(g) < 50:
            continue
        b = np.minimum((g[key] * q).astype(int), q - 1) + 1
        row = {}
        for k in (1, q):
            sel = g[b == k]
            w = pd.Series(1 / len(sel), index=sel["ticker"].values)
            turn = (w.sub(prev_w.get(k, pd.Series(dtype=float)), fill_value=0)).abs().sum()
            prev_w[k] = w * (1 + sel["ret"].values) / (1 + sel["ret"].mean())
            row[f"q{k}"] = sel["ret"].mean()
            row[f"q{k}_cost"] = COST * turn
            row[f"n{k}"] = len(sel)
        row["all"] = g["ret"].mean()
        out[d] = row
    df = pd.DataFrame(out).T
    df["ls"] = df[f"q{q}"] - df["q1"]
    df["ls_net"] = df["ls"] - df[f"q{q}_cost"] - df["q1_cost"]
    df[f"q{q}_net"] = df[f"q{q}"] - df[f"q{q}_cost"]
    df["avoid_net"] = df["all"] + 0.25 * (df["all"] - df["q1"]) - 0.25 * df["q1_cost"]   # equal weight without the changers
    return df


def fama_macbeth(p: pd.DataFrame, key: str) -> tuple[float, float]:
    coefs = []
    for _, g in p.dropna(subset=[key, "ret", "mom", "rev", "vol", "beta", "size"]).groupby("date"):
        if len(g) < 50:
            continue
        X = g[[key, "mom", "rev", "vol", "beta", "size"]].copy()
        X = (X.rank(pct=True) - 0.5)
        y = g["ret"] - g["ret"].mean()
        coefs.append(np.linalg.lstsq(sm.add_constant(X.values), y.values, rcond=None)[0][1])
    return nw_t(pd.Series(coefs))


def event_study(sim: pd.DataFrame, close: pd.DataFrame, cm: pd.DataFrame, key: str = "p_cos") -> pd.DataFrame:
    """Return after each filing minus the equal-weight average of all stocks, by score decile."""
    lr = np.log(close).diff()
    ew = lr.mean(axis=1)
    ab = lr.sub(ew, axis=0).fillna(0).cumsum()
    days = close.index
    lab = cm.drop_duplicates("cik").set_index("cik")["label"]
    rows = []
    for r in sim.dropna(subset=[key]).itertuples():
        t = lab.get(r.cik)
        if t not in ab.columns:
            continue
        i = np.searchsorted(days.values, np.datetime64(r.filed))
        if i + 126 >= len(days):
            continue
        a = ab[t].values
        rows.append({"dec": min(int(getattr(r, key) * 10), 9) + 1, "car63": a[i + 63] - a[i + 1], "car126": a[i + 126] - a[i + 1],
                     "pre": a[i] - a[max(i - 63, 0)], "year": r.filed.year})
    e = pd.DataFrame(rows)
    return e


def main() -> None:
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    sim, cm, iv, close, dvol, spy = load(src)
    sim = percentiles(sim)
    p, _ew = panel(sim, cm, iv, close, dvol)
    me = p["date"].drop_duplicates().sort_values()
    spy_m = spy.reindex(close.index).ffill().reindex(me.values).pct_change().shift(-1)
    res, pvals = {}, {}
    monthly = {}
    for k in MEASURES:
        key = f"p_{k}"
        b = books(p, key)
        b = b.iloc[:-1] if b.index[-1] == me.iloc[-1] else b
        monthly[k] = b
        r = {"months": len(b), "n_per_quintile": float(b["n1"].mean())}
        for half, sl in {"all": slice(None), "2005-2015": slice(None, "2015-12-31"), "2016-2026": slice(SPLIT, None)}.items():
            bb = b.loc[sl]
            s = spy_m.reindex(bb.index)
            m, t = nw_t(bb["ls_net"])
            a, at, beta = alpha(bb["ls_net"], s)
            fm, fmt = fama_macbeth(p[p["date"].isin(bb.index)], key)
            r[half] = {"ls_gross_pm": nw_t(bb["ls"])[0], "ls_net_pm": m, "ls_net_t": t, "alpha_spy_pm": a, "alpha_spy_t": at, "beta": beta,
                       "fm_slope": fm, "fm_t": fmt,
                       "q5_net_ann": float((1 + bb["q5_net"]).prod() ** (12 / len(bb)) - 1),
                       "q1_ann": float((1 + bb["q1"]).prod() ** (12 / len(bb)) - 1),
                       "all_ann": float((1 + bb["all"]).prod() ** (12 / len(bb)) - 1),
                       "avoid_net_ann": float((1 + bb["avoid_net"]).prod() ** (12 / len(bb)) - 1),
                       "spy_ann": float((1 + s.fillna(0)).prod() ** (12 / len(bb)) - 1),
                       "q5_vs_spy_alpha_t": alpha(bb["q5_net"], s)[1]}
        pvals[k] = p_two(r["all"]["fm_t"])
        pvals[k + "_ls"] = p_two(r["all"]["ls_net_t"])
        res[k] = r
    hp = holm(pvals)
    for k in MEASURES:
        res[k]["holm_p_fm"] = hp[k]
        res[k]["holm_p_ls"] = hp[k + "_ls"]
    ev = event_study(sim, close, cm)
    evs = ev.groupby("dec")[["car63", "car126", "pre"]].agg(["mean", "count"])
    d10_1 = {h: nw_t(ev[ev["dec"] == 10].groupby("year")[h].mean() - ev[ev["dec"] == 1].groupby("year")[h].mean(), 0) for h in ("car63", "car126")}
    res["event_study"] = {"by_decile": {f"{a}_{b}": {int(k): float(v) for k, v in evs[(a, b)].items()} for a, b in evs.columns},
                          "d10_minus_d1_yearly_mean_t": d10_1}
    res["coverage"] = {"filings": len(sim), "with_score": int(sim["cos"].notna().sum()), "companies": int(sim["cik"].nunique()),
                       "panel_rows": len(p), "months": int(p["date"].nunique()),
                       "share_of_members_scored": float(p.groupby("date").size().mean() / 500)}
    (out / "results.json").write_text(json.dumps(res, indent=1, default=float))
    pd.concat({k: v for k, v in monthly.items()}, names=["measure", "date"]).to_csv(out / "monthly_books.csv", float_format="%.6f")
    ev.to_csv(out / "event_study.csv.gz", index=False, float_format="%.5f")
    print(json.dumps(res, indent=1, default=float)[:20000])


if __name__ == "__main__":
    main()

"""Analyst revision momentum on the point-in-time S&P 500, monthly, with costs, vs SPY.

Sharma (The Quantamental Revolution, ch.3, Table 3.1/3.2) lists two analyst factors among his 18 ESBs:
  ARS  "Analyst Revisions"            earnings momentum from revisions / consensus change, measured by the FY0 SUE score
  ART  "Analyst Ratings and Targets"  revisions in recommendations and target prices, distance to target price
True EPS-estimate revision history (I/B/E/S, Zacks, FactSet) is not available for free, so this tests what is:
  ART from Yahoo's broker action history (every upgrade/downgrade/initiation/reiteration with date, firm and, since about
  2019 for most names, prior and new price target), and ARS from Yahoo earnings dates (consensus EPS just before each
  report vs reported EPS -> standardized surprise).

Signals, formed at each month-end close from events dated strictly before that day:
  netrev   (upgrades - downgrades) / (actions + 1) over the last 3 months
  ptrev    mean log(new target / prior target) over broker target changes in the last 3 months
  tgtdist  median of each broker's latest target in the last 3 months / close - 1 (skips names that split in the window)
  sue      latest surprise (reported - estimate) / std of the last 8 surprises, report in the last 95 days
  art      average rank of netrev, ptrev, tgtdist (Sharma: combine ranks, not portfolios)
  all      average rank of art and sue
Missing ranks -> 0.5 then re-rank (Sharma ch.3) inside the composites; single-signal books rank covered names only. Books: long the top 10% equal weight; long-short top 10% minus bottom
10%. Costs 5 bp per side of turnover (Sharma: S&P 500 ~5 bp). Benchmarks: SPY and the equal-weight members.
Stats: monthly alpha vs SPY with Newey-West t (3 lags), long-short mean t, rank IC; Holm across the 12 primary tests.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
warnings.filterwarnings("ignore")
import pandas as pd

HERE = Path(__file__).parent
import os
DATA = Path(os.environ.get("AR_DATA", HERE / "data"))
OUT = Path(os.environ.get("AR_OUT", HERE / "results"))
SP = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/sp")
START = "2012-01-01"
COST = 0.0005
TAIL = 0.10


def nw_t(y: np.ndarray, x: np.ndarray | None = None, lags: int = 3) -> tuple[float, float, float]:
    """OLS of y on [1, x]; returns (intercept, NW t of intercept, slope)."""
    y = np.asarray(y, float)
    X = np.ones((len(y), 1)) if x is None else np.column_stack([np.ones(len(y)), x])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    XtXi = np.linalg.inv(X.T @ X)
    S = (X * e[:, None]).T @ (X * e[:, None])
    for L in range(1, lags + 1):
        w = 1 - L / (lags + 1)
        G = (X[L:] * e[L:, None]).T @ (X[:-L] * e[:-L, None])
        S += w * (G + G.T)
    V = XtXi @ S @ XtXi
    return float(b[0]), float(b[0] / np.sqrt(V[0, 0])), float(b[1]) if len(b) > 1 else 0.0


def holm(p: dict) -> dict:
    items = sorted(p.items(), key=lambda kv: kv[1])
    m, out, run = len(items), {}, 0.0
    for i, (k, v) in enumerate(items):
        run = max(run, min(1.0, (m - i) * v))
        out[k] = run
    return out


def load_prices():
    iv = pd.read_parquet(SP / "membership_intervals.parquet")
    iv["start"], iv["end"] = pd.to_datetime(iv["start"]), pd.to_datetime(iv["end"])
    iv = iv[iv["end"].isna() | (iv["end"] > "2011-01-01")]
    labs = sorted(set(iv["ticker"]) | {"SPY"})
    p = pd.read_parquet(SP / "prices.parquet", columns=["date", "ticker", "close", "adj_close"],
                        filters=[("ticker", "in", labs), ("date", ">=", pd.Timestamp("2011-01-01"))])
    p = p.drop_duplicates(["date", "ticker"], keep="last")
    adj = p.pivot(index="date", columns="ticker", values="adj_close").sort_index()
    raw = p.pivot(index="date", columns="ticker", values="close").reindex(adj.index)
    return iv, adj, raw


def members(iv: pd.DataFrame, d: pd.Timestamp) -> list[str]:
    on = (iv["start"] <= d) & (iv["end"].isna() | (iv["end"] > d))
    return sorted(iv.loc[on, "ticker"])


def load_events() -> pd.DataFrame:
    ev = pd.read_csv(DATA / "events.csv.gz")
    dcol = [c for c in ev.columns if "Date" in c][0]
    ev["date"] = pd.to_datetime(ev[dcol], utc=True).dt.tz_localize(None).dt.normalize()
    ev["Action"] = ev["Action"].astype(str).str.lower()
    for c in ("currentPriceTarget", "priorPriceTarget"):
        ev[c] = pd.to_numeric(ev.get(c), errors="coerce")
    return ev.sort_values("date")


def load_earnings() -> pd.DataFrame:
    f = DATA / "earnings.csv.gz"
    if not f.exists():
        return pd.DataFrame()
    er = pd.read_csv(f)
    dcol = [c for c in er.columns if "Date" in c][0]
    er["date"] = pd.to_datetime(er[dcol], utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None)
    # a report after 4pm is tradable the next day: shift its date by one so "dated before month-end" stays honest
    er["date"] = (er["date"] + pd.to_timedelta((er["date"].dt.hour >= 16).astype(int), unit="D")).dt.normalize()
    est = [c for c in er.columns if "Estimate" in c][0]
    rep = [c for c in er.columns if "Reported" in c][0]
    er = er.rename(columns={est: "est", rep: "rep"}).dropna(subset=["est", "rep"]).sort_values("date")
    er["surp"] = er["rep"] - er["est"]
    er["sue"] = er.groupby("label")["surp"].transform(lambda s: s / s.rolling(8, min_periods=4).std().shift(1))
    return er.replace([np.inf, -np.inf], np.nan).dropna(subset=["sue"])


def signals(d: pd.Timestamp, names: list[str], ev: pd.DataFrame, er: pd.DataFrame, raw: pd.DataFrame,
            adj: pd.DataFrame) -> pd.DataFrame:
    w = ev[(ev["date"] < d) & (ev["date"] >= d - pd.Timedelta(days=91)) & ev["label"].isin(names)]
    g = w.groupby("label")
    n = g.size()
    up = w[w["Action"] == "up"].groupby("label").size().reindex(n.index, fill_value=0)
    dn = w[w["Action"] == "down"].groupby("label").size().reindex(n.index, fill_value=0)
    s = pd.DataFrame(index=names)
    s["netrev"] = ((up - dn) / (n + 1)).reindex(names)
    pt = w[(w["priorPriceTarget"] > 0) & (w["currentPriceTarget"] > 0)]
    s["ptrev"] = np.log(pt["currentPriceTarget"] / pt["priorPriceTarget"]).groupby(pt["label"]).mean().reindex(names)
    tg = w[w["currentPriceTarget"] > 0].sort_values("date").groupby(["label", "Firm"]).tail(1)
    med = tg.groupby("label")["currentPriceTarget"].median()
    i0 = raw.index.searchsorted(d - pd.Timedelta(days=91))
    i1 = raw.index.searchsorted(d, side="right") - 1
    if len(med):
        cols = [c for c in med.index if c in raw.columns]
        r = (raw[cols] / adj[cols]).iloc[i0:i1 + 1]
        split = (r / r.shift(1)).iloc[1:].sub(1).abs().max() > 0.2
        cl = raw[cols].iloc[i1]
        dist = med[cols] / cl - 1
        dist[split.reindex(cols).fillna(False).to_numpy()] = np.nan
        s["tgtdist"] = dist.clip(-0.9, 3).reindex(names)
    else:
        s["tgtdist"] = np.nan
    if len(er):
        e = er[(er["date"] < d) & (er["date"] >= d - pd.Timedelta(days=95)) & er["label"].isin(names)]
        s["sue"] = e.groupby("label")["sue"].last().reindex(names)
    else:
        s["sue"] = np.nan

    def rk(x: pd.Series) -> pd.Series:  # Sharma: missing -> 0.5, then re-rank
        return x.rank(pct=True).fillna(0.5).rank(pct=True)
    R = s.apply(rk)
    s["art"] = R[["netrev", "ptrev", "tgtdist"]].mean(axis=1)
    s["all"] = (rk(s["art"]) + R["sue"]) / 2
    s.attrs["coverage"] = {k: float(s[k].notna().mean()) for k in ("netrev", "ptrev", "tgtdist", "sue")}
    return s


def main() -> None:
    OUT.mkdir(exist_ok=True)
    iv, adj, raw = load_prices()
    ev, er = load_events(), load_earnings()
    ret = adj.pct_change(fill_method=None)
    days = adj.index[adj.index >= START]
    ends = pd.Series(days, index=days).groupby(days.to_period("M")).last().to_list()
    sigs = ["netrev", "ptrev", "tgtdist", "sue", "art", "all"]
    rows, cov, ic = [], [], {k: [] for k in sigs}
    prev = {k: {"L": pd.Series(dtype=float), "S": pd.Series(dtype=float)} for k in sigs}
    prev_ew = pd.Series(dtype=float)
    for a, b in zip(ends[:-1], ends[1:]):
        names = [t for t in members(iv, a) if t in adj.columns and pd.notna(adj.at[a, t])]
        S = signals(a, names, ev, er, raw, adj)
        cov.append({"date": a, **S.attrs["coverage"]})
        win = ret.loc[(ret.index > a) & (ret.index <= b), names].fillna(0.0)  # delisted -> cash
        stock_m = (1 + win).prod() - 1
        spy_m = float((1 + ret.loc[(ret.index > a) & (ret.index <= b), "SPY"]).prod() - 1)
        ew = pd.Series(1 / len(names), index=names)
        row = {"date": b, "spy": spy_m, "ew": float(stock_m.mean()) - COST * float(ew.sub(prev_ew, fill_value=0).abs().sum())}
        prev_ew = ew * (1 + stock_m) / (1 + stock_m).mean() if len(names) else ew
        for k in sigs:
            x = S[k].dropna()
            if len(x) < 50:  # too few covered names this month: hold the equal-weight members instead
                x = pd.Series(0.5, index=names)
                row[f"{k}_n"] = 0
            else:
                row[f"{k}_n"] = len(x)
            q = x.rank(pct=True, method="first")
            L, Sh = q[q > 1 - TAIL].index, q[q <= TAIL].index
            wl, ws = pd.Series(1 / len(L), index=L), pd.Series(1 / len(Sh), index=Sh)
            tl = float(wl.sub(prev[k]["L"], fill_value=0).abs().sum())
            ts = float(ws.sub(prev[k]["S"], fill_value=0).abs().sum())
            rl, rs = float(stock_m[L].mean()), float(stock_m[Sh].mean())
            row[f"{k}_long"] = rl - COST * tl
            row[f"{k}_ls"] = rl - rs - COST * (tl + ts)
            row[f"{k}_turn"] = tl
            prev[k]["L"] = wl * (1 + stock_m[L]) / (1 + rl)
            prev[k]["S"] = ws * (1 + stock_m[Sh]) / (1 + rs)
            xs = S[k].dropna()
            ic[k].append(xs.rank().corr(stock_m[xs.index].rank()) if len(xs) > 30 else np.nan)
        rows.append(row)
    m = pd.DataFrame(rows).set_index("date")
    m.to_csv(OUT / "monthly.csv")
    cv = pd.DataFrame(cov).set_index("date")
    cv.resample("YE").mean().round(3).to_csv(OUT / "coverage_by_year.csv")
    icd = pd.DataFrame(ic, index=m.index)

    def stats(mm: pd.DataFrame, icdf: pd.DataFrame) -> dict:
        out = {"months": len(mm), "spy_ann": float((1 + mm["spy"]).prod() ** (12 / len(mm)) - 1),
               "ew_ann": float((1 + mm["ew"]).prod() ** (12 / len(mm)) - 1)}
        for k in sigs:
            lo, ls = mm[f"{k}_long"].to_numpy(), mm[f"{k}_ls"].to_numpy()
            a, t, beta = nw_t(lo, mm["spy"].to_numpy())
            a2, t2, _ = nw_t(lo, mm["ew"].to_numpy())
            mu, tmu, _ = nw_t(ls)
            ii = icdf[k].dropna()
            out[k] = {"long_ann": float((1 + lo).prod() ** (12 / len(lo)) - 1), "alpha_spy_ann": a * 12, "alpha_spy_t": t,
                      "beta": beta, "alpha_ew_ann": a2 * 12, "alpha_ew_t": t2, "ls_ann": mu * 12, "ls_t": tmu,
                      "ls_sharpe": float(ls.mean() / ls.std() * np.sqrt(12)), "ic_mean": float(ii.mean()),
                      "ic_t": float(ii.mean() / ii.std() * np.sqrt(len(ii))) if len(ii) > 2 else float("nan"),
                      "turnover_m": float(mm[f"{k}_turn"].mean())}
        return out

    res = {"full": stats(m, icd)}
    for lab, lo, hi in (("2012-2018", "2012", "2018"), ("2019-2022", "2019", "2022"), ("2023-now", "2023", "2030")):
        res[lab] = stats(m.loc[lo:hi], icd.loc[lo:hi])
    from math import erfc
    norm_sf = lambda z: 0.5 * erfc(z / 2 ** 0.5)
    p = {}
    for k in sigs:
        p[f"{k}_alpha_spy"] = 2 * norm_sf(abs(res["full"][k]["alpha_spy_t"]))
        p[f"{k}_ls"] = 2 * norm_sf(abs(res["full"][k]["ls_t"]))
    res["holm"] = holm(p)
    res["coverage_by_year"] = cv.resample("YE").mean().round(3).set_index(cv.resample("YE").mean().index.year).to_dict("index")
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float))
    eq = (1 + m[["spy", "ew"] + [f"{k}_long" for k in sigs] + [f"{k}_ls" for k in sigs]]).cumprod()
    eq.to_csv(OUT / "equity.csv")
    tab = []
    for per in ("full", "2012-2018", "2019-2022", "2023-now"):
        r = res[per]
        for k in sigs:
            tab.append({"period": per, "signal": k, "top10%_ann": r[k]["long_ann"], "SPY_ann": r["spy_ann"], "EW_ann": r["ew_ann"],
                        "alpha_vs_SPY": r[k]["alpha_spy_ann"], "t": r[k]["alpha_spy_t"], "alpha_vs_EW": r[k]["alpha_ew_ann"],
                        "t_ew": r[k]["alpha_ew_t"], "LS_ann": r[k]["ls_ann"], "LS_t": r[k]["ls_t"], "IC": r[k]["ic_mean"],
                        "IC_t": r[k]["ic_t"], "holm_alpha": res["holm"][f"{k}_alpha_spy"] if per == "full" else np.nan,
                        "holm_ls": res["holm"][f"{k}_ls"] if per == "full" else np.nan})
    T = pd.DataFrame(tab)
    T.to_csv(OUT / "table.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 250)
    print(T.round(3).to_string(index=False))
    print(cv.resample("YE").mean().round(2))


if __name__ == "__main__":
    main()

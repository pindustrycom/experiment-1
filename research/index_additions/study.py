"""S&P 500 index addition / deletion trades (paper research only, nothing is traded).

Question (Joaquin, 2026-12-07): can we profit from stocks being added to or dropped from the S&P 500, trading between
the announcement and the effective date, or fading the move afterwards? Net of costs, vs SPY, recent years apart.

Data: events.csv (events.py: PIT effective dates + S&P DJI press-release announcement dates), split+dividend adjusted
daily open/close from github.com/Johnbrick123/sp500-data prices.parquet (includes prices before a stock joins and,
for discretionary deletions, after it leaves).

Timing (no look-ahead): S&P announces after the close (~5:15pm ET) on day A. The first trade is the OPEN of A+1.
Index funds trade at the CLOSE of E-1 (E = first day in/out of the index).

Trades, each with SPY over the same window subtracted (market-adjusted, beta 1):
  add_jump     close A -> open A+1          (not tradeable, shows the size of the effect)
  add_runup    long  open A+1 -> close E-1  (front-run the index funds' buying)
  add_fade5/20 short close E-1 -> close E+4 / E+19 (bet on the reversal after the funds are done)
  drop_rundown short open A+1 -> close E-1
  drop_bounce5/20 long close E-1 -> close E+4 / E+19 (only deletions that keep trading: moved to MidCap etc.)
Costs: 10 bp round trip (Sharma ch.4: ~5 bp a side for S&P 500 names); 30 bp stress shown too. Shorts pay no borrow
(large caps, general collateral): flatters the short legs slightly.
drop_rundown_kept: the same short on deletions that still trade a month later (moved to MidCap/SmallCap), leaving out
takeovers and failures (First Republic's -90% alone would add ~1.3 points to the all-deletions mean).
Inference: events sharing an effective date are averaged into one cluster first (they move together), then a t-test
across clusters (Wilcoxon signed-rank as a check on outliers); Holm across every trade x period. Portfolio: a pot that holds SPY and switches into the open event
trades (equal weight) whenever there are any, vs plain SPY.

    python study.py SP500_DIR EVENTS_CSV OUT_DIR
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

COST = 0.0010
STRESS = 0.0030
PERIODS = {"2000-09": ("2000", "2009"), "2010-21": ("2010", "2021"), "2022-26": ("2022", "2026"),
           "2024-26": ("2024", "2026"), "all": ("2000", "2026")}  # 2022+ = exact S&P announcement dates


def load(sp: Path, tickers: list[str]):
    px = pd.read_parquet(sp / "prices.parquet", columns=["date", "ticker", "open", "close", "adj_close"],
                         filters=[("ticker", "in", tickers + ["SPY"]), ("date", ">=", pd.Timestamp("1999-06-01"))])
    px = px.drop_duplicates(["date", "ticker"], keep="last")
    px["aopen"] = px["open"] * px["adj_close"] / px["close"]
    c = px.pivot(index="date", columns="ticker", values="adj_close").sort_index()
    o = px.pivot(index="date", columns="ticker", values="aopen").sort_index()
    return c, o


def at(idx: pd.DatetimeIndex, d: pd.Timestamp, k: int) -> int | None:
    """Position of the k-th trading day relative to d (k=0: first trading day on/after d)."""
    i = idx.searchsorted(d)
    j = i + k
    return j if 0 <= j < len(idx) else None


def trades(ev: pd.DataFrame, c: pd.DataFrame, o: pd.DataFrame) -> pd.DataFrame:
    idx, spy_c, spy_o = c.index, c["SPY"], o["SPY"]
    rows = []
    for e in ev.itertuples(index=False):
        t = e.ticker
        if t not in c.columns:
            continue
        eff = at(idx, e.effective, 0)
        if eff is None or eff < 1:
            continue
        has_a = pd.notna(e.announce)
        a = idx.searchsorted(e.announce, side="right") - 1 if has_a else -1  # last session on/before announcement
        a1 = a + 1
        if not has_a or a < 0 or a1 >= eff:
            a = a1 = -1
        ce, oe = c[t], o[t]
        j20 = eff + 19
        keeps = bool(j20 < len(idx) and np.isfinite(ce.iloc[j20]))  # still trades a month later (not taken over)

        def ret(series_in, i_in, i_out, s_in, ce=ce):
            p0, p1 = series_in.iloc[i_in], ce.iloc[i_out]
            q0, q1 = s_in.iloc[i_in], spy_c.iloc[i_out]
            if not (np.isfinite(p0) and np.isfinite(p1) and p0 > 0):
                return np.nan, np.nan
            return p1 / p0 - 1, q1 / q0 - 1

        legs = {}
        exact = e.date_source == "spdji" and a >= 0
        if exact and np.isfinite(ce.iloc[a]) and np.isfinite(oe.iloc[a1]):
            legs["jump"] = (oe.iloc[a1] / ce.iloc[a] - 1, spy_o.iloc[a1] / spy_c.iloc[a] - 1, +1, a, a1)
        if exact:  # announcement known after the close of a: enter at the next open
            r, m = ret(oe, a1, eff - 1, spy_o)
            legs["run"] = (r, m, +1 if e.kind == "add" else -1, a1, eff - 1)
        elif a >= 0 and a1 < eff - 1:  # date found from a1's volume: enter at a1's close
            r, m = ret(ce, a1, eff - 1, spy_c)
            legs["run"] = (r, m, +1 if e.kind == "add" else -1, a1, eff - 1)
        for h in (5, 20):
            j = eff - 1 + h
            if j < len(idx):
                r, m = ret(ce, eff - 1, j, spy_c)
                legs[f"post{h}"] = (r, m, -1 if e.kind == "add" else +1, eff - 1, j)
        names = {"add": {"jump": "add_jump", "run": "add_runup", "post5": "add_fade5", "post20": "add_fade20"},
                 "drop": {"jump": "drop_jump", "run": "drop_rundown", "post5": "drop_bounce5",
                          "post20": "drop_bounce20"}}[e.kind]
        if e.kind == "drop" and keeps and "run" in legs:
            legs["run_disc"] = legs["run"]
        names["run_disc"] = "drop_rundown_kept"
        for k, (r, m, sign, i0, i1) in legs.items():
            if not np.isfinite(r):
                continue
            if k == "jump" and e.kind == "drop":
                sign = -1
            rows.append({"ticker": t, "kind": e.kind, "trade": names[k], "dates": e.date_source
                         if k in ("jump", "run", "run_disc")
                         else "not needed", "announce": idx[a] if a >= 0 else pd.NaT, "effective": idx[eff],
                         "entry": idx[i0], "exit": idx[i1], "days": i1 - i0, "raw": r, "spy": m, "sign": sign,
                         "ar": sign * (r - m), "net": sign * r - (0 if k == "jump" else COST)})
    df = pd.DataFrame(rows)
    df["ar_net"] = df["ar"] - np.where(df["trade"].str.endswith("jump"), 0, COST)
    df["ar_stress"] = df["ar"] - np.where(df["trade"].str.endswith("jump"), 0, STRESS)
    return df


def tests(tr: pd.DataFrame) -> pd.DataFrame:
    out = []
    for name, g0 in tr.groupby("trade"):
        for p, (y0, y1) in PERIODS.items():
            g = g0[(g0["effective"] >= y0) & (g0["effective"] <= f"{y1}-12-31")]
            if len(g) < 5:
                continue
            cl = g.groupby("effective")["ar_net"].mean()
            t, pv = stats.ttest_1samp(cl, 0.0) if len(cl) > 2 else (np.nan, np.nan)
            wil = stats.wilcoxon(cl).pvalue if len(cl) > 5 else np.nan
            out.append({"trade": name, "period": p, "n": len(g), "clusters": len(cl),
                        "mean_ar_gross_%": 100 * g["ar"].mean(), "mean_ar_net_%": 100 * g["ar_net"].mean(),
                        "mean_ar_30bp_%": 100 * g["ar_stress"].mean(), "median_ar_net_%": 100 * g["ar_net"].median(),
                        "hit_%": 100 * (g["ar_net"] > 0).mean(), "avg_days": g["days"].mean(), "t": t, "p": pv,
                        "p_wilcoxon": wil, "max_trade_%": 100 * g["ar_net"].abs().max()})
    res = pd.DataFrame(out)
    m = res["trade"].str.endswith("jump") | res["period"].eq("all")
    res["p_holm"] = np.nan
    ok = ~m & res["p"].notna()
    res.loc[ok, "p_holm"] = multipletests(res.loc[ok, "p"], method="holm")[1]
    return res


def pot(tr: pd.DataFrame, c: pd.DataFrame, o: pd.DataFrame, names: list[str]) -> pd.Series:
    """Daily returns of a pot that is in SPY except while event trades are open (then equal weight in them)."""
    idx = c.index
    spy = c["SPY"].pct_change()
    legs = tr[tr["trade"].isin(names)]
    contrib = pd.DataFrame(0.0, index=idx, columns=["sum", "n"])
    for x in legs.itertuples(index=False):
        i0, i1 = idx.get_loc(x.entry), idx.get_loc(x.exit)
        if i1 <= i0 and not x.trade.endswith("jump"):
            continue
        s = c[x.ticker]
        if x.trade in ("add_runup", "drop_rundown") and x.dates == "spdji":  # entry at the open of i0
            r = pd.Series(s.iloc[i0:i1 + 1].pct_change().values, index=idx[i0:i1 + 1])
            r.iloc[0] = s.iloc[i0] / o[x.ticker].iloc[i0] - 1
            days = idx[i0:i1 + 1]
        else:  # entry at the close of i0
            r = s.iloc[i0:i1 + 1].pct_change().iloc[1:]
            days = idx[i0 + 1:i1 + 1]
        r = x.sign * r.fillna(0.0)
        r.iloc[0] -= COST / 2
        r.iloc[-1] -= COST / 2
        contrib.loc[days, "sum"] += r.values
        contrib.loc[days, "n"] += 1
    ev = contrib["sum"] / contrib["n"].replace(0, np.nan)
    return ev.fillna(spy).fillna(0.0), contrib["n"]


def perf(r: pd.Series, spy: pd.Series) -> dict:
    r, spy = r.dropna(), spy.reindex(r.index).fillna(0)
    yrs = len(r) / 252
    cagr = (1 + r).prod() ** (1 / yrs) - 1
    scagr = (1 + spy).prod() ** (1 / yrs) - 1
    x = np.vstack([np.ones(len(r)), spy.values]).T
    b, *_ = np.linalg.lstsq(x, r.values, rcond=None)
    res = r.values - x @ b
    se = np.sqrt(res.var(ddof=2) * np.linalg.inv(x.T @ x)[0, 0])
    se = se if se > 1e-9 else np.nan  # pot was plain SPY the whole period
    dd = ((1 + r).cumprod() / (1 + r).cumprod().cummax() - 1).min()
    return {"cagr_%": 100 * cagr, "spy_cagr_%": 100 * scagr, "sharpe": r.mean() / r.std() * np.sqrt(252),
            "spy_sharpe": spy.mean() / spy.std() * np.sqrt(252), "max_dd_%": 100 * dd,
            "alpha_%/yr": 100 * b[0] * 252, "alpha_t": b[0] / se, "beta": b[1]}


def main() -> None:
    sp, evp, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    ev = pd.read_csv(evp, parse_dates=["effective", "announce"])
    c, o = load(sp, sorted(ev["ticker"].unique()))
    tr = trades(ev, c, o)
    tr.to_csv(out / "trades.csv", index=False)
    res = tests(tr)
    res.to_csv(out / "tests.csv", index=False)
    pd.set_option("display.width", 220)
    print(res.round(3).to_string(index=False))
    spy = c["SPY"].pct_change()
    pots, summ = {}, {}
    for name, legs in {"add_runup": ["add_runup"], "add_fade20": ["add_fade20"], "drop_rundown": ["drop_rundown"],
                       "drop_rundown_kept": ["drop_rundown_kept"],
                       "drop_bounce20": ["drop_bounce20"], "runup_both": ["add_runup", "drop_rundown"]}.items():
        r, n = pot(tr, c, o, legs)
        r = r["2000-01-01":]
        pots[name] = r
        summ[name] = {p: perf(r[y0:f"{y1}-12-31"], spy) for p, (y0, y1) in PERIODS.items()}
        summ[name]["days_in_events_%"] = float(100 * (n["2000-01-01":] > 0).mean())
    pd.DataFrame(pots).assign(SPY=spy).to_csv(out / "pots_daily.csv")
    rows = [{"pot": k, "period": p, **v} for k, d in summ.items() for p, v in d.items() if isinstance(v, dict)]
    pt = pd.DataFrame(rows)
    pt.to_csv(out / "pots.csv", index=False)
    print(pt.round(2).to_string(index=False))
    (out / "summary.json").write_text(json.dumps({"tests": res.to_dict("records"), "pots": summ}, default=float,
                                                 indent=1))


if __name__ == "__main__":
    main()

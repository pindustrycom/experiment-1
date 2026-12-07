"""FX carry re-check (Kakushadze & Serur 8.2), with real interest rates, a long history and costs, through 2026.

The October test (research/kakushadze151, PR #26) only had 2019-2026 and rates worked back from the CurrencyShares funds,
which lag a year. Here:
  rates   central bank policy rates, daily, from the BIS (WS_CBPOL); FRED's OECD 3-month interbank rates as a fallback.
          A rate counts from the session after it is published, so nothing is known early.
  spot    Yahoo daily closes of the G10 currencies against the dollar, from 2000.
  rule    at each month's last close, rank the currencies by policy rate; long the top n, short the bottom n, 1/n each.
          A long earns the spot move plus its rate minus the dollar rate (a currency forward), a short the reverse.
  costs   COST_BP of the traded amount each side, plus a 0.4%/yr fee on the gross (retail spread on forwards / CFDs).
  funds   the same rule held with the CurrencyShares ETFs (FXA, FXB, FXC, FXE, FXF, FXY; real fund fees and deposit
          rates are in their adjusted prices), 5 bp a side plus 0.5%/yr borrow on shorts: what a small account could hold.
Everything is excess return over cash (the pot's cash is not paid interest, like the other pots).
"""
from __future__ import annotations

import io
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

START = "2000-01-01"
UA = {"User-Agent": "Mozilla/5.0"}
# currency -> (Yahoo ticker, invert to USD per unit, BIS area, FRED interbank id)
G10 = {
    "EUR": ("EURUSD=X", False, "XM", "IR3TIB01EZM156N"),
    "GBP": ("GBPUSD=X", False, "GB", "IR3TIB01GBM156N"),
    "AUD": ("AUDUSD=X", False, "AU", "IR3TIB01AUM156N"),
    "NZD": ("NZDUSD=X", False, "NZ", "IR3TIB01NZM156N"),
    "JPY": ("JPY=X", True, "JP", "IR3TIB01JPM156N"),
    "CAD": ("CAD=X", True, "CA", "IR3TIB01CAM156N"),
    "CHF": ("CHF=X", True, "CH", "IR3TIB01CHM156N"),
    "NOK": ("NOK=X", True, "NO", "IR3TIB01NOM156N"),
    "SEK": ("SEK=X", True, "SE", "IR3TIB01SEM156N"),
}
G7 = ["EUR", "GBP", "AUD", "JPY", "CAD", "CHF"]          # the paper's set (with USD), and the ones with a CurrencyShares fund
ETF = {"EUR": "FXE", "GBP": "FXB", "AUD": "FXA", "JPY": "FXY", "CAD": "FXC", "CHF": "FXF"}
COST_BP, FEE, ETF_COST_BP, BORROW = 3.0, 0.004, 5.0, 0.005


# ---------------------------------------------------------------- data

def yahoo(t: str, start: str = START) -> pd.Series:
    t0 = int(pd.Timestamp(start, tz="UTC").timestamp())
    for k in range(4):
        try:
            r = requests.get(f"https://query2.finance.yahoo.com/v8/finance/chart/{t}",
                             params={"period1": t0, "period2": int(time.time()) + 86400, "interval": "1d"}, headers=UA, timeout=30)
            r.raise_for_status()
            res = r.json()["chart"]["result"][0]
            adj = res["indicators"].get("adjclose", [{}])[0].get("adjclose") or res["indicators"]["quote"][0]["close"]
            d = pd.to_datetime(res["timestamp"], unit="s", utc=True).tz_convert("America/New_York").normalize().tz_localize(None)
            s = pd.Series(adj, index=d, dtype=float)
            return s[~s.index.duplicated(keep="last")].dropna()
        except Exception as e:  # noqa: BLE001
            print(f"  yahoo {t} try {k + 1}: {e}")
            time.sleep(2 + 3 * k)
    return pd.Series(dtype=float)


def bis_rates() -> pd.DataFrame:
    areas = "+".join(["US"] + [v[2] for v in G10.values()])
    url = f"https://stats.bis.org/api/v1/data/WS_CBPOL/D.{areas}/all?startPeriod=1999-01-01&format=csv"
    r = requests.get(url, headers=UA, timeout=60)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    area = next(c for c in df.columns if c.upper() == "REF_AREA")
    tp = next(c for c in df.columns if c.upper() == "TIME_PERIOD")
    ov = next(c for c in df.columns if c.upper() == "OBS_VALUE")
    back = {"US": "USD", **{v[2]: k for k, v in G10.items()}}
    df = df[[area, tp, ov]].dropna()
    df["cur"] = df[area].map(back)
    out = df.pivot_table(index=pd.to_datetime(df[tp]), columns="cur", values=ov, aggfunc="last").sort_index().ffill() / 100
    return out


def fred_rates() -> pd.DataFrame:
    ids = {"USD": "TB3MS", **{k: v[3] for k, v in G10.items()}}
    out = {}
    for cur, sid in ids.items():
        r = requests.get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}", headers=UA, timeout=30)
        r.raise_for_status()
        s = pd.read_csv(io.StringIO(r.text), index_col=0, parse_dates=True).iloc[:, 0]
        s = pd.to_numeric(s, errors="coerce").dropna() / 100
        s.index = s.index + pd.offsets.MonthBegin(1)       # a month's average is known after it ends
        out[cur] = s
    return pd.DataFrame(out).sort_index().ffill()


def load(cache: Path) -> dict:
    cache.mkdir(parents=True, exist_ok=True)
    f = cache / "data.pkl"
    if f.exists():
        return pd.read_pickle(f)
    spot = {}
    for cur, (t, inv, _, _) in G10.items():
        s = yahoo(t)
        spot[cur] = 1 / s if inv else s
        print(f"  spot {cur}: {len(s)} days from {s.index[0].date() if len(s) else '-'}")
    funds = {cur: yahoo(t) for cur, t in ETF.items()}
    spy = yahoo("SPY")
    src = "BIS policy rates"
    try:
        rates = bis_rates()
    except Exception as e:  # noqa: BLE001
        print(f"  BIS failed ({e}); trying FRED")
        src = "FRED 3-month interbank (monthly)"
        rates = fred_rates()
    print(f"  rates: {src}, {rates.index[0].date()} to {rates.index[-1].date()}, columns {list(rates.columns)}")
    print("  latest rates:", {k: round(float(v) * 100, 2) for k, v in rates.iloc[-1].items()})
    out = {"spot": pd.DataFrame(spot), "funds": pd.DataFrame(funds), "spy": spy, "rates": rates, "src": src}
    pd.to_pickle(out, f)
    return out


# ---------------------------------------------------------------- rule

def month_ends(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    p = idx.to_period("M")
    return idx[np.r_[p[1:] != p[:-1], False]]


def carry_weights(rt: pd.Series, curs: list[str], n: int, usd: bool) -> pd.Series:
    """rt: rates known at the close. usd=True: the dollar is a candidate too (the paper's version; a slot it takes is cash)."""
    score = rt[curs].copy()
    if usd:
        score["USD"] = rt["USD"]
    s = score.dropna().sort_values()
    w = pd.Series(0.0, index=curs)
    for c in s.index[-n:]:
        if c != "USD":
            w[c] += 1 / n
    for c in s.index[:n]:
        if c != "USD":
            w[c] -= 1 / n
    return w


def backtest(spot: pd.DataFrame, rates: pd.DataFrame, curs: list[str], n: int, usd: bool, cost_bp=COST_BP, fee=FEE,
             start=START) -> pd.Series:
    cal = spot.index[spot.index >= start]
    sp = spot[curs].reindex(cal).ffill()
    rd = rates.reindex(cal.union(rates.index)).ffill().shift(1).reindex(cal)    # known from the next session
    gap = cal.to_series().diff().dt.days.fillna(1).to_numpy()
    carry = (rd[curs].sub(rd["USD"], axis=0)).mul(gap / 365, axis=0)           # interest differential for the days held
    ret = sp.pct_change(fill_method=None).fillna(0) + carry.fillna(0)
    me = set(month_ends(cal))
    w = pd.Series(0.0, index=curs)
    out = []
    for i, d in enumerate(cal):
        r = float((w * ret.loc[d]).sum()) - fee * w.abs().sum() * gap[i] / 365 if i else 0.0
        if d in me:
            rt = rates.loc[:d].iloc[:-1].ffill().iloc[-1] if len(rates.loc[:d]) > 1 else None
            if rt is not None and rt[curs + ["USD"]].notna().all():
                nw = carry_weights(rt, curs, n, usd)
                r -= cost_bp / 1e4 * float((nw - w).abs().sum())
                w = nw
        out.append(r)
    return pd.Series(out, index=cal)


def backtest_funds(funds: pd.DataFrame, rates: pd.DataFrame, n: int, usd: bool, start="2008-01-01") -> pd.Series:
    curs = [c for c in G7 if c in funds and funds[c].notna().sum() > 250]
    cal = funds.index[funds.index >= start]
    fp = funds[curs].reindex(cal).ffill()
    ret = fp.pct_change(fill_method=None).fillna(0)
    gap = cal.to_series().diff().dt.days.fillna(1).to_numpy()
    me = set(month_ends(cal))
    w = pd.Series(0.0, index=curs)
    out = []
    for i, d in enumerate(cal):
        r = float((w * ret.loc[d]).sum()) - BORROW * float(w.clip(upper=0).abs().sum()) * gap[i] / 365 if i else 0.0
        if d in me:
            rt = rates.loc[:d].iloc[:-1].ffill().iloc[-1]
            if rt[curs + ["USD"]].notna().all() and fp.loc[d].notna().all():
                nw = carry_weights(rt, curs, n, usd)
                r -= ETF_COST_BP / 1e4 * float((nw - w).abs().sum())
                w = nw
        out.append(r)
    return pd.Series(out, index=cal)


# ---------------------------------------------------------------- stats

def stats(r: pd.Series, spy: pd.Series | None = None) -> dict:
    r = r.dropna()
    if len(r) < 60:
        return {}
    eq = (1 + r).cumprod()
    yrs = (r.index[-1] - r.index[0]).days / 365.25
    vol = r.std() * math.sqrt(252)
    m = (1 + r).groupby(r.index.to_period("M")).prod() - 1
    out = {"from": str(r.index[0].date()), "to": str(r.index[-1].date()), "cagr": float(eq.iloc[-1] ** (1 / yrs) - 1),
           "vol": float(vol), "sharpe": float(r.mean() * 252 / vol) if vol else 0.0,
           "max_dd": float((eq / eq.cummax() - 1).min()), "t_monthly": float(m.mean() / m.std() * math.sqrt(len(m))),
           "worst_month": float(m.min()), "hit_months": float((m > 0).mean())}
    if spy is not None:
        ms = (1 + spy.pct_change().reindex(r.index).fillna(0)).groupby(r.index.to_period("M")).prod() - 1
        out["corr_spy_m"] = float(np.corrcoef(m, ms.reindex(m.index))[0, 1])
    return out


PERIODS = [("2000-2007", "2000-01-01", "2007-12-31"), ("2008-2009 crisis", "2008-01-01", "2009-12-31"),
           ("2010-2018", "2010-01-01", "2018-12-31"), ("2019-2022", "2019-01-01", "2022-12-31"),
           ("2023-now", "2023-01-01", "2030-01-01"), ("2025-now", "2025-01-01", "2030-01-01")]


def run(cache: Path, out: Path) -> dict:
    D = load(cache)
    spot, rates, spy = D["spot"], D["rates"], D["spy"]
    out.mkdir(parents=True, exist_ok=True)
    variants = {
        "G7 2v2, USD in (paper 8.2)": {"curs": G7, "n": 2, "usd": True},
        "G7 2v2, dollar-neutral": {"curs": G7, "n": 2, "usd": False},
        "G10 3v3, USD in": {"curs": list(G10), "n": 3, "usd": True},
        "G10 3v3, dollar-neutral": {"curs": list(G10), "n": 3, "usd": False},
    }
    res, daily = {"rates_source": D["src"], "cost_bp": COST_BP, "fee": FEE, "variants": {}}, {}
    for name, kw in variants.items():
        r = backtest(spot, rates, **kw)
        daily[name] = r
        v = {"all": stats(r, spy)}
        for lab, a, b in PERIODS:
            v[lab] = stats(r[(r.index >= a) & (r.index <= b)], spy)
        v["years"] = {str(y): float((1 + g).prod() - 1) for y, g in r.groupby(r.index.year)}
        v["cost_10bp_fee_1pct"] = stats(backtest(spot, rates, cost_bp=10, fee=0.01, **kw), spy)
        res["variants"][name] = v
    for name, kw in [("ETF G7 2v2, USD in", {"n": 2, "usd": True}), ("ETF G7 2v2, dollar-neutral", {"n": 2, "usd": False})]:
        r = backtest_funds(D["funds"], rates, **kw)
        daily[name] = r
        v = {"all": stats(r, spy)}
        for lab, a, b in PERIODS[1:]:
            v[lab] = stats(r[(r.index >= a) & (r.index <= b)], spy)
        v["years"] = {str(y): float((1 + g).prod() - 1) for y, g in r.groupby(r.index.year)}
        res["variants"][name] = v
    sr = spy.pct_change().dropna()
    res["SPY"] = {"all": stats(sr[sr.index >= START])}
    for lab, a, b in PERIODS:
        res["SPY"][lab] = stats(sr[(sr.index >= a) & (sr.index <= b)])
    # today's book
    rt = rates.ffill().iloc[-1]
    res["today"] = {"rates_pct": {k: round(float(v) * 100, 3) for k, v in rt.items()},
                    **{name: {k: v for k, v in carry_weights(rt, kw["curs"], kw["n"], kw["usd"]).items() if v}
                       for name, kw in variants.items()}}
    pd.DataFrame(daily).to_csv(out / "daily.csv", float_format="%.6g")
    (out / "results.json").write_text(json.dumps(res, indent=1))
    (out / "table.md").write_text(table(res))
    print(table(res))
    return res


def table(res: dict) -> str:
    cols = ["all"] + [p[0] for p in PERIODS]
    L = [f"Rates: {res['rates_source']}. Costs {res['cost_bp']} bp a side + {res['fee']:.1%}/yr on gross; excess over cash.", "",
         "| Variant | " + " | ".join(cols) + " | t (all) | max DD | 10bp+1% fee |", "|" + "---|" * (len(cols) + 4)]
    for name, v in list(res["variants"].items()) + [("SPY (total return)", res["SPY"])]:
        cells = [f"{v[c]['cagr']:+.1%} ({v[c]['sharpe']:.2f})" if v.get(c) else "-" for c in cols]
        a = v["all"]
        hi = v.get("cost_10bp_fee_1pct")
        L.append(f"| {name} | " + " | ".join(cells) + f" | {a.get('t_monthly', float('nan')):.2f} | {a['max_dd']:.0%} | "
                 + (f"{hi['cagr']:+.1%} ({hi['sharpe']:.2f})" if hi else "-") + " |")
    L += ["", "Cells: yearly return (Sharpe).", "", "Today's book: " + json.dumps(res["today"])]
    return "\n".join(L)


if __name__ == "__main__":
    run(Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/fxc"), Path(sys.argv[2] if len(sys.argv) > 2 else "out"))

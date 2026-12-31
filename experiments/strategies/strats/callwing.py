"""BTC call-wing pot: sells delta-hedged out-of-the-money Bitcoin calls on Deribit when the jump gate says they are rich.

Research: research/btc_ssm (rounds 4-11). The book is a strip of OTM calls on the expiry nearest 30 days (18-45 days
left), strikes 1.0-1.6x the index, weighted dK/K^2 (a slice of a variance swap's call side), sold at the bid,
delta-hedged with BTC and held to expiry, where Deribit settles it at its delivery price. It sells only when the bid
premium is above the book's Merton jump-diffusion value (round 10's jump gate): diffusion vol = the rough-vol
30-day forecast less the jump variance, jumps (rate, mean, spread) fitted by maximum likelihood on the past 3 years of
daily BTC returns, at most one jump per 20 days. Backtests: rebuilt chains 2021-26 +0.145 strike units per entry
(t 6.0); real Deribit trades Nov 2024-Dec 2026 +0.060 (t 2.2) against +0.046 for the plain IV-above-forecast gate and
+0.019 for selling every day.

Each US close (strategies.yml): settle expired tranches at Deribit's delivery price, re-hedge the open ones (band of
BAND straddle units, HEDGE_BP a side), open a new tranche if the gate is on, and mark the pot: cash + BTC hedge at the
index - the calls at the ask. A tranche is sized at 1 / ENTRIES_PER_30D of one ATM-straddle's vega per BTC the pot is
worth, so ~a month of daily entries adds up to the research book's exposure. Deribit fees: 0.03% of the index per
option, capped at 12.5% of its price; 0.015% at delivery. Forward only: there is no free history of the quotes.
"""
from __future__ import annotations

import logging
import time
from math import factorial
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.optimize import minimize
from scipy.special import ndtr

log = logging.getLogger(__name__)
KEY = "btc_callwing"
KEYS = (KEY,)
START_USD = 1000.0
DERIBIT = "https://www.deribit.com/api/v2/public"
COINBASE = "https://api.exchange.coinbase.com/products/BTC-USD/candles"
UA = {"User-Agent": "experiment-1 research (https://github.com/pindustrycom/experiment-1)"}
HOURS_KEPT = 1150 * 24            # 3 years of daily returns (jump fit); 2 years of fit + 400 days of rough-vol kernel
DTE_MIN, DTE_MAX, DTE_TARGET = 18, 45, 30
K_LO, K_HI = 1.0, 1.6
ENTRIES_PER_30D = 21              # weekday closes in 30 days
BAND = 0.10
HEDGE_BP = 5.0
FEE, DLV_FEE, FEE_CAP = 3e-4, 1.5e-4, 0.125
LAM_MAX = 0.05                    # jumps per day, at most
NMAX = 8
J = 400                           # rough-vol kernel length in days
MON = {m: i + 1 for i, m in enumerate(["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"])}


# ---------------------------------------------------------------- pricing
def black(F, K, T, sig):
    """Black-76 call price and delta (rates zero, as Deribit's coin-margined options)."""
    F, K, T, sig = (np.asarray(x, float) for x in (F, K, T, sig))
    s = sig * np.sqrt(np.maximum(T, 1e-9))
    d1 = (np.log(F / K) + 0.5 * s ** 2) / s
    return F * ndtr(d1) - K * ndtr(d1 - s), ndtr(d1)


def vega(F, K, T, sig):
    s = sig * np.sqrt(np.maximum(T, 1e-9))
    d1 = (np.log(F / K) + 0.5 * s ** 2) / s
    return F * np.exp(-0.5 * d1 ** 2) / np.sqrt(2 * np.pi) * np.sqrt(T)


def merton_call(F, K, T, s, jp):
    lam, mu, sj = jp["lam"], jp["muJ"], jp["sJ"]
    k = np.exp(mu + 0.5 * sj ** 2) - 1
    out = 0.0
    for n in range(NMAX):
        p = np.exp(-lam * T) * (lam * T) ** n / factorial(n)
        out = out + p * black(F * np.exp(-lam * k * T) * (1 + k) ** n, K, T, np.sqrt(s ** 2 + n * sj ** 2 / T))[0]
    return out


def fit_merton(r) -> dict:
    """Maximum likelihood on daily log returns; jump rate capped at LAM_MAX a day. lam returned per year."""
    r = np.asarray(r, float)
    r = r[np.isfinite(r)]

    def nll(th):
        m, ls, ll, mu, lsj = th
        s2, lam, sj2 = np.exp(2 * ls), LAM_MAX / (1 + np.exp(-ll)), np.exp(2 * lsj)
        dens = np.zeros_like(r)
        for n in range(NMAX):
            v = s2 + n * sj2
            dens += np.exp(-lam) * lam ** n / factorial(n) * np.exp(-0.5 * (r - m - n * mu) ** 2 / v) / np.sqrt(2 * np.pi * v)
        return -np.log(dens + 1e-300).sum()

    best = None
    for lam0 in (0.005, 0.02, 0.045):
        for mu0 in (-0.05, 0.0):
            x0 = [r.mean(), np.log(r.std() * 0.7), np.log(lam0 / (LAM_MAX - lam0)), mu0, np.log(0.08)]
            o = minimize(nll, x0, method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-6, "fatol": 1e-6})
            if best is None or o.fun < best.fun:
                best = o
    _, _, ll, mu, lsj = best.x
    return {"lam": float(LAM_MAX / (1 + np.exp(-ll)) * 365), "muJ": float(mu), "sJ": float(np.exp(lsj))}


# ---------------------------------------------------------------- rough-vol 30-day forecast (research/btc_ssm/sv.py)
def hurst(logrv_daily) -> float:
    y = np.asarray(logrv_daily, float)
    lags = np.arange(1, 21)
    m = [np.nanmean((y[L:] - y[:-L]) ** 2) for L in lags]
    return float(np.polyfit(np.log(lags), np.log(m), 1)[0] / 2)


def rough_f30(close_1h: pd.Series) -> float | None:
    """Annualised variance forecast for the next 30 days from hourly closes: RFSV kernel on 400 days of trailing daily
    log RV, the level correction and hourly jump mixture fitted on the past year (as sv_run.py's rough model)."""
    r = np.log(close_1h).diff().dropna().to_numpy()
    if len(r) < (J + 730) * 24:
        return None
    rv24 = np.convolve(r ** 2, np.ones(24), "full")[: len(r)]
    lrv = np.log(rv24 + 1e-8)
    hh = hurst(lrv[-365 * 24::24][-365:])
    u = np.arange(J) + 0.5
    lags = np.arange(J) * 24

    def logf(t, days):
        w = 1.0 / ((u + days) * u ** (hh + 0.5))
        return (w / w.sum()) @ lrv[t - lags]

    n_fit = 730 * 24
    ts = np.arange(len(r) - n_fit - 1, len(r) - 1)
    base = np.exp(np.array([logf(t, 1.0) for t in ts])) / 24          # forecast made at t for hour t+1
    x = r[ts + 1]

    def nll(q):
        c, lam, mj, sj = q[0], 0.1 / (1 + np.exp(-q[1])), q[2], np.exp(q[3])
        v = base * np.exp(c)
        vj = v + sj ** 2
        d = (1 - lam) * np.exp(-0.5 * (np.log(2 * np.pi * v) + x ** 2 / v)) + lam * np.exp(-0.5 * (np.log(2 * np.pi * vj) + (x - mj) ** 2 / vj))
        return -np.mean(np.log(d + 1e-300))

    sd = float(np.std(x))
    q = minimize(nll, [0.0, np.log(0.01 / 0.09), 0.0, np.log(2.5 * sd)], method="Nelder-Mead", options={"maxiter": 2000}).x
    lam, mj, sj = 0.1 / (1 + np.exp(-q[1])), q[2], np.exp(q[3])
    v30 = np.exp(logf(len(r) - 1, 30.0) + q[0]) / 24
    return float((v30 + lam * (sj ** 2 + mj ** 2)) * 24 * 365)


# ---------------------------------------------------------------- data
def update_hourly(data: Path) -> dict:
    """Coinbase hourly BTC-USD closes, cached in data/crypto/btc_1h.csv (only the missing hours are fetched)."""
    f = data / "crypto" / "btc_1h.csv"
    f.parent.mkdir(parents=True, exist_ok=True)
    old = load_hourly(data)
    end = pd.Timestamp.now(tz="UTC").floor("h").tz_localize(None)
    start = max(old.index[-1] if len(old) else end - pd.Timedelta(hours=HOURS_KEPT), end - pd.Timedelta(hours=HOURS_KEPT))
    frames, t1, fails = [], end, 0
    while t1 > start and fails < 5:
        t0 = max(t1 - pd.Timedelta(hours=300), start)
        try:
            r = requests.get(COINBASE, params={"granularity": 3600, "start": t0.isoformat(), "end": t1.isoformat()}, headers=UA, timeout=30)
            r.raise_for_status()
            frames.append(pd.DataFrame(r.json(), columns=["t", "low", "high", "open", "close", "volume"]))
            t1 = t0
        except Exception as ex:  # noqa: BLE001 - retry a few times, then keep what we have
            fails += 1
            log.warning("coinbase hourly: %s", ex)
        time.sleep(0.35)
    if frames:
        h = pd.concat(frames)
        h["t"] = pd.to_datetime(h["t"].astype(int), unit="s")
        new = h.drop_duplicates("t").set_index("t").sort_index()["close"].astype(float)
        old = pd.concat([old[~old.index.isin(new.index)], new]).sort_index()
        old = old[old.index > end - pd.Timedelta(hours=HOURS_KEPT)]
        old[old.index < end].rename("close").to_csv(f, index_label="t")      # the hour still forming is dropped
    return {"hours": len(old), "last": str(old.index[-1]) if len(old) else None}


def load_hourly(data: Path) -> pd.Series:
    f = data / "crypto" / "btc_1h.csv"
    if not f.exists():
        return pd.Series(dtype=float)
    return pd.read_csv(f, index_col="t", parse_dates=["t"])["close"].sort_index()


def _get(method: str, **params):
    r = requests.get(f"{DERIBIT}/{method}", params=params, headers=UA, timeout=60)
    r.raise_for_status()
    return r.json()["result"]


def parse_name(name: str) -> tuple[pd.Timestamp, float, str]:
    _, d, k, cp = name.split("-")
    exp = pd.Timestamp(year=2000 + int(d[-2:]), month=MON[d[-5:-2]], day=int(d[:-5])) + pd.Timedelta(hours=8)
    return exp, float(k), "call" if cp == "C" else "put"


def fetch_market() -> dict | None:
    """Deribit's BTC option book (bid/ask in BTC, mark IV), the BTC index and recent delivery prices."""
    try:
        book = pd.DataFrame(_get("get_book_summary_by_currency", currency="BTC", kind="option"))
        index = float(_get("get_index_price", index_name="btc_usd")["index_price"])
        dl = _get("get_delivery_prices", index_name="btc_usd", count=60)["data"]
    except Exception as ex:  # noqa: BLE001 - the pot waits a day
        log.warning("deribit: %s", ex)
        return None
    p = book["instrument_name"].map(parse_name)
    book["exp"], book["K"], book["type"] = [x[0] for x in p], [x[1] for x in p], [x[2] for x in p]
    return {"chain": book[["instrument_name", "exp", "K", "type", "bid_price", "ask_price", "mark_price", "mark_iv", "underlying_price"]],
            "index": index, "deliveries": {x["date"]: float(x["delivery_price"]) for x in dl},
            "time": pd.Timestamp.now(tz="UTC").tz_localize(None)}


def signals(hourly: pd.Series) -> dict:
    """The gate's inputs: rough-vol forecast and Merton jump parameters from the past 3 years of daily closes."""
    daily = np.log(hourly.resample("D").last()).diff().dropna()
    return {"f30": rough_f30(hourly), "jp": fit_merton(daily.iloc[-3 * 365:].to_numpy()) if len(daily) > 400 else None}


# ---------------------------------------------------------------- the book
def pick(chain: pd.DataFrame, S: float, now: pd.Timestamp) -> pd.DataFrame | None:
    calls = chain[(chain.type == "call") & (chain.bid_price > 0) & (chain.ask_price > 0)]
    dte = (calls.exp - now) / pd.Timedelta(days=1)
    calls = calls[(dte >= DTE_MIN) & (dte <= DTE_MAX)]
    if calls.empty:
        return None
    exp = calls.exp.iloc[((calls.exp - now) / pd.Timedelta(days=1) - DTE_TARGET).abs().argmin()]
    b = calls[(calls.exp == exp) & (calls.K >= K_LO * S) & (calls.K <= K_HI * S)].sort_values("K")
    if len(b) < 3:
        return None
    ks = b.K.to_numpy()
    return b.assign(w=np.gradient(ks) / ks ** 2 * S ** 2 / 2)


def gate(b: pd.DataFrame, S: float, T: float, sig: dict) -> tuple[bool, float, float]:
    """Bid premium vs the Merton value of the same book (USD per unit weight)."""
    f30, jp = sig["f30"], sig["jp"]
    s = np.sqrt(max(f30 - jp["lam"] * (jp["muJ"] ** 2 + jp["sJ"] ** 2), f30 / 4))
    prem = float((b.w * b.bid_price * S).sum())
    fair = float((b.w * merton_call(S, b.K.to_numpy(), T, s, jp)).sum())
    return prem > fair, prem, fair


def _quote(chain: pd.DataFrame | None, name: str) -> pd.Series | None:
    if chain is None:
        return None
    q = chain[chain.instrument_name == name]
    return q.iloc[0] if len(q) else None


def step(rows: list[dict], last: dict | None, d: pd.Timestamp, ds: str, market: dict | None, sig: dict | None) -> str:
    """Settle, re-hedge, maybe sell a new tranche, and mark the pot at this close."""
    cash = last["cash"] if last else START_USD
    hedge = last["hedge_btc"] if last else 0.0
    tranches = [dict(t) for t in (last or {}).get("tranches", [])]
    prev_value = last["value"] if last else START_USD
    if market is None:
        if not last:
            return "no Deribit quotes yet: starts once they are there"
        rows.append({**last, "date": ds, "ret": 0.0, "reb": False, "note": "no Deribit quotes this close: carried"})
        return f"{ds}: no Deribit quotes, carried"
    S, ch, now = market["index"], market["chain"], market["time"]
    closed, notes = [], []
    # 1. settle tranches that expired
    for t in [t for t in tranches if pd.Timestamp(t["expiry"]) <= now]:
        ST = market["deliveries"].get(t["expiry"][:10], S)
        pay = sum(leg["qty"] * max(ST - leg["K"], 0.0) for leg in t["legs"])
        fee = sum(leg["qty"] * min(DLV_FEE * ST, FEE_CAP * max(ST - leg["K"], 0.0)) for leg in t["legs"])
        cash -= pay + fee
        closed.append({"entry": t["entry"], "expiry": t["expiry"], "premium": t["premium"], "paid": round(pay + fee, 2),
                       "settle": ST, "hedge_pnl": round(t.get("hedge_pnl", 0.0), 2)})
        tranches.remove(t)
    # 2. new tranche
    entry = None
    if sig and sig.get("f30") and sig.get("jp"):
        b = pick(ch, S, now)
        if b is not None:
            exp = b.exp.iloc[0]
            T = (exp - now) / pd.Timedelta(days=365)
            on, prem, fair = gate(b, S, T, sig)
            entry = {"expiry": str(exp), "premium_usd_per_w": round(prem, 2), "jump_fair": round(fair, 2), "sell": on,
                     "f30_vol": round(float(np.sqrt(sig["f30"])), 4)}
            if on:
                iv = b.mark_iv.to_numpy() / 100
                atm = float(np.interp(S, ch[(ch.exp == exp)].sort_values("K").K, ch[(ch.exp == exp)].sort_values("K").mark_iv)) / 100
                unit_w = float((b.w * vega(S, b.K, T, iv)).sum()) / (2 * S * np.exp(-0.125 * atm ** 2 * T) / np.sqrt(2 * np.pi) * np.sqrt(T))
                value_btc = prev_value / S
                scale = value_btc / ENTRIES_PER_30D / unit_w
                legs = [{"name": r.instrument_name, "K": float(r.K), "qty": round(float(r.w * scale), 6),
                         "px": round(float(r.bid_price * S), 4)} for r in b.itertuples()]
                prem_usd = sum(leg["qty"] * leg["px"] for leg in legs)
                fee = sum(leg["qty"] * min(FEE * S, FEE_CAP * leg["px"]) for leg in legs)
                cash += prem_usd - fee
                tranches.append({"entry": ds, "expiry": str(exp), "legs": legs, "premium": round(prem_usd - fee, 2),
                                 "unit_btc": round(value_btc / ENTRIES_PER_30D, 6), "hedge_pnl": 0.0})
                entry["sold_usd"] = round(prem_usd - fee, 2)
    else:
        notes.append("no vol forecast or jump fit this close: no new tranche")
    # 3. hedge: the open calls' delta (mark IVs), traded only when off by more than BAND straddle units
    target, band, short_val = 0.0, 0.0, 0.0
    for t in tranches:
        T = max((pd.Timestamp(t["expiry"]) - now) / pd.Timedelta(days=365), 1e-6)
        for leg in t["legs"]:
            q = _quote(ch, leg["name"])
            iv = float(q.mark_iv) / 100 if q is not None and q.mark_iv > 0 else 0.6
            target += leg["qty"] * float(black(S, leg["K"], T, iv)[1])
            ask = float(q.ask_price) * S if q is not None and q.ask_price > 0 else (float(q.mark_price) * S if q is not None else max(S - leg["K"], 0.0))
            short_val += leg["qty"] * ask
        band += BAND * t["unit_btc"]
    hedge_move = 0.0
    if last and last.get("index_px"):
        hedge_move = hedge * (S - last["index_px"])
        for t in tranches:
            t["hedge_pnl"] = t.get("hedge_pnl", 0.0) + hedge_move * (t["unit_btc"] / max(sum(x["unit_btc"] for x in tranches), 1e-12))
    traded = 0.0
    if abs(target - hedge) > band or not tranches:
        traded = abs(target - hedge)
        cash -= (target - hedge) * S + traded * S * HEDGE_BP / 1e4
        hedge = target
    value = cash + hedge * S - short_val
    ret = value / prev_value - 1 if last else value / START_USD - 1
    row = {"date": ds, "ret": ret, "index": value / START_USD, "value": round(value, 4), "cash": round(cash, 4),
           "hedge_btc": round(hedge, 6), "index_px": S, "w": {"BTC": round(hedge * S / value, 4)} if hedge else {},
           "reb": bool(traded), "tranches": tranches, "closed": closed, "entry": entry, "short_calls_usd": round(short_val, 2)}
    if notes:
        row["note"] = "; ".join(notes)
    rows.append(row)
    sold = "sold a tranche" if entry and entry.get("sell") else "gate off" if entry else "no usable expiry"
    return f"{ds}: {ret:+.4%}; {sold}; {len(tranches)} open, {len(closed)} settled; BTC hedge {hedge:.4f}"


def position_text(row: dict | None) -> str:
    if not row:
        return "No calls sold yet: the first tranche is sold at the next close the jump gate is on."
    tr = row.get("tranches") or []
    e = row.get("entry") or {}
    today = ("sold a new tranche" if e.get("sell") else
             f"gate off (bid premium {e['premium_usd_per_w'] / e['jump_fair']:.0%} of the jump model's value)" if e else "no new tranche")
    if not tr:
        return f"In cash after the {row['date']} close; today: {today}."
    return (f"From the {row['date']} close: {len(tr)} tranches of short BTC calls open (marked at {row['short_calls_usd']:,.2f} USD "
            f"at the ask), hedged with {row['hedge_btc']:.4f} BTC; today: {today}.")

"""Round 9: two ideas from Natenberg's Option Volatility & Pricing that rounds 3-8 never tested.

    python natenberg.py DATA_DIR CHAINS_DIR SV_DIR OUT_DIR

1. The buy side (ch.11, ch.20). Rounds 4-8 only sold vol when ATM IV^2 was above the rough-vol 30-day forecast.
   Natenberg's rule is symmetric: buy vol when implied is below your forecast. Books, delta-hedged hourly with the
   band-0.1 rule, held to expiry, bought at the ask with Deribit fees:
     - long call wing: the round-4 book (OTM calls 1.0-1.6 F, dK/K^2 weights) bought instead of sold
     - long ATM straddle
   Run on (a) round 7's rebuilt daily chains, 2021-04 to 2026-09 (smile and spreads from the month's first real chain,
   level from DVOL, real hourly path), and (b) the real daily Deribit chains, 2026-10-30 to 2026-12-28 (round 8).
   Units: P&L per entry in strike units (P&L / (|net vega| x ATM IV / 2)); 30-day blocks for t-stats.

2. Calendar spreads and forward vol (ch.11, ch.20). Implied vol mean-reverts, so a near expiry priced far above the
   far expiry (inverted term structure, low forward vol) should be sold against the far one, and the reverse when the
   curve is steep. Book: long one far ATM straddle (60-120 days), short near ATM straddles (14-35 days) in the ratio
   that makes the book vega-neutral at entry, delta-hedged hourly, near leg settled at Deribit's delivery price, far leg
   sold back at the bid of the first snapshot after the near expiry. Signal: forward vol between the two expiries minus
   near IV, compared with its own expanding median (rule: long the calendar when the forward vol is below normal, short
   it when above). Run on the 67 real first-of-month chains (2021-04 to 2026-10) and the real daily chains.
   Units: P&L in % of spot per far straddle (USD P&L / spot).
"""
from __future__ import annotations

import json
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import norm

import evaluate as ev
import run
import vrp_variants as vv
from real_daily import load_real
from vrp_trade import bs, delivery_prices, load_chain

warnings.filterwarnings("ignore")
FEE, DLV_FEE, FEE_CAP, HEDGE_BP, BAND, DAYS = vv.FEE, vv.DLV_FEE, vv.FEE_CAP, vv.HEDGE_BP, 0.10, 30


# ------------------------------------------------------------------------------------------- generic book
def hedge_pnl(path, times, legs, unit):
    """Band hedge of the book's delta (w > 0 sold). legs: K, kind, sig, w, exp arrays. Returns hedge P&L and cost."""
    K, kind, sig, w, exp = legs
    tau = np.stack([np.maximum(((e - times[:-1]) / pd.Timedelta(days=365)).to_numpy(), 0.0) for e in exp], 1)
    alive = tau > 0
    _, dl, _ = bs(path[:-1, None], K[None, :], np.maximum(tau, 1e-6), sig[None, :], kind[None, :])
    target = (dl * w[None, :] * alive).sum(1)
    cur, held, traded = 0.0, np.empty(len(target)), 0.0
    for i, h in enumerate(target):
        if i == 0 or abs(h - cur) > BAND * unit:
            traded += abs(h - cur) * path[i]
            cur = h
        held[i] = cur
    traded += abs(cur) * path[-1]
    return float((held * np.diff(path)).sum()), traded * HEDGE_BP / 1e4


def run_book(S0, idx, sig_atm, legs, px_in, times, path, settle, exit_px=None, idx_exit=None):
    """legs = (K, kind, sig, w, exp); px_in = entry price per leg in USD (bid for w > 0, ask for w < 0);
    settle: dict exp -> delivery price for legs that expire within the path; exit_px: USD buy-back (w > 0) / sale
    (w < 0) price for legs still alive at the end. Returns USD P&L and normalisers."""
    K, kind, sig, w, exp = legs
    T = np.array([(e - times[0]) / pd.Timedelta(days=365) for e in exp])
    _, _, vega = bs(S0, K, T, sig, kind)
    gross = float((np.abs(w) * vega).sum())
    unit = gross / (2 * S0 * norm.pdf(0.5 * sig_atm * np.sqrt(T.min())) * np.sqrt(T.min()))
    prem = float((w * px_in).sum())
    fees = float((np.abs(w) * np.minimum(FEE * idx, FEE_CAP * px_in)).sum())
    pay = np.zeros(len(K))
    for i in range(len(K)):
        if exp[i] <= times[-1]:
            ST = settle[exp[i]]
            pay[i] = max(ST - K[i], 0) if kind[i] == "call" else max(K[i] - ST, 0)
            if pay[i] > 0:
                fees += abs(w[i]) * min(DLV_FEE * ST, FEE_CAP * pay[i])
        else:
            pay[i] = exit_px[i]
            if pay[i] > 0:
                fees += abs(w[i]) * min(FEE * idx_exit, FEE_CAP * pay[i])
    h, hc = hedge_pnl(path, times, legs, unit)
    pnl = prem - float((w * pay).sum()) + h - hc - fees
    return {"usd": pnl, "net_vega": float((w * vega).sum()), "gross_vega": gross, "unit": unit}


def path_between(d, t0, t1):
    times = pd.date_range(t0, t1, freq="h")
    return times, d.close.reindex(times - pd.Timedelta(hours=1)).to_numpy()


def t_blocks(x, n=DAYS):
    x = pd.Series(np.asarray(x, float)).dropna()
    b = x.groupby(np.arange(len(x)) // n).mean()
    if len(b) < 3 or b.std() == 0:
        return np.nan, len(b)
    return float(b.mean() / b.std(ddof=1) * np.sqrt(len(b))), len(b)


# ------------------------------------------------------------------------------------------- 1a. rebuilt daily
def calibrate(c1, d, dlv):
    """Per first-of-month chain: call wing (as round 7) plus the ATM straddle's relative half-spread."""
    cal = {}
    for day in sorted(c1.date.unique()):
        e = vv.entry(c1, pd.Timestamp(day), d, dlv)
        if e is None:
            continue
        b = vv.legs(e, "call_strip")
        dv = float(d.dvol.asof(e["day"] - pd.Timedelta(hours=1)))
        if b is None or not np.isfinite(dv):
            continue
        ch = e["ch"]
        atm = ch[ch.strike_price == e["atm_k"]]
        mid, amid = b.mid_usd.to_numpy(), atm.mid_usd.to_numpy()
        cal[e["day"]] = {"m": b.strike_price.to_numpy() / e["S0"], "ivr": b.mark_iv.to_numpy() / 100 / e["sig_atm"],
                         "half": (mid - b.bid_price_usd.to_numpy()) / mid, "w": b.w.to_numpy(),
                         "atm_half": float(((amid - atm.bid_price_usd.to_numpy()) / amid).mean()),
                         "atm_dvol": e["sig_atm"] / (dv / 100)}
    return pd.Series(cal).sort_index()


def rebuilt(d, c1, dlv, fr):
    cal = calibrate(c1, d, dlv)
    end = d.dvol.last_valid_index() - pd.Timedelta(days=DAYS + 1)
    rows = []
    for day in pd.date_range(cal.index[0], end, freq="D"):
        cl = cal.iloc[cal.index.searchsorted(day, side="right") - 1]
        exp = day + pd.Timedelta(days=DAYS)
        times, path = path_between(d, day, exp)
        dv = float(d.dvol.asof(day - pd.Timedelta(hours=1)))
        if not np.isfinite(path).all() or not np.isfinite(dv):
            continue
        S0, sig_atm = float(path[0]), dv / 100 * cl["atm_dvol"]
        row = {"date": day, "iv2": sig_atm ** 2, "rough": float(fr.asof(day)), "rv": float(np.sqrt(((d.r.loc[day:exp - pd.Timedelta(hours=1)] / 100) ** 2).sum() / (DAYS / 365)))}
        ST = float(path[-1])
        books = {"wing": (cl["m"] * S0, np.array(["call"] * len(cl["m"])), sig_atm * cl["ivr"], cl["w"], cl["half"]),
                 "straddle": (np.array([S0, S0]), np.array(["call", "put"]), np.array([sig_atm, sig_atm]), np.array([1.0, 1.0]),
                              np.array([cl["atm_half"]] * 2))}
        for name, (K, kind, iv, w, half) in books.items():
            mid = bs(S0, K, DAYS / 365, iv, kind)[0]
            for side, tag in ((1.0, "short"), (-1.0, "long")):
                ww = side * w
                px = np.where(ww > 0, mid * (1 - half), mid * (1 + half))
                r = run_book(S0, S0, sig_atm, (K, kind, iv, ww, np.array([exp] * len(K))), px, times, path, {exp: ST})
                row[f"{name}_{tag}"] = r["usd"] / (abs(r["net_vega"]) * sig_atm / 2)
        rows.append(row)
    t = pd.DataFrame(rows).set_index("date")
    t["on"] = t.iv2 > t.rough
    return t


def summarize_side(t):
    out = {"entries": len(t), "share_gate_on": float(t.on.mean())}
    rules = {"wing_short_when_on (round 7)": t.wing_short * t.on, "wing_long_when_off": t.wing_long * ~t.on,
             "wing_long_always": t.wing_long, "straddle_long_when_off": t.straddle_long * ~t.on,
             "straddle_long_always": t.straddle_long, "straddle_short_when_on": t.straddle_short * t.on,
             "wing_both_sides": t.wing_short * t.on + t.wing_long * ~t.on,
             "straddle_both_sides": t.straddle_short * t.on + t.straddle_long * ~t.on}
    for k, x in rules.items():
        tb, nb = t_blocks(x)
        sel = x[x != 0]
        out[k] = {"mean_per_entry": float(x.mean()), "t_blocks": tb, "blocks": nb, "traded": int((x != 0).sum()),
                  "mean_when_traded": float(sel.mean()) if len(sel) else None,
                  "by_year": x.groupby(x.index.year).mean().round(4).to_dict()}
    # when the gate is off, was realized vol actually above implied? (the premise of buying)
    off = t[~t.on]
    out["gate_off_share_rv_above_iv"] = float((off.rv ** 2 > off.iv2).mean())
    out["gate_on_share_rv_above_iv"] = float((t[t.on].rv ** 2 > t[t.on].iv2).mean())
    return out


# ------------------------------------------------------------------------------------------- 1b. real daily chains
def real_side(d, c, dlv, fr):
    t_end, t_last = d.index[-1], c.date.max()
    last = c[c.date == t_last].set_index("symbol")
    idx_last = float(d.close.asof(t_last - pd.Timedelta(hours=1)))
    rows = []
    for t0 in sorted(c.date.unique()):
        t0 = pd.Timestamp(t0)
        snap = c[c.date == t0]
        exps = snap.groupby("exp")["T"].first()
        exps = exps[(exps * 365 >= 18) & (exps * 365 <= 45)]
        if exps.empty:
            continue
        exp = (exps * 365 - 30).abs().idxmin()
        ch = snap[(snap.exp == exp) & (snap.bid_price > 0) & (snap.ask_price > 0)].copy()
        S0 = float(ch.underlying_price.median())
        idx = float(d.close.asof(t0 - pd.Timedelta(hours=1)))
        atm_k = ch.strike_price.iloc[(ch.strike_price - S0).abs().argmin()]
        atm = ch[ch.strike_price == atm_k]
        if set(atm.type) != {"call", "put"}:
            continue
        sig_atm = float(atm.mark_iv.mean()) / 100
        wing = vv.legs({"ch": ch, "S0": S0}, "call_strip")
        if wing is None:
            continue
        on = sig_atm ** 2 > float(fr.asof(t0.normalize()))
        done = exp <= t_end
        times, path = path_between(d, t0, exp if done else t_last)
        row = {"entry": t0, "expiry": exp, "on": on, "status": "expired" if done else "open"}
        for name, b in (("wing", wing), ("straddle", atm)):
            K, kind, sig, w = b.strike_price.to_numpy(), b.type.to_numpy(), b.mark_iv.to_numpy() / 100, np.asarray(b.w if "w" in b else np.ones(len(b)), float)
            bid, ask = b.bid_price.to_numpy() * idx, b.ask_price.to_numpy() * idx
            exit_px = None
            if not done:
                q = last.reindex(b.symbol)
                if q.ask_price.isna().any():
                    continue
            for side, tag in ((1.0, "short"), (-1.0, "long")):
                ww = side * w
                px = np.where(ww > 0, bid, ask)
                if not done:
                    exit_px = np.where(ww > 0, q.ask_price.to_numpy(), q.bid_price.fillna(0).to_numpy()) * idx_last
                r = run_book(S0, idx, sig_atm, (K, kind, sig, ww, np.array([exp] * len(K))), px, times, path,
                             {exp: float(dlv.get(exp.normalize(), np.nan))}, exit_px, idx_last)
                row[f"{name}_{tag}"] = r["usd"] / (abs(r["net_vega"]) * sig_atm / 2)
        rows.append(row)
    t = pd.DataFrame(rows)
    out = {}
    for scope, m in (("expired", t.status == "expired"), ("all_open_marked", np.ones(len(t), bool))):
        s = t[m]
        out[scope] = {"entries": len(s), "gate_off": int((~s.on).sum())}
        for k, x in (("wing_short_when_on", s.wing_short * s.on), ("wing_long_when_off", s.wing_long * ~s.on),
                     ("straddle_long_when_off", s.straddle_long * ~s.on), ("straddle_long_always", s.straddle_long),
                     ("wing_both_sides", s.wing_short * s.on + s.wing_long * ~s.on),
                     ("straddle_both_sides", s.straddle_short * s.on + s.straddle_long * ~s.on)):
            sel = x[x != 0]
            out[scope][k] = {"mean_per_entry": float(x.mean()), "traded": int((x != 0).sum()),
                             "mean_when_traded": float(sel.mean()) if len(sel) else None,
                             "won": int((sel > 0).sum())}
    return t, out


# ------------------------------------------------------------------------------------------- 2. calendars
def atm_leg(snap, exp, idx):
    ch = snap[(snap.exp == exp) & (snap.bid_price > 0) & (snap.ask_price > 0)]
    if ch.empty:
        return None
    F = float(ch.underlying_price.median())
    k = ch.strike_price.iloc[(ch.strike_price - F).abs().argmin()]
    a = ch[ch.strike_price == k]
    if set(a.type) != {"call", "put"}:
        return None
    return {"F": F, "K": float(k), "iv": float(a.mark_iv.mean()) / 100, "rows": a, "bid": a.bid_price.to_numpy() * idx,
            "ask": a.ask_price.to_numpy() * idx}


def calendars(d, c, dlv, source):
    """c: chains with date = snapshot time. One entry per snapshot, exit at the first snapshot after the near expiry."""
    snaps = sorted(c.date.unique())
    rows = []
    for t0 in snaps:
        t0 = pd.Timestamp(t0)
        snap = c[c.date == t0]
        exps = snap.groupby("exp")["T"].first() * 365
        later = [pd.Timestamp(s) for s in snaps if pd.Timestamp(s) > t0]
        near_c = exps[(exps >= 14) & (exps <= 35)]
        far_c = exps[(exps >= 60) & (exps <= 120)]
        if near_c.empty or far_c.empty:
            continue
        near = (near_c - 28).abs().idxmin()
        far = (far_c - 90).abs().idxmin()
        exits = [s for s in later if s > near]
        if not exits or exits[0] > d.index[-1] or not np.isfinite(dlv.get(near.normalize(), np.nan)):
            continue
        t1 = exits[0]
        idx0 = float(d.close.asof(t0 - pd.Timedelta(hours=1)))
        idx1 = float(d.close.asof(t1 - pd.Timedelta(hours=1)))
        n, f = atm_leg(snap, near, idx0), atm_leg(snap, far, idx0)
        if n is None or f is None:
            continue
        q = c[c.date == t1].set_index("symbol").reindex(f["rows"].symbol)
        if q.bid_price.isna().any():
            continue
        T1, T2 = exps[near] / 365, exps[far] / 365
        fwd_var = (f["iv"] ** 2 * T2 - n["iv"] ** 2 * T1) / (T2 - T1)
        fwd = np.sqrt(max(fwd_var, 1e-6))
        S0 = idx0
        _, _, vn = bs(n["F"], np.array([n["K"]] * 2), T1, np.array([n["iv"]] * 2), np.array(["call", "put"]))
        _, _, vf = bs(f["F"], np.array([f["K"]] * 2), T2, np.array([f["iv"]] * 2), np.array(["call", "put"]))
        ratio = vf.sum() / vn.sum()                   # near straddles per far straddle (vega-neutral)
        K = np.array([n["K"], n["K"], f["K"], f["K"]])
        kind = np.array(["call", "put", "call", "put"])
        sig = np.array([n["iv"], n["iv"], f["iv"], f["iv"]])
        exp = np.array([near, near, far, far])
        times, path = path_between(d, t0, t1)
        if not np.isfinite(path).all():
            continue
        res = {}
        for side, tag in ((1.0, "long_cal"), (-1.0, "short_cal")):     # long calendar: sell near (w > 0), buy far
            w = side * np.array([ratio, ratio, -1.0, -1.0])
            px = np.where(w > 0, np.r_[n["bid"], f["bid"]], np.r_[n["ask"], f["ask"]])
            far_exit = np.where(w[2:] > 0, q.ask_price.to_numpy(), q.bid_price.to_numpy()) * idx1
            exit_px = np.r_[0.0, 0.0, far_exit]
            r = run_book(S0, idx0, n["iv"], (K, kind, sig, w, exp), px, times, path,
                         {near: float(dlv[near.normalize()])}, exit_px, idx1)
            res[tag] = r["usd"] / S0 * 100
        rows.append({"entry": t0, "exit": t1, "near_days": exps[near], "far_days": exps[far], "near_iv": n["iv"],
                     "far_iv": f["iv"], "fwd_vol": fwd, "slope": fwd - n["iv"], "ratio": ratio, **res, "source": source})
    return pd.DataFrame(rows)


def calendar_summary(t):
    t = t.sort_values("entry").reset_index(drop=True)
    med = t.slope.expanding().median().shift(1)
    t["signal"] = np.where(t.slope < med, 1.0, np.where(t.slope > med, -1.0, 0.0))   # long calendar when fwd vol low
    t.loc[med.isna(), "signal"] = 0.0
    t["rule"] = np.where(t.signal > 0, t.long_cal, np.where(t.signal < 0, t.short_cal, 0.0))
    out = {"entries": len(t), "first": str(t.entry.min().date()), "last": str(t.entry.max().date())}
    for k in ("long_cal", "short_cal", "rule"):
        x = t[k][t.signal != 0] if k == "rule" else t[k]
        out[k] = {"mean_pct_spot": float(x.mean()), "t": float(ev.nw_t(x.to_numpy(), 1)) if len(x) > 5 else None, "n": len(x),
                  "hit": float((x > 0).mean())}
    q = pd.qcut(t.slope, 3, labels=["low_fwd", "mid", "high_fwd"])
    out["long_cal_by_slope_tercile"] = t.groupby(q).long_cal.mean().round(4).to_dict()
    out["corr_slope_vs_long_cal"] = float(t.slope.corr(t.long_cal, method="spearman"))
    return t, out


def main(folder, chains_dir, sv_dir, out):
    d, _ = run.prepare(folder)
    dlv = delivery_prices(folder, d)
    fr = vv.f30(sv_dir, "rough")
    c1 = load_chain(folder)
    res = {}
    t1 = rebuilt(d, c1, dlv, fr)
    t1.to_csv(f"{out}/natenberg_rebuilt_daily.csv")
    res["buy_side_rebuilt_2021_26"] = summarize_side(t1)
    c = load_real(chains_dir)
    t2, s2 = real_side(d, c, dlv, fr)
    t2.to_csv(f"{out}/natenberg_real_daily.csv", index=False)
    res["buy_side_real_chains"] = s2
    cm = c1.copy()
    cm["date"] = cm.date + pd.Timedelta(minutes=10)                # Tardis snapshots are at 00:10 UTC
    cm["date"] = cm.date.dt.floor("h")
    cm = cm[cm.date < c.date.min()]                                # monthly files until the daily ones start
    cal_m = calendars(d, cm, dlv, "monthly")
    cal_d = calendars(d, c, dlv, "daily")
    cal = pd.concat([cal_m, cal_d])
    cal_m, res["calendar_monthly_2021_26"] = calendar_summary(cal_m)
    if len(cal_d) > 5:
        cal_d, res["calendar_real_daily"] = calendar_summary(cal_d)
    pd.concat([cal_m, cal_d]).to_csv(f"{out}/natenberg_calendars.csv", index=False)
    del cal
    with open(f"{out}/natenberg.json", "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main(*sys.argv[1:5])

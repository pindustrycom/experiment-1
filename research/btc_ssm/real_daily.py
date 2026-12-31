"""Round 8: the gated short call wing on the real daily Deribit chains (collect_chains.py, from 2026-10-30), compared
with round 7's rebuilt-chain version on the same days and with selling every day (always-short).

    python real_daily.py DATA_DIR CHAINS_DIR SV_DIR OUT_DIR

Real version: each daily snapshot is an entry, priced at that snapshot's real bid (sold legs) with Deribit fees, the
same book as rounds 4-7 (OTM calls 1.0-1.6 F, dK/K^2 weights, expiry nearest 30 days within 18-45), band-0.1 hourly
hedge on Binance spot, 5 bp per hedge trade. The snapshot is taken when GitHub runs the collector, which drifted from
00:10 to anywhere between 01:00 and 21:30 UTC, so each entry starts at its snapshot's own hour (prices, spot for the
coin-to-USD conversion, hedge path and time to expiry), not at 00:00.
  - closed: expiry before the end of the hourly data -> settled at Deribit's delivery price (identical to
    vrp_variants.book_pnl, checked below).
  - open: still running -> marked at the last snapshot: the same instruments bought back at that snapshot's ask
    (what closing costs, with the taker fee), and at mid (fair value), hedge P&L to that hour.
Gate: sell only when the entry's ATM IV^2 > the rough-vol 30-day forecast made at that day's 00:00 UTC (walk-forward,
sv_run.py, parameters fitted on data before 2026, so the gate is out of sample here).

Rebuilt version (daily_greeks.synth): smile and spreads from the month's first chain (here the real Nov 1 / Dec 1
snapshots, standing in for the Tardis first-of-month file), level from DVOL, entry at 00:00, exactly 30 days,
settled at the Binance close. Deribit switched off its public DVOL history endpoint, so after 2026-10-30 DVOL is
replaced by a proxy: each snapshot's 30-day constant-maturity ATM IV, scaled by the median DVOL / proxy ratio on the 66
Tardis first-of-month chains (2021-2026). Open rebuilt trades are marked the same way on the model (BS at the last
day's level, ask = mid x (1 + half-spread)).

Units: P&L per entry in "strike units" (P&L / (net vega x ATM IV / 2)), as in rounds 4-7; ret = P&L / (one
straddle-vega per BTC x spot), the capital unit of round 7.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

import daily_entries as de
import run
import vrp_variants as vv
from vrp_trade import bs, delivery_prices, load_chain

FEE, DLV_FEE, FEE_CAP, HEDGE_BP, BAND = vv.FEE, vv.DLV_FEE, vv.FEE_CAP, vv.HEDGE_BP, 0.10


# ---------------------------------------------------------------- generic hold / mark P&L for a short-option book
def book(S0, T, K, kind, w, sig, sig_atm, bid_usd, ask_usd, idx, times, path, exp, exit_):
    """Sell at entry (bid for w > 0), band-hedge hourly along `path` (prices at `times`), then exit_:
    ("settle", ST) pays the payoff with delivery fees; ("buyback", px_usd_per_leg, idx_exit) pays the given price
    with the taker fee. Returns pnl in strike units, ret per BTC capital, and the pieces."""
    _, _, vega = bs(S0, K, T, sig, kind)
    nv = float((w * vega).sum())
    if nv <= 0:
        return None
    unit = nv / (2 * S0 * norm.pdf(0.5 * sig_atm * np.sqrt(T)) * np.sqrt(T))
    px = np.where(w > 0, bid_usd, ask_usd)
    prem = float((w * px).sum())
    fees = float((np.abs(w) * np.minimum(FEE * idx, FEE_CAP * px)).sum())
    tau = np.maximum(((exp - times) / pd.Timedelta(days=365)).to_numpy()[:-1], 1e-6)
    _, dl, _ = bs(path[:-1, None], K[None, :], tau[:, None], sig[None, :], kind[None, :])
    target = (dl * w[None, :]).sum(1)
    cur, held, traded = 0.0, np.empty(len(target)), 0.0
    for i, h in enumerate(target):
        if i == 0 or abs(h - cur) > BAND * unit:
            traded += abs(h - cur) * path[i]
            cur = h
        held[i] = cur
    traded += abs(cur) * path[-1]
    hcost = traded * HEDGE_BP / 1e4
    hedge = float((held * np.diff(path)).sum())
    if exit_[0] == "settle":
        ST = exit_[1]
        pay = np.where(kind == "call", np.maximum(ST - K, 0), np.maximum(K - ST, 0))
        fees += float((np.abs(w) * np.where(pay > 0, np.minimum(DLV_FEE * ST, FEE_CAP * pay), 0)).sum())
    else:
        pay, idx_x = exit_[1], exit_[2]
        fees += float((np.abs(w) * np.where(pay > 0, np.minimum(FEE * idx_x, FEE_CAP * pay), 0)).sum())
    pnl = prem - float((w * pay).sum()) + hedge - hcost - fees
    scale = nv * sig_atm / 2
    return {"pnl": pnl / scale, "ret": pnl / (unit * S0), "prem": prem / scale, "options": (prem - float((w * pay).sum())) / scale,
            "hedge": hedge / scale, "costs": -(hcost + fees) / scale}


def path_between(d, t0, t1):
    times = pd.date_range(t0, t1, freq="h")
    return times, d.close.reindex(times - pd.Timedelta(hours=1)).to_numpy()


# ---------------------------------------------------------------- real daily chains
def load_real(chains_dir):
    c = de.load_daily_chains(chains_dir)
    snap = pd.to_datetime(c.groupby("date").timestamp.transform("median"), unit="us").dt.round("h")
    c["day"], c["date"] = c.date, snap                     # date = the snapshot's hour (entry time)
    c["T"] = (c.exp - c.date) / pd.Timedelta(days=365)
    return c


def real_entries(d, c, dlv, fr, t_end):
    """One row per snapshot: the call-wing trade, settled if expired by t_end, else marked at the last snapshot."""
    last = c[c.date == c.date.max()]
    t_last = c.date.max()
    idx_last = float(d.close.asof(t_last - pd.Timedelta(hours=1)))
    quotes = last.set_index("symbol")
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
        S0, T = float(ch.underlying_price.median()), float(ch["T"].iloc[0])
        idx = float(d.close.asof(t0 - pd.Timedelta(hours=1)))
        for k in ("bid_price", "ask_price"):
            ch[k + "_usd"] = ch[k] * idx
        ch["mid_usd"] = 0.5 * (ch.bid_price_usd + ch.ask_price_usd)
        atm_k = ch.strike_price.iloc[(ch.strike_price - S0).abs().argmin()]
        atm = ch[ch.strike_price == atm_k]
        if set(atm.type) != {"call", "put"}:
            continue
        sig_atm = float(atm.mark_iv.mean()) / 100
        b = vv.legs({"ch": ch, "S0": S0}, "call_strip")
        if b is None:
            continue
        K, kind, w, sig = b.strike_price.to_numpy(), b.type.to_numpy(), b.w.to_numpy(), b.mark_iv.to_numpy() / 100
        common = {"S0": S0, "T": T, "K": K, "kind": kind, "w": w, "sig": sig, "sig_atm": sig_atm, "bid_usd": b.bid_price_usd.to_numpy(),
                      "ask_usd": b.ask_price_usd.to_numpy(), "idx": idx, "exp": exp}
        gate = sig_atm ** 2 > float(fr.asof(t0.normalize()))
        row = {"entry": t0, "expiry": exp, "S0": S0, "atm_iv": sig_atm, "rough_vol": float(np.sqrt(fr.asof(t0.normalize()))),
               "gate": gate, "n_legs": len(b), "days": T * 365}
        if exp <= t_end:
            times, path = path_between(d, t0, exp)
            ST = float(dlv.get(exp.normalize(), np.nan))
            r = book(**common, times=times, path=path, exit_=("settle", ST))
            row.update(status="expired", ST=ST, **r)
            # check: identical to round 4's book_pnl when started from the same inputs
            e = {"S0": S0, "T": T, "ST": ST, "path": path, "times": times, "exp": exp, "idx": idx, "sig_atm": sig_atm}
            row["check_book_pnl"] = vv.book_pnl(e, b, "band10", "bid")["pnl"]
        else:
            times, path = path_between(d, t0, t_last)
            q = quotes.reindex(b.symbol)
            ok = q.ask_price.notna().all() and (q.ask_price > 0).all()
            if not ok:
                continue
            ask_x = q.ask_price.to_numpy() * idx_last
            mid_x = 0.5 * (q.bid_price.fillna(0).to_numpy() + q.ask_price.to_numpy()) * idx_last
            r = book(**common, times=times, path=path, exit_=("buyback", ask_x, idx_last))
            rm = book(**common, times=times, path=path, exit_=("buyback", mid_x, idx_last))
            row.update(status="open", ST=np.nan, **r, pnl_mid=rm["pnl"], ret_mid=rm["ret"],
                       days_left=float((exp - t_last) / pd.Timedelta(days=1)))
        rows.append(row)
    t = pd.DataFrame(rows)
    t["pnl_mid"] = t.pnl_mid.fillna(t.pnl) if "pnl_mid" in t else t.pnl
    t["ret_mid"] = t.ret_mid.fillna(t.ret) if "ret_mid" in t else t.ret
    return t


# ---------------------------------------------------------------- DVOL proxy and the rebuilt version
def atm30(snap):
    """30-day constant-maturity ATM IV (variance-time interpolation between the expiries around 30 days)."""
    pts = []
    for exp, g in snap.groupby("exp"):
        T = float(g["T"].iloc[0])
        if T * 365 < 3:
            continue
        F = float(g.underlying_price.median())
        k = g.strike_price.iloc[(g.strike_price - F).abs().argmin()]
        iv = g[(g.strike_price == k)].mark_iv.mean() / 100
        if np.isfinite(iv):
            pts.append((T, iv))
    pts = sorted(pts)
    Ts = np.array([p[0] for p in pts])
    w = np.array([p[1] ** 2 * p[0] for p in pts])
    T30 = 30 / 365
    if len(Ts) < 2 or Ts[0] > T30 or Ts[-1] < T30:
        return np.nan
    return float(np.sqrt(np.interp(T30, Ts, w) / T30))


def dvol_proxy(d, c_real, c_1st):
    hist = []
    for day, g in c_1st.groupby("date"):
        dv = float(d.dvol.asof(pd.Timestamp(day) - pd.Timedelta(hours=1)))
        p = atm30(g)
        if np.isfinite(dv) and np.isfinite(p):
            hist.append(dv / 100 / p)
    ratio = float(np.median(hist))
    s = pd.Series({pd.Timestamp(t): atm30(g) for t, g in c_real.groupby("date")}).dropna() * ratio * 100
    return s, {"ratio_dvol_over_atm30": ratio, "ratio_iqr": [float(np.percentile(hist, 25)), float(np.percentile(hist, 75))],
               "n_months": len(hist)}


def rebuilt_entries(d, c_real, fr, t_end, t_last):
    """Round 7's synth on each snapshot day, calibrated on the month's first real snapshot."""
    cal = {}
    for day0 in (pd.Timestamp("2026-10-30"), pd.Timestamp("2026-11-01"), pd.Timestamp("2026-12-01")):
        cc = c_real[c_real.day == day0]
        if cc.empty:
            continue
        t0 = pd.Timestamp(cc.date.iloc[0])
        cc = cc.assign(date=t0)
        snap = cc
        exps = snap.groupby("exp")["T"].first()
        exps = exps[(exps * 365 >= 18) & (exps * 365 <= 45)]
        exp = (exps * 365 - 30).abs().idxmin()
        ch = snap[(snap.exp == exp) & (snap.bid_price > 0) & (snap.ask_price > 0)].copy()
        S0 = float(ch.underlying_price.median())
        idx = float(d.close.asof(t0 - pd.Timedelta(hours=1)))
        for k in ("bid_price", "ask_price"):
            ch[k + "_usd"] = ch[k] * idx
        ch["mid_usd"] = 0.5 * (ch.bid_price_usd + ch.ask_price_usd)
        atm_k = ch.strike_price.iloc[(ch.strike_price - S0).abs().argmin()]
        sig_atm = float(ch[ch.strike_price == atm_k].mark_iv.mean()) / 100
        b = vv.legs({"ch": ch, "S0": S0}, "call_strip")
        dv = float(d.dvol.asof(t0 - pd.Timedelta(hours=1)))
        mid = b.mid_usd.to_numpy()
        cal[day0] = {"m": b.strike_price.to_numpy() / S0, "ivr": b.mark_iv.to_numpy() / 100 / sig_atm,
                     "half": (mid - b.bid_price_usd.to_numpy()) / mid, "w": b.w.to_numpy(), "atm_dvol": sig_atm / (dv / 100)}
    cal = pd.Series(cal).sort_index()
    rows = []
    for day in sorted(c_real.day.unique()):
        day = pd.Timestamp(day)
        cl = cal.iloc[cal.index.searchsorted(day, side="right") - 1]
        exp = day + pd.Timedelta(days=30)
        dv = float(d.dvol.asof(day - pd.Timedelta(hours=1)))
        S0, T = float(d.close.asof(day - pd.Timedelta(hours=1))), 30 / 365
        sig_atm = dv / 100 * cl["atm_dvol"]
        K, iv = cl["m"] * S0, sig_atm * cl["ivr"]
        kind = np.array(["call"] * len(K))
        mid = bs(S0, K, T, iv, kind)[0]
        common = {"S0": S0, "T": T, "K": K, "kind": kind, "w": cl["w"], "sig": iv, "sig_atm": sig_atm, "bid_usd": mid * (1 - cl["half"]),
                      "ask_usd": mid * (1 + cl["half"]), "idx": S0, "exp": exp}
        row = {"day": day, "atm_iv_rebuilt": sig_atm, "gate_rebuilt": sig_atm ** 2 > float(fr.asof(day))}
        if exp <= t_end:
            times, path = path_between(d, day, exp)
            r = book(**common, times=times, path=path, exit_=("settle", float(path[-1])))
            row.update(status_rebuilt="expired", **{k + "_rebuilt": v for k, v in r.items()})
        else:
            times, path = path_between(d, day, t_last)
            dv_l = float(d.dvol.asof(t_last - pd.Timedelta(hours=1)))
            tau = float((exp - t_last) / pd.Timedelta(days=365))
            S_l = float(path[-1])
            m = bs(S_l, K, tau, dv_l / 100 * cl["atm_dvol"] * cl["ivr"], kind)[0]
            r = book(**common, times=times, path=path, exit_=("buyback", m * (1 + cl["half"]), S_l))
            rm = book(**common, times=times, path=path, exit_=("buyback", m, S_l))
            row.update(status_rebuilt="open", **{k + "_rebuilt": v for k, v in r.items()}, pnl_mid_rebuilt=rm["pnl"],
                       ret_mid_rebuilt=rm["ret"])
        rows.append(row)
    t = pd.DataFrame(rows)
    t["pnl_mid_rebuilt"] = t.pnl_mid_rebuilt.fillna(t.pnl_rebuilt)
    t["ret_mid_rebuilt"] = t.ret_mid_rebuilt.fillna(t.ret_rebuilt)
    return t


def summary(x, on):
    x, on = np.asarray(x, float), np.asarray(on, bool)
    v = x * on
    out = {"entries": len(x), "sold": int(on.sum()), "mean_per_entry": float(v.mean()),
           "mean_when_sold": float(x[on].mean()) if on.any() else None,
           "hit_rate_when_sold": float((x[on] > 0).mean()) if on.any() else None,
           "worst": float(x[on].min()) if on.any() else None, "best": float(x[on].max()) if on.any() else None}
    if len(v) > 2 and v.std() > 0:
        out["naive_t_ignoring_overlap"] = float(v.mean() / v.std(ddof=1) * np.sqrt(len(v)))
    return out


def main(folder, chains_dir, sv_dir, out):
    d, _ = run.prepare(folder)
    dlv = delivery_prices(folder, d)
    fr = vv.f30(sv_dir, "rough")
    c = load_real(chains_dir)
    c1 = load_chain(folder)
    proxy, pinfo = dvol_proxy(d, c, c1)
    # DVOL from the API ends 2026-10-30; afterwards use the proxy (hourly, held between snapshots)
    real_end = d.dvol.last_valid_index()
    px = proxy[proxy.index > real_end].reindex(d.index[d.index > real_end], method="ffill")
    d.loc[px.index, "dvol"] = px.to_numpy()
    overlap = proxy[proxy.index <= real_end + pd.Timedelta(hours=12)]
    pinfo["check_on_2026_10_30"] = {"proxy": float(overlap.iloc[0]) if len(overlap) else None,
                                    "dvol": float(d.dvol.asof(overlap.index[0] - pd.Timedelta(hours=1))) if len(overlap) else None}
    t_end = d.index[-1]
    t_last = c.date.max()
    r = real_entries(d, c, dlv, fr, t_end)
    rb = rebuilt_entries(d, c, fr, t_end, t_last)
    r["day"] = r.entry.dt.normalize()
    t = r.merge(rb, on="day", how="left")
    t.to_csv(f"{out}/real_daily_trades.csv", index=False)

    res = {"data": {"snapshots": int(c.day.nunique()), "first": str(c.day.min().date()), "last": str(c.day.max().date()),
                    "last_snapshot_time": str(t_last), "hourly_data_end": str(t_end), "dvol_proxy": pinfo,
                    "entries": len(t), "expired": int((t.status == "expired").sum()), "open": int((t.status == "open").sum()),
                    "gate_on_days": int(t.gate.sum()), "gate_on_days_rebuilt": int(t.gate_rebuilt.sum()),
                    "gate_agree": float((t.gate == t.gate_rebuilt).mean()),
                    "max_abs_check_vs_book_pnl": float((t.pnl - t.check_book_pnl).abs().max())},
           "btc": {"spot_first": float(t.S0.iloc[0]), "spot_last": float(d.close.iloc[-1])}}
    for scope, m in (("expired_only", t.status == "expired"), ("all_marked_at_ask", np.ones(len(t), bool))):
        s = t[m]
        res[scope] = {
            "real_gated": summary(s.pnl, s.gate), "real_always": summary(s.pnl, np.ones(len(s), bool)),
            "rebuilt_gated": summary(s.pnl_rebuilt, s.gate_rebuilt), "rebuilt_always": summary(s.pnl_rebuilt, np.ones(len(s), bool)),
            "corr_real_vs_rebuilt": float(np.corrcoef(s.pnl, s.pnl_rebuilt)[0, 1]) if len(s) > 2 else None,
            "pieces_real_gated": s[s.gate][["prem", "options", "hedge", "costs", "pnl"]].mean().round(4).to_dict()}
    s = t
    res["all_marked_at_mid"] = {"real_gated": summary(s.pnl_mid, s.gate), "real_always": summary(s.pnl_mid, np.ones(len(s), bool)),
                                "rebuilt_gated": summary(s.pnl_mid_rebuilt, s.gate_rebuilt),
                                "rebuilt_always": summary(s.pnl_mid_rebuilt, np.ones(len(s), bool))}
    # capital view: ladder, each entry 1/30 of one straddle-vega per BTC; sum of entry returns / 30
    res["capital_ladder_return"] = {k: float((t[c_] * g).sum() / 30) for k, c_, g in (
        ("real_gated_ask", "ret", t.gate), ("real_always_ask", "ret", 1.0), ("real_gated_mid", "ret_mid", t.gate),
        ("real_always_mid", "ret_mid", 1.0), ("rebuilt_gated_ask", "ret_rebuilt", t.gate_rebuilt),
        ("rebuilt_always_ask", "ret_rebuilt", 1.0))}
    res["backtest_reference_round7"] = {"rebuilt_2021_26_mean_per_entry_gated": 0.122, "always": 0.171,
                                        "2026_jan_sep_gated": 0.032, "2026_jan_sep_always": -0.036}
    with open(f"{out}/real_daily.json", "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))
    cols = ["entry", "expiry", "status", "gate", "gate_rebuilt", "atm_iv", "rough_vol", "pnl", "pnl_mid", "pnl_rebuilt"]
    print(t[cols].round(3).to_string())


if __name__ == "__main__":
    main(*sys.argv[1:5])

"""Round 11: the jump gate on Deribit's free trade history (history.deribit.com), 2024-11-21 to 2026-12.

    python trade_history.py DATA_DIR CHAINS_DIR SV_DIR TRADES_DIR OUT_DIR

Deribit's public history API keeps every BTC option trade (price, IV, index) from 2024-11-21 on (~7k a day); older
requests return nothing. Trades are not quotes, so each day is built as:
  - entry 08:00 UTC; the expiry with 18-45 days left, nearest 30 days;
  - smile: every trade on that expiry in the 24 h before entry, OTM side only (puts below the index, calls above),
    IV against log-moneyness, weighted quadratic fit (needs >= 15 trades and trades on both sides of 1.15 F);
  - strikes: the expiry's traded strikes from 1.0 to 1.6 F (>= 3), dK/K^2 weights as round 4;
  - bid/ask: Black-76 mid at the fitted IV, half-spreads by moneyness from the latest real first-of-month chain
    (round 7's calibration);
  - settle at Deribit's delivery price, hedge on the real hourly path (band 0.1, 5 bp), fees as before.
Gates: base (ATM IV^2 > rough 30-day forecast), jump gate (bid > Merton value, round 10 parameters), always.
Check: on the days that also have a real daily chain (2026-10-30 on) the trade-built ATM IV and wing premium are
compared with the chain.
"""
from __future__ import annotations

import glob
import json
import sys
import warnings

import numpy as np
import pandas as pd

import jumps as jm
import natenberg as nb
import run
import vrp_variants as vv
from real_daily import load_real
from vrp_trade import bs, delivery_prices, load_chain

warnings.filterwarnings("ignore")
MON = {m: i + 1 for i, m in enumerate(["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"])}


def load_trades(folder):
    t = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(f"{folder}/*.csv.gz"))], ignore_index=True)
    t["time"] = pd.to_datetime(t.timestamp, unit="ms")
    p = t.instrument_name.str.split("-", expand=True)
    dd = p[1].str.extract(r"(\d+)([A-Z]{3})(\d+)")
    t["exp"] = pd.to_datetime({"year": 2000 + dd[2].astype(int), "month": dd[1].map(MON), "day": dd[0].astype(int)}) + pd.Timedelta(hours=8)
    t["K"] = p[2].astype(float)
    t["type"] = np.where(p[3] == "C", "call", "put")
    return t[t.iv > 0]


def smile(tr, F):
    k = np.log(tr.K / F)
    otm = ((tr.type == "call") & (tr.K >= F)) | ((tr.type == "put") & (tr.K < F))
    x, y, w = k[otm].to_numpy(), tr.iv[otm].to_numpy() / 100, np.sqrt(tr.amount[otm].to_numpy())
    if len(x) < 15 or (tr.K[otm] > 1.15 * F).sum() < 3 or (tr.K[otm] < 1.15 * F).sum() < 3:
        return None
    x, y, w = x[(x > -0.7) & (x < 0.7)], y[(x > -0.7) & (x < 0.7)], w[(x > -0.7) & (x < 0.7)]
    c = np.polyfit(x, y, 2, w=w)
    return lambda kk: np.clip(np.polyval(c, np.clip(kk, x.min(), x.max())), 0.05, 5)


def build(d, trades, cal, dlv, fr, jps, chain_days):
    rows = []
    by_day = trades.groupby(trades.time.dt.floor("D"))
    for day, g in by_day:
        t0 = day + pd.Timedelta(hours=8)
        win = pd.concat([g, by_day.get_group(day - pd.Timedelta(days=1))]) if (day - pd.Timedelta(days=1)) in by_day.groups else g
        win = win[(win.time < t0) & (win.time >= t0 - pd.Timedelta(hours=24))]
        dte = (win.exp - t0) / pd.Timedelta(days=1)
        cand = win[(dte >= 18) & (dte <= 45)]
        if cand.empty:
            continue
        exp = cand.exp.iloc[((cand.exp - t0) / pd.Timedelta(days=1) - 30).abs().argmin()]
        if exp > d.index[-1] or exp.normalize() not in dlv.index:
            continue
        tr = win[win.exp == exp]
        F = float(tr.index_price.iloc[-1])
        f = smile(tr, F)
        if f is None:
            continue
        ks = np.sort(tr.K.unique())
        ks = ks[(ks >= F) & (ks <= 1.6 * F)]
        if len(ks) < 3:
            continue
        times, path = nb.path_between(d, t0, exp)
        if not np.isfinite(path).all():
            continue
        S0 = float(path[0])
        T = (exp - t0) / pd.Timedelta(days=365)
        iv = f(np.log(ks / S0))
        sig_atm = float(f(0.0))
        w = np.gradient(ks) / ks ** 2 * S0 ** 2 / 2
        kind = np.array(["call"] * len(ks))
        cl = cal.iloc[max(cal.index.searchsorted(day, side="right") - 1, 0)]
        half = np.interp(ks / S0, cl["m"], cl["half"])
        mid = bs(S0, ks, T, iv, kind)[0]
        bid, ask = mid * (1 - half), mid * (1 + half)
        f30 = float(fr.asof(day))
        jp = jps[day.year]
        on = sig_atm ** 2 > f30
        jon, fair = jm.jump_gate(S0, ks, kind, w, bid, T, jp, f30)
        pnl = jm.run_variant(S0, S0, sig_atm, ks, kind, iv, w, bid, ask, exp, times, path, float(dlv[exp.normalize()]), jp, f30, "base")
        rows.append({"entry": t0, "expiry": exp, "S0": S0, "atm_iv": sig_atm, "f30": f30, "on": on, "jump_on": jon,
                     "prem_bid": float((w * bid).sum()) / S0, "fair_jump": fair / S0, "n_trades": len(tr), "n_strikes": len(ks),
                     "pnl": pnl, "chain_day": day in chain_days})
    return pd.DataFrame(rows).set_index("entry")


def check_vs_chain(t, c):
    """Same day, real 30-day chain: ATM IV and call-wing premium."""
    out = []
    for t0, r in t[t.chain_day].iterrows():
        snap = c[c.date.dt.normalize() == t0.normalize()]
        if snap.empty:
            continue
        ch = snap[(snap.exp == r.expiry) & (snap.bid_price > 0)]
        if ch.empty:
            continue
        S0 = float(ch.underlying_price.median())
        atm_k = ch.strike_price.iloc[(ch.strike_price - S0).abs().argmin()]
        b = vv.legs({"ch": ch, "S0": S0}, "call_strip")
        if b is None:
            continue
        out.append({"date": t0, "atm_trades": r.atm_iv, "atm_chain": float(ch[ch.strike_price == atm_k].mark_iv.mean()) / 100,
                    "prem_trades": r.prem_bid, "prem_chain": float((b.w * b.bid_price).sum())})
    o = pd.DataFrame(out)
    if o.empty:
        return {}
    return {"days": len(o), "atm_iv_corr": float(o.atm_trades.corr(o.atm_chain)), "atm_iv_mean_gap_pts": float((o.atm_trades - o.atm_chain).mean() * 100),
            "premium_corr": float(o.prem_trades.corr(o.prem_chain)), "premium_ratio_median": float((o.prem_trades / o.prem_chain).median())}


def summary(t):
    rules = {"always": t.pnl, "base_gate": t.pnl * t.on, "jump_gate": t.pnl * t.jump_on}
    out = {"entries": len(t), "first": str(t.index[0].date()), "last": str(t.index[-1].date()),
           "share_on": float(t.on.mean()), "share_jump_on": float(t.jump_on.mean()), "gates_agree": float((t.on == t.jump_on).mean())}
    for k, x in rules.items():
        sel = x[x != 0]
        tb, nbk = nb.t_blocks(x)
        out[k] = {"mean_per_entry": float(x.mean()), "t_blocks": tb, "blocks": nbk, "traded": int((x != 0).sum()),
                  "won": float((sel > 0).mean()), "worst": float(sel.min()),
                  "by_half_year": x.groupby(x.index.year.astype(str) + "H" + ((x.index.month - 1) // 6 + 1).astype(str)).mean().round(3).to_dict()}
    out["jump_minus_base_t"] = nb.t_blocks(t.pnl * t.jump_on - t.pnl * t.on)[0]
    rng = np.random.default_rng(0)
    for g in ("on", "jump_on"):
        n, tg, hit = int(t[g].sum()), nb.t_blocks(t.pnl * t[g])[0], 0
        for _ in range(2000):
            m = np.zeros(len(t), bool)
            m[rng.choice(len(t), n, replace=False)] = True
            hit += nb.t_blocks(t.pnl * m)[0] >= tg
        out[f"placebo_{g}"] = hit / 2000
    return out


def main(folder, chains_dir, sv_dir, trades_dir, out):
    d, _ = run.prepare(folder)
    dlv = delivery_prices(folder, d)
    fr = vv.f30(sv_dir, "rough")
    jps = jm.folds(d)
    cal = nb.calibrate(load_chain(folder), d, dlv)
    c = load_real(chains_dir)
    trades = load_trades(trades_dir)
    t = build(d, trades, cal, dlv, fr, jps, set(c.date.dt.normalize().unique()))
    t.to_csv(f"{out}/trade_history_daily.csv")
    res = {"summary": summary(t), "check_vs_real_chain": check_vs_chain(t, c), "trades_loaded": len(trades)}
    with open(f"{out}/trade_history.json", "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main(*sys.argv[1:6])

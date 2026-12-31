"""Round 10: jumps in the call-wing trade (Merton 1976 jump-diffusion), three fixes tested.

    python jumps.py DATA_DIR CHAINS_DIR SV_DIR OUT_DIR

Black-Scholes assumes no jumps; the November 2026 loss came from a jump-like crash. Merton adds Poisson jumps
(rate lam per year, log jump size ~ N(muJ, sJ^2)): the option is a Poisson-weighted sum of Black-76 prices,
    C = sum_n e^(-lam T) (lam T)^n / n! * B76(F_n, K, T, sqrt(s^2 + n sJ^2 / T)),  F_n = F e^(-lam k T) (1+k)^n,
    k = e^(muJ + sJ^2/2) - 1.
Jump parameters: maximum likelihood on daily BTC log returns (00:00 UTC closes) of the three years before each test
year (walk-forward folds like sv_run.py). Diffusion vol s at each entry: the rough-vol 30-day forecast with the jump
part of the variance taken out, s^2 = max(f30 - lam (muJ^2 + sJ^2), f30 / 4).

Variants of the round-7 book (OTM calls 1.0-1.6 F, dK/K^2 weights, sold at the bid, band-0.1 hourly hedge, 30 days):
  base         round 7: sell when ATM IV^2 > rough forecast, Black-Scholes deltas
  jump_gate    sell only when the book's bid premium > its Merton value (jump-fair price) at the same forecast
  call_spread  base gate, plus buy sum(w) calls at the top strike (~1.6 F) at the ask: caps the loss above 1.6 F
  jump_delta   base gate, hedge with Merton deltas instead of Black-Scholes
  all_three    jump gate + call spread + Merton deltas
Run on round 7's rebuilt daily chains (2021-04 to 2026-09) and the real daily Deribit chains (2026-10-30 to 12-28,
expired entries only). Units: strike units per entry as in rounds 4-9; 30-day blocks for t.
"""
from __future__ import annotations

import json
import sys
import warnings
from math import factorial

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

import natenberg as nb
import run
import vrp_variants as vv
from real_daily import load_real
from vrp_trade import bs, delivery_prices, load_chain

warnings.filterwarnings("ignore")
NMAX = 8
DAYS = 30


# ------------------------------------------------------------------------------------------- Merton
LAM_MAX = 0.05            # at most one jump per 20 days; unconstrained MLE puts ~250 tiny "jumps" a year (a fat-tail
                          # mixture of normals, not crashes), so jumps are restricted to rare events


def fit_merton(r, lam_max=LAM_MAX):
    """MLE on daily log returns: drift m, diffusion s, jump rate lam (per day, <= lam_max), muJ, sJ. Annual lam out."""
    r = np.asarray(r, float)
    r = r[np.isfinite(r)]

    def nll(th):
        m, ls, ll, mu, lsj = th
        s2, lam, sj2 = np.exp(2 * ls), lam_max / (1 + np.exp(-ll)), np.exp(2 * lsj)
        dens = np.zeros_like(r)
        for n in range(NMAX):
            p = np.exp(-lam) * lam ** n / factorial(n)
            v = s2 + n * sj2
            dens += p * np.exp(-0.5 * (r - m - n * mu) ** 2 / v) / np.sqrt(2 * np.pi * v)
        return -np.log(dens + 1e-300).sum()

    best = None
    for lam0 in (0.005, 0.02, 0.045):
        for mu0 in (-0.05, 0.0):
            x0 = [r.mean(), np.log(r.std() * 0.7), np.log(lam0 / (lam_max - lam0)), mu0, np.log(0.08)]
            o = minimize(nll, x0, method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-6, "fatol": 1e-6})
            if best is None or o.fun < best.fun:
                best = o
    _m, ls, ll, mu, lsj = best.x
    return {"lam": float(lam_max / (1 + np.exp(-ll)) * 365), "muJ": float(mu), "sJ": float(np.exp(lsj)), "s_diff": float(np.exp(ls) * np.sqrt(365)),
            "nll": float(best.fun), "n": len(r)}


def merton(F, K, T, s, lam, muJ, sJ, kind):
    k = np.exp(muJ + 0.5 * sJ ** 2) - 1
    out = 0.0
    for n in range(NMAX):
        p = np.exp(-lam * T) * (lam * T) ** n / factorial(n)
        Fn = F * np.exp(-lam * k * T) * (1 + k) ** n
        sn = np.sqrt(s ** 2 + n * sJ ** 2 / np.maximum(T, 1e-9))
        out = out + p * bs(Fn, K, T, sn, kind)[0]
    return out


def merton_delta(F, K, T, s, lam, muJ, sJ, kind):
    h = 1e-4 * F
    return (merton(F + h, K, T, s, lam, muJ, sJ, kind) - merton(F - h, K, T, s, lam, muJ, sJ, kind)) / (2 * h)


def folds(d):
    daily = np.log(d.close.resample("D").last()).diff().dropna()      # close of the bar ending 00:00 UTC
    out = {}
    for y in range(2021, 2027):
        r = daily[(daily.index >= f"{y - 3}-01-01") & (daily.index < f"{y}-01-01")]
        out[y] = fit_merton(r.to_numpy())
        out[y]["unconstrained_lam"] = fit_merton(r.to_numpy(), lam_max=1.0)["lam"]
    return out


# ------------------------------------------------------------------------------------------- the book
def run_variant(S0, idx, sig_atm, K, kind, iv, w, bid, ask, exp, times, path, settle, jp, f30, variant, top=None):
    """One entry. top = (K_top, iv_top, bid_top, ask_top) for the cap. Returns P&L in strike units."""
    T = (exp - times[0]) / pd.Timedelta(days=365)
    legs_K, legs_kind, legs_iv, legs_w = K.copy(), kind.copy(), iv.copy(), w.copy()
    px = np.where(w > 0, bid, ask)
    if variant in ("call_spread", "all_three") and top is not None:
        legs_K = np.append(legs_K, top[0])
        legs_kind = np.append(legs_kind, "call")
        legs_iv = np.append(legs_iv, top[1])
        legs_w = np.append(legs_w, -w.sum())
        px = np.append(px, top[3])
    _, _, vega = bs(S0, K, T, iv, kind)
    scale = float((w * vega).sum()) * sig_atm / 2             # same normaliser as the base book, for comparability
    unit = float((w * vega).sum()) / (2 * S0 * norm.pdf(0.5 * sig_atm * np.sqrt(T)) * np.sqrt(T))
    exps = np.array([exp] * len(legs_K))
    if variant in ("jump_delta", "all_three"):
        s_d = np.sqrt(max(f30 - jp["lam"] * (jp["muJ"] ** 2 + jp["sJ"] ** 2), f30 / 4))
        tau = np.maximum(((exp - times[:-1]) / pd.Timedelta(days=365)).to_numpy(), 1e-6)
        dl = merton_delta(path[:-1, None], legs_K[None, :], tau[:, None], s_d, jp["lam"], jp["muJ"], jp["sJ"], legs_kind[None, :])
        target = (dl * legs_w[None, :]).sum(1)
        cur, held, traded = 0.0, np.empty(len(target)), 0.0
        for i, h in enumerate(target):
            if i == 0 or abs(h - cur) > nb.BAND * unit:
                traded += abs(h - cur) * path[i]
                cur = h
            held[i] = cur
        traded += abs(cur) * path[-1]
        hedge, hcost = float((held * np.diff(path)).sum()), traded * nb.HEDGE_BP / 1e4
    else:
        hedge, hcost = nb.hedge_pnl(path, times, (legs_K, legs_kind, legs_iv, legs_w, exps), unit)
    prem = float((legs_w * px).sum())
    fees = float((np.abs(legs_w) * np.minimum(nb.FEE * idx, nb.FEE_CAP * px)).sum())
    ST = settle
    pay = np.where(legs_kind == "call", np.maximum(ST - legs_K, 0), np.maximum(legs_K - ST, 0))
    fees += float((np.abs(legs_w) * np.where(pay > 0, np.minimum(nb.DLV_FEE * ST, nb.FEE_CAP * pay), 0)).sum())
    return (prem - float((legs_w * pay).sum()) + hedge - hcost - fees) / scale


def jump_gate(S0, K, kind, w, bid, T, jp, f30):
    s_d = np.sqrt(max(f30 - jp["lam"] * (jp["muJ"] ** 2 + jp["sJ"] ** 2), f30 / 4))
    fair = float((w * merton(S0, K, T, s_d, jp["lam"], jp["muJ"], jp["sJ"], kind)).sum())
    return float((w * bid).sum()) > fair, fair


VARIANTS = ["base", "jump_gate", "call_spread", "jump_delta", "all_three"]


def rebuilt(d, c1, dlv, fr, jps):
    cal = nb.calibrate(c1, d, dlv)
    end = d.dvol.last_valid_index() - pd.Timedelta(days=DAYS + 1)
    rows = []
    for day in pd.date_range(cal.index[0], end, freq="D"):
        cl = cal.iloc[cal.index.searchsorted(day, side="right") - 1]
        exp = day + pd.Timedelta(days=DAYS)
        times, path = nb.path_between(d, day, exp)
        dv = float(d.dvol.asof(day - pd.Timedelta(hours=1)))
        if not np.isfinite(path).all() or not np.isfinite(dv):
            continue
        S0, sig_atm, T = float(path[0]), dv / 100 * cl["atm_dvol"], DAYS / 365
        f30 = float(fr.asof(day))
        jp = jps[day.year]
        K, iv, w, half = cl["m"] * S0, sig_atm * cl["ivr"], cl["w"], cl["half"]
        kind = np.array(["call"] * len(K))
        mid = bs(S0, K, T, iv, kind)[0]
        bid, ask = mid * (1 - half), mid * (1 + half)
        top = (K[-1], iv[-1], bid[-1], ask[-1])
        on = sig_atm ** 2 > f30
        jon, fair = jump_gate(S0, K, kind, w, bid, T, jp, f30)
        row = {"date": day, "on": on, "jump_on": jon, "prem_bid": float((w * bid).sum()) / S0, "fair_jump": fair / S0}
        for v in VARIANTS:
            row[v] = run_variant(S0, S0, sig_atm, K, kind, iv, w, bid, ask, exp, times, path, float(path[-1]), jp, f30, v, top)
        rows.append(row)
    return pd.DataFrame(rows).set_index("date")


def real(d, c, dlv, fr, jps):
    rows = []
    for t0 in sorted(c.date.unique()):
        t0 = pd.Timestamp(t0)
        snap = c[c.date == t0]
        exps = snap.groupby("exp")["T"].first()
        exps = exps[(exps * 365 >= 18) & (exps * 365 <= 45)]
        if exps.empty:
            continue
        exp = (exps * 365 - 30).abs().idxmin()
        if exp > d.index[-1]:
            continue
        ch = snap[(snap.exp == exp) & (snap.bid_price > 0) & (snap.ask_price > 0)].copy()
        S0 = float(ch.underlying_price.median())
        idx = float(d.close.asof(t0 - pd.Timedelta(hours=1)))
        atm_k = ch.strike_price.iloc[(ch.strike_price - S0).abs().argmin()]
        atm = ch[ch.strike_price == atm_k]
        if set(atm.type) != {"call", "put"}:
            continue
        sig_atm = float(atm.mark_iv.mean()) / 100
        b = vv.legs({"ch": ch, "S0": S0}, "call_strip")
        if b is None:
            continue
        K, kind, iv, w = b.strike_price.to_numpy(), b.type.to_numpy(), b.mark_iv.to_numpy() / 100, b.w.to_numpy()
        bid, ask = b.bid_price.to_numpy() * idx, b.ask_price.to_numpy() * idx
        T = float(b["T"].iloc[0])
        f30 = float(fr.asof(t0.normalize()))
        jp = jps[2026]
        times, path = nb.path_between(d, t0, exp)
        ST = float(dlv.get(exp.normalize(), np.nan))
        top = (K[-1], iv[-1], bid[-1], ask[-1])
        on = sig_atm ** 2 > f30
        jon, fair = jump_gate(S0, K, kind, w, bid, T, jp, f30)
        row = {"entry": t0, "expiry": exp, "on": on, "jump_on": jon, "prem_bid": float((w * bid).sum()) / S0, "fair_jump": fair / S0}
        for v in VARIANTS:
            row[v] = run_variant(S0, idx, sig_atm, K, kind, iv, w, bid, ask, exp, times, path, ST, jp, f30, v, top)
        rows.append(row)
    return pd.DataFrame(rows)


def summarize(t, real_=False):
    rules = {"base (round 7)": t["base"] * t.on, "jump_gate": t["base"] * t.jump_on,
             "call_spread": t["call_spread"] * t.on, "jump_delta": t["jump_delta"] * t.on,
             "all_three": t["all_three"] * t.jump_on, "jump_gate+call_spread": t["call_spread"] * t.jump_on}
    out = {"entries": len(t), "share_on": float(t.on.mean()), "share_jump_on": float(t.jump_on.mean()),
           "gates_agree": float((t.on == t.jump_on).mean())}
    for k, x in rules.items():
        sel = x[x != 0]
        o = {"mean_per_entry": float(x.mean()), "traded": int((x != 0).sum()),
             "mean_when_traded": float(sel.mean()) if len(sel) else None, "worst": float(sel.min()) if len(sel) else None,
             "won": float((sel > 0).mean()) if len(sel) else None}
        if not real_:
            tb, _nbk = nb.t_blocks(x)
            o.update({"t_blocks": tb, "by_year": x.groupby(x.index.year).mean().round(4).to_dict(),
                      "worst_30d_block": float(x.groupby(np.arange(len(x)) // DAYS).mean().min())})
        out[k] = o
    return out


def main(folder, chains_dir, sv_dir, out):
    d, _ = run.prepare(folder)
    dlv = delivery_prices(folder, d)
    fr = vv.f30(sv_dir, "rough")
    jps = folds(d)
    print(json.dumps(jps, indent=1))
    res = {"merton_params_by_fold": jps}
    t1 = rebuilt(d, load_chain(folder), dlv, fr, jps)
    t1.to_csv(f"{out}/jumps_rebuilt_daily.csv")
    res["rebuilt_2021_26"] = summarize(t1)
    t2 = real(d, load_real(chains_dir), dlv, fr, jps)
    t2.to_csv(f"{out}/jumps_real_daily.csv", index=False)
    res["real_chains_expired"] = summarize(t2, real_=True)
    with open(f"{out}/jumps.json", "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    print(json.dumps({k: v for k, v in res.items() if k != "merton_params_by_fold"}, indent=1, default=float))


if __name__ == "__main__":
    main(*sys.argv[1:5])

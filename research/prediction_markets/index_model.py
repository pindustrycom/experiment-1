"""Part 3: Kalshi S&P 500 / Nasdaq-100 contracts vs an options-implied (VIX/VXN) lognormal model.

For each index market snapshot (15m / 1h / 4h before the settlement time, inside the trading session) the model
probability is P(index at settlement in the contract's range) with index_t = SPY_t (or QQQ_t) x prior-day ratio
(FRED SP500 / NASDAQ100 close over SPY/QQQ close), and sigma = k x VIX (VXN) scaled to the minutes left.
k is fitted on in-sample markets (< 2025) only, then frozen for the 2025-01 .. 2026-01 holdout.
Questions: (a) does the model add information to the Kalshi price (logit regression), (b) does trading the gap
between model and the next real taker price beat Kalshi fees out of sample?
"""
import glob, os, re, numpy as np, pandas as pd
from scipy.stats import norm
from scipy.optimize import minimize_scalar
from common import WORK, OUT, taker_fee, holm, day_ttest

PM = os.environ.get("PM_DATA", "/home/user/data/pm"); EXP7 = os.environ.get("EXP7", "/home/user/data/exp7")

def minute_series(sym):
    fs = sorted(glob.glob(f"{EXP7}/{sym}/*.csv"))
    d = pd.concat(pd.read_csv(f, usecols=["date", "close"]) for f in fs)
    d["date"] = pd.to_datetime(d.date, utc=True) + pd.Timedelta(minutes=1)  # bar end = price known at this time
    return d.drop_duplicates("date").set_index("date").close.sort_index()

def fred(sid):
    d = pd.read_csv(f"{PM}/fred_{sid}.csv"); d.columns = ["date", "v"]
    d["v"] = pd.to_numeric(d.v, errors="coerce"); d["date"] = pd.to_datetime(d.date).dt.date
    return d.dropna().set_index("date").v

def parse(title):
    t = title.replace(",", "")
    m = re.search(r"between ([\d.]+) and ([\d.]+)", t)
    if m: return float(m.group(1)), float(m.group(2)) + 0.01
    m = re.search(r"above ([\d.]+)", t)
    if m: return float(m.group(1)), np.inf
    m = re.search(r"below (?:NA and )?([\d.]+)", t)
    if m: return -np.inf, float(m.group(1))
    return np.nan, np.nan

S = pd.read_parquet(f"{WORK}/snapshots.parquet")
S = S[(S.grp == "index") & S.h.isin(["15m", "1h", "4h"])].copy()
mk = pd.read_parquet(f"{WORK}/fin_markets.parquet", columns=["ticker", "title"])
S = S.merge(mk, on="ticker")
S[["lo", "hi"]] = S.title.apply(lambda x: pd.Series(parse(x)))
S = S.dropna(subset=["lo"])
S["ndx"] = S.series.str.startswith("NASDAQ")
sec = {"15m": 900, "1h": 3600, "4h": 14400}
S["close_time"] = pd.to_datetime(S.close_time, utc=True)
S["t0"] = S.close_time - pd.to_timedelta(S.h.map(sec), unit="s")
et = S.t0.dt.tz_convert("America/New_York")
S = S[(et.dt.hour * 60 + et.dt.minute >= 9 * 60 + 35) & (S.close_time.dt.tz_convert("America/New_York").dt.date == et.dt.date)]
S["day"] = et.dt.date

out = []
for ndx, d in S.groupby("ndx"):
    etf, idx, vol = ("QQQ", "NASDAQ100", "VXNCLS") if ndx else ("SPY", "SP500", "VIXCLS")
    px = minute_series(etf)
    daily_close = px.groupby(px.index.tz_convert("America/New_York").date).last()
    ratio = (fred(idx) / daily_close).dropna()
    jump = ratio.pct_change().abs() > 0.0008          # ex-dividend / bad-print days: ratio unreliable
    ratio_prev = ratio.shift(1)[~(jump | jump.shift(1, fill_value=False))]
    vix_prev = fred(vol).shift(1)
    d = d.copy()
    d["etf_t0"] = px.reindex(d.t0, method="ffill").values
    d["etf_age"] = (d.t0.values - px.index[px.index.searchsorted(d.t0, side="right") - 1].values) / np.timedelta64(1, "m")
    d["ratio"] = d.day.map(ratio_prev); d["vix"] = d.day.map(vix_prev)
    d = d[(d.etf_age <= 5)].dropna(subset=["ratio", "vix", "etf_t0"])
    d["S0"] = d.etf_t0 * d.ratio
    d["tau"] = ((d.close_time - d.t0).dt.total_seconds() / 60) / (390 * 252)
    out.append(d)
S = pd.concat(out)
S["oos"] = S.close_time >= pd.Timestamp("2025-01-01", tz="UTC")

def model_p(d, k):
    s = k * d.vix / 100 * np.sqrt(d.tau)
    z = lambda x: (np.log(x / d.S0)) / s
    lo = np.where(np.isfinite(d.lo), norm.cdf(z(d.lo.clip(lower=1))), 0.0)
    hi = np.where(np.isfinite(d.hi), norm.cdf(z(d.hi.replace(np.inf, 1e9))), 1.0)
    return np.clip(hi - lo, 1e-4, 1 - 1e-4)

ins = S[~S.oos]
def nll(k):
    q = model_p(ins, k); return -np.mean(ins.y * np.log(q) + (1 - ins.y) * np.log(1 - q))
K = {}
for ndx, d in ins.groupby("ndx"):
    K[ndx] = minimize_scalar(lambda k: -np.mean(d.y * np.log(model_p(d, k)) + (1 - d.y) * np.log(1 - model_p(d, k))),
                             bounds=(0.2, 3), method="bounded").x
S["q"] = np.concatenate([model_p(S[S.ndx == n], K[n]) for n in (False, True)]) if False else np.nan
for n in (False, True):
    m = S.ndx == n; S.loc[m, "q"] = model_p(S[m], K[n])
print("fitted k (sigma = k x VIX):", {("NDX" if n else "SPX"): round(v, 3) for n, v in K.items()})
S.to_parquet(f"{WORK}/index_model.parquet")

# (a) information: Brier and logit regression y ~ logit(p_kalshi) + logit(q_model)
import statsmodels.api as sm
lg = lambda x: np.log(np.clip(x, .01, .99) / (1 - np.clip(x, .01, .99)))
info = []
for (per, h), d in S.groupby(["oos", "h"]):
    X = sm.add_constant(np.column_stack([lg(d.p), lg(d.q)]))
    r = sm.Logit(d.y.values, X).fit(disp=0, cov_type="cluster", cov_kwds={"groups": pd.factorize(d.day)[0]})
    info.append(dict(period="oos" if per else "in", horizon=h, n=len(d), brier_kalshi=((d.p - d.y) ** 2).mean(),
                     brier_model=((d.q - d.y) ** 2).mean(), coef_kalshi=r.params[1], t_kalshi=r.tvalues[1],
                     coef_model=r.params[2], t_model=r.tvalues[2]))
info = pd.DataFrame(info); info.to_csv(f"{OUT}/index_model_info.csv", index=False); print(info.round(4).to_string())

# (b) trade the gap at the next real taker price, fee 0.035 (index schedule) and 0.07 sensitivity
rows = []
for fm in (0.035, 0.07):
    for m in (0.02, 0.05, 0.10):
        for (per, h), d in S.groupby(["oos", "h"]):
            fy = taker_fee(d.ask_yes, "index", fm); fn = taker_fee(d.ask_no, "index", fm)
            by = (d.q - d.ask_yes - fy > m) & d.ask_yes.notna()
            bn = ((1 - d.q) - d.ask_no - fn > m) & d.ask_no.notna() & ~by
            pnl = pd.concat([(d.y - d.ask_yes - fy)[by], ((1 - d.y) - d.ask_no - fn)[bn]])
            cost = pd.concat([d.ask_yes[by], d.ask_no[bn]])
            day = pd.concat([d.day[by], d.day[bn]])
            if len(pnl) < 20: continue
            g = pd.DataFrame({"day": day, "pnl": pnl, "cost": cost}).groupby("day").sum()
            t, p = day_ttest((g.pnl / g.cost).values)
            rows.append(dict(fee_mult=fm, margin=m, period="oos" if per else "in", horizon=h, trades=len(pnl),
                             days=len(g), ret_per_usd=pnl.sum() / cost.sum(), win_rate=(pnl > 0).mean(), t=t, p=p))
R = pd.DataFrame(rows)
for per in ("in", "oos"):
    mm = R.period == per; R.loc[mm, "holm"] = holm(R.loc[mm, "p"].fillna(1))
R.to_csv(f"{OUT}/index_model_rules.csv", index=False)
pd.set_option("display.width", 250); print(R.round(4).to_string())

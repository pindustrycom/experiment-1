"""Part A + C: combine the pots' daily returns into one book, strictly walk-forward.

Input: research/audit_2026_11/inputs/returns_pit.csv (pots' daily net returns 2019-2026, reversal on the
point-in-time S&P 500). Optional: spy_timed_daily.csv from timing.py (part C swaps SPY for the timed SPY).
Weekly rebalance at Friday's close using only earlier days; 2 bp per unit of weight moved; 2019 only learns.
usage: python pots.py returns_pit.csv spy_timed_daily.csv out_dir
"""
import sys, os
import numpy as np, pandas as pd
from scipy.stats import norm
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import Ridge

R0 = pd.read_csv(sys.argv[1], index_col=0, parse_dates=True).fillna(0)
timed = pd.read_csv(sys.argv[2], index_col=0, parse_dates=True).iloc[:, 0]
OUT = sys.argv[3]; os.makedirs(OUT, exist_ok=True)
COST, CAP, START = 2e-4, 0.40, '2020-01-01'

def combiners(R):
    n = R.shape[1]
    def eq(h): return np.ones(n) / n
    def invvol(h):
        v = h.iloc[-252:].std().values; w = 1 / v; return w / w.sum()
    def minvar(h):
        S = LedoitWolf().fit(h.iloc[-252:].values).covariance_
        w = np.linalg.solve(S, np.ones(n)); w = np.clip(w, 0, None); return w / w.sum()
    def maxsharpe(h):   # means shrunk 75% toward the grand mean (estimation error), LW covariance
        S = LedoitWolf().fit(h.iloc[-252:].values).covariance_
        m = h.mean().values; m = 0.25 * m + 0.75 * m.mean()
        w = np.clip(np.linalg.solve(S, m), 0, None)
        return w / w.sum() if w.sum() > 0 else np.ones(n) / n
    def hedge(h):       # multiplicative weights on weekly log growth, eta fixed a priori
        wk = np.log1p(h).resample('W-FRI').sum()
        s = 2.0 * wk.sum().values; w = np.exp(s - s.max()); return w / w.sum()
    def momentum(h):    # pots with best past 6 months, inverse-vol inside
        r6 = h.iloc[-126:].sum(); top = r6 >= r6.median()
        v = h.iloc[-252:].std(); w = (top / v).values; return w / w.sum()
    def regime(h):      # allocator-style: mean/var by VIX-proxy regime (SPY 21d vol tercile)
        spy = h['SPY'] if 'SPY' in h else h.iloc[:, 0]
        vol = spy.rolling(21).std()
        cut = vol.quantile([1 / 3, 2 / 3]).values
        lab = np.digitize(vol, cut); now = lab[-1]
        sub = h[(lab == now)]
        if len(sub) < 40: sub = h
        sc = (sub.mean() / sub.var()).clip(lower=0).values
        return sc / sc.sum() if sc.sum() > 0 else np.zeros(n)
    def stack(h):       # ridge on each pot's own past (4/13/52w return, vol) -> next week return
        wk = h.resample('W-FRI').sum()
        rows, ys = [], []
        for c in wk:
            s = wk[c]
            X = pd.concat([s.rolling(4).sum(), s.rolling(13).sum(), s.rolling(52, min_periods=13).sum(), s.rolling(13).std()], axis=1, keys=[0, 1, 2, 3])
            X['y'] = s.shift(-1); X['pot'] = c; rows.append(X.reset_index(drop=True))
        D = pd.concat(rows).dropna(subset=[0, 1, 2, 3])
        tr = D.dropna(subset=['y'])
        if len(tr) < 100: return np.ones(n) / n
        m = Ridge(alpha=10.0).fit(tr[[0, 1, 2, 3]].values, tr.y.values)
        last = pd.concat(rows).groupby('pot').tail(1).set_index('pot').reindex(h.columns)
        mu = m.predict(last[[0, 1, 2, 3]].fillna(0).values)
        var = h.iloc[-252:].var().values
        sc = np.clip(mu / var, 0, None)
        return sc / sc.sum() if sc.sum() > 0 else np.ones(n) / n
    return dict(equal=eq, inverse_vol=invvol, min_variance=minvar, max_sharpe_shrunk=maxsharpe,
                hedge_online=hedge, pot_momentum=momentum, regime_allocator=regime, stacked_ridge=stack)

def cap(w):
    for _ in range(20):
        over = w > CAP
        if not over.any(): break
        ex = (w[over] - CAP).sum(); w[over] = CAP; w[~over] += ex * w[~over] / max(w[~over].sum(), 1e-12)
    return w

def run(R, fn):
    days = R.index; fri = set(R.resample('W-FRI').last().index)
    w = np.zeros(R.shape[1]); out = []; prev = w.copy()
    for i, t in enumerate(days):
        if t >= pd.Timestamp(START):
            r = (w * R.iloc[i].values).sum() - COST * np.abs(w - prev).sum(); prev = w.copy()
            out.append((t, r))
            w = w * (1 + R.iloc[i].values); w = w / w.sum() if w.sum() > 0 else w; prev = w.copy()
        if t in fri or t == days[-1]:
            h = R.iloc[:i + 1]
            if len(h) >= 200: w = cap(fn(h).astype(float).copy())
    return pd.Series(dict(out))

def stats(ret, spy):
    spy = spy.reindex(ret.index); X = np.c_[np.ones(len(ret)), spy.values]
    b = np.linalg.lstsq(X, ret.values, rcond=None)[0]; e = ret.values - X @ b
    XtXi = np.linalg.inv(X.T @ X); S = (X * e[:, None]).T @ (X * e[:, None])
    for l in range(1, 6):
        G = (X[l:] * e[l:, None]).T @ (X[:-l] * e[:-l, None]); S += (1 - l / 6) * (G + G.T)
    t = b[0] / np.sqrt((XtXi @ S @ XtXi)[0, 0])
    eq = (1 + ret).cumprod(); yrs = len(ret) / 252
    return dict(cagr=eq.iloc[-1] ** (1 / yrs) - 1, vol=ret.std() * 252 ** .5,
                sharpe=ret.mean() / ret.std() * 252 ** .5, maxdd=(eq / eq.cummax() - 1).min(),
                beta=b[1], alpha_yr=b[0] * 252, t_alpha=t, end_value_1000=1000 * eq.iloc[-1])

universes = {
    'all_pots': R0,
    'no_exp2_synthetic': R0.drop(columns='exp2'),
    'big_one_timed_spy': R0.assign(SPY=timed.reindex(R0.index).fillna(0)),
    'big_one_no_exp2': R0.drop(columns='exp2').assign(SPY=timed.reindex(R0.index).fillna(0)),
}
spy = R0['SPY']; rows = []; daily = {}
for uname, R in universes.items():
    for cname, fn in combiners(R).items():
        ret = run(R, fn); daily[f'{uname}:{cname}'] = ret
        rows.append(dict(universe=uname, combiner=cname, **stats(ret, spy)))
        print(uname, cname, round(rows[-1]['sharpe'], 2), flush=True)
for c in R0:
    ret = R0[c][R0.index >= START]; rows.append(dict(universe='single_pot', combiner=c, **stats(ret, spy)))
T = pd.DataFrame(rows)
tested = T.universe != 'single_pot'
p = pd.Series(2 * (1 - norm.cdf(T.loc[tested, 't_alpha'].abs()))); order = np.argsort(p.values); m = len(p)
holm = np.empty(m); run_ = 0
for i, k in enumerate(order):
    run_ = max(run_, min(1, (m - i) * p.values[k])); holm[k] = run_
T.loc[tested, 'p_holm'] = holm
T.sort_values(['universe', 'sharpe'], ascending=[True, False]).to_csv(f'{OUT}/pots_results.csv', index=False, float_format='%.4f')
pd.DataFrame(daily).to_csv(f'{OUT}/pots_daily.csv.gz', float_format='%.6g')
yr = pd.DataFrame(daily).assign(SPY=spy[spy.index >= START]).groupby(lambda x: x.year).apply(lambda g: (1 + g).prod() - 1)
yr.T.to_csv(f'{OUT}/pots_by_year.csv', float_format='%.4f')
pd.set_option('display.width', 250)
print(T.round(3).to_string())

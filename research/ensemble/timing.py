"""Part B: one 'past + present + future' model for SPY exposure.

Every input is known at the close of day t; the exposure is held over t+1 (and a 1-extra-day-lag
robustness check). Models are refit each January on all earlier data with an h-day purge
(Coqueret & Guida ch.4/10). Test 2006-01 .. 2026-10. Costs 1 bp per unit of SPY traded.
usage: python timing.py <prices_dir> <out_dir>
"""
import sys, json, os
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score

P, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
def px(t, col='adj_close'):
    return pd.read_csv(f'{P}/{t}.csv', index_col='date', parse_dates=True)[col]
spy, qqq, vix, irx = px('SPY'), px('QQQ'), px('^VIX', 'close'), px('^IRX', 'close')
vxn = px('^VXN', 'close')
d = pd.DataFrame({'spy': spy}).join(qqq.rename('qqq')).join(vix.rename('vix')).join(irx.rename('irx')).join(vxn.rename('vxn'))
d = d.ffill().dropna(subset=['spy', 'vix', 'irx'])
r = np.log(d.spy).diff()
rf = (d.irx / 100 / 252).shift(1).fillna(0)          # T-bill carry per day, known in advance
d['r'] = d.spy.pct_change()
d['ex'] = d.r - rf

# ---------- features ----------
F = pd.DataFrame(index=d.index)
# PAST: what prices already did
for k in (1, 5, 21, 63, 252):
    F[f'past_ret{k}'] = np.log(d.spy).diff(k)
F['past_ma50'] = np.log(d.spy / d.spy.rolling(50).mean())
F['past_ma200'] = np.log(d.spy / d.spy.rolling(200).mean())
F['past_dd252'] = np.log(d.spy / d.spy.rolling(252).max())
for k in (5, 21, 63):
    F[f'past_rv{k}'] = np.sqrt(252 * (r ** 2).rolling(k).mean())
F['past_qqq_rel21'] = np.log(d.qqq).diff(21) - np.log(d.spy).diff(21)
# PRESENT: state of the market today
F['now_vix'] = d.vix / 100
F['now_vrp'] = (d.vix / 100) ** 2 - F.past_rv21 ** 2          # implied minus realized variance
F['now_vxn_vix'] = (d.vxn - d.vix) / 100
F['now_irx'] = d.irx / 100
F['now_irx_chg63'] = (d.irx - d.irx.shift(63)) / 100
F['now_monday_next'] = (pd.Series(d.index.dayofweek, d.index).shift(-1) == 0).astype(float)  # calendar is known
dom = pd.Series(d.index.day, d.index)
nxt = pd.Series(d.index, d.index).shift(-1)
F['now_turn_of_month'] = ((nxt.dt.month != pd.Series(d.index.month, d.index)) | (dom <= 3)).astype(float)
# FUTURE: what the market and our models expect next
F['fut_vix_chg5'] = np.log(d.vix).diff(5)
# HAR forecast of next-21d realised vol (refit yearly, below) + VIX as the market's own 30d forecast
rv_d = 252 * r ** 2
har = pd.DataFrame({'d': rv_d, 'w': rv_d.rolling(5).mean(), 'm': rv_d.rolling(22).mean()})
fut_rv = rv_d[::-1].rolling(21).mean()[::-1].shift(-1)  # target: next-21d mean variance
F['fut_har_vol'] = np.nan
years = sorted(set(d.index.year))
for y in years:
    if y < 2000: continue
    tr = (har.index.year < y)
    X = har[tr].iloc[22:-22]; Y = fut_rv[tr].iloc[22:-22]
    ok = X.notna().all(axis=1) & Y.notna()
    m = Ridge(alpha=1e-6).fit(np.log(X[ok] + 1e-8), np.log(Y[ok] + 1e-8))
    te = har.index.year == y
    Xt = har[te]
    p = pd.Series(np.nan, Xt.index)
    okt = Xt.notna().all(axis=1)
    p[okt] = np.sqrt(np.exp(m.predict(np.log(Xt[okt] + 1e-8))))
    F.loc[te, 'fut_har_vol'] = p
F['fut_vix_minus_har'] = d.vix / 100 - F.fut_har_vol
F['fut_vol_slope'] = F.fut_har_vol - F.past_rv63

groups = {'past': [c for c in F if c.startswith('past')],
          'present': [c for c in F if c.startswith('now')],
          'future': [c for c in F if c.startswith('fut')]}
allf = sum(groups.values(), [])

H = 5
y_fwd = d.ex[::-1].rolling(H).sum()[::-1].shift(-1)   # next H days excess return
y1 = d.ex.shift(-1)

# ---------- rule signals from earlier studies (each a known exposure, 0..1.5) ----------
rules = pd.DataFrame(index=d.index)
rules['trend200'] = (F.past_ma200 > 0).astype(float)
rules['voltarget'] = (0.15 / F.fut_har_vol).clip(0, 1.5)               # core-plus A
rules['vrp_on'] = (F.now_vrp > 0).astype(float)                          # risk-on when implied > realised
rules['reversal1d'] = np.where(F.past_ret1 < 0, 1.25, 0.75)
rules['monday'] = np.where(F.now_monday_next == 1, 1.25, 1.0)
rules['tom'] = np.where(F.now_turn_of_month == 1, 1.25, 1.0)

TEST0 = 2006
def walk(model_fn, cols, target, kind='reg'):
    out = pd.Series(np.nan, d.index)
    for y in range(TEST0, years[-1] + 1):
        tr = (d.index.year < y) & (d.index.year >= 1999)
        X, Y = F.loc[tr, cols], target[tr]
        X, Y = X.iloc[:-H - 1], Y.iloc[:-H - 1]       # purge
        ok = X.notna().all(axis=1) & Y.notna()
        X, Y = X[ok], Y[ok]
        mu, sd = X.mean(), X.std() + 1e-12
        te = d.index.year == y
        Xt = F.loc[te, cols]; okt = Xt.notna().all(axis=1)
        m = model_fn()
        if kind == 'clf':
            m.fit((X - mu) / sd, (Y > 0).astype(int))
            out[Xt[okt].index] = m.predict_proba((Xt[okt] - mu) / sd)[:, 1] - 0.5
        else:
            m.fit((X - mu) / sd, Y)
            out[Xt[okt].index] = m.predict((Xt[okt] - mu) / sd)
    return out

preds = {}
mk = {'ridge': (lambda: Ridge(alpha=100.0), 'reg'),
      'logit': (lambda: LogisticRegression(C=0.05, max_iter=2000), 'clf'),
      'gbm': (lambda: HistGradientBoostingRegressor(max_depth=3, max_iter=200, learning_rate=0.03,
                                                    min_samples_leaf=200, random_state=0), 'reg')}
for gname, cols in list(groups.items()) + [('all', allf)]:
    for mname, (fn, kind) in mk.items():
        preds[f'{mname}_{gname}'] = walk(fn, cols, y_fwd, kind)
        print('done', mname, gname, flush=True)
P_ = pd.DataFrame(preds)

# stacked meta-model: ridge on base predictions + rule exposures, fitted on OOS predictions only
stack_in = pd.concat([P_[[c for c in P_ if c.endswith('_all') or c.split('_')[1] in groups]],
                      rules.add_prefix('rule_')], axis=1)
stack = pd.Series(np.nan, d.index)
for y in range(TEST0 + 3, years[-1] + 1):        # needs 3 years of OOS base preds to learn weights
    tr = (d.index.year < y) & (d.index.year >= TEST0)
    X, Y = stack_in[tr].iloc[:-H - 1], y_fwd[tr].iloc[:-H - 1]
    ok = X.notna().all(axis=1) & Y.notna(); X, Y = X[ok], Y[ok]
    mu, sd = X.mean(), X.std() + 1e-12
    m = Ridge(alpha=1000.0).fit((X - mu) / sd, Y)
    te = d.index.year == y; Xt = stack_in[te]; okt = Xt.notna().all(axis=1)
    stack[Xt[okt].index] = m.predict((Xt[okt] - mu) / sd)
P_['stack_everything'] = stack

# ---------- turn forecasts into an exposure ----------
# Half-Kelly style: w = mu_ann / (gamma * var_ann), gamma fixed a priori at 2 so that the long-run
# premium (~6%/yr) at long-run variance (~3.5%/yr) gives ~0.9. Clipped to [0, 1.5]. Not tuned.
GAMMA = 2.0
def expo_from(pred, kind):
    var = F.fut_har_vol ** 2
    if kind == 'clf':      # probability edge -> expected return via long-run |5d move|
        mu_ann = (2 * pred) * (y_fwd.abs().rolling(1260, min_periods=252).mean() * 252 / H)
    else:
        mu_ann = pred * 252 / H
    return (mu_ann / (GAMMA * var)).clip(0, 1.5)

expos = {}
for c in P_:
    expos[c] = expo_from(P_[c], 'clf' if c.startswith('logit') else 'reg')
for c in rules:
    expos['rule_' + c] = rules[c].clip(0, 1.5)
expos['rules_average'] = rules.mean(axis=1).clip(0, 1.5)
expos['spy_hold'] = pd.Series(1.0, d.index)
E = pd.DataFrame(expos)

def evaluate(w, lag=1, cost=1e-4):
    w = w.shift(lag - 1)                   # lag=1: decided at close t, held over t+1
    ret = rf.shift(-1) + w * d.ex.shift(-1) - cost * w.diff().abs()
    ret = ret.dropna(); ret = ret[(ret.index.year >= TEST0)]
    spy_ex = d.ex.shift(-1).reindex(ret.index)
    ex = ret - rf.shift(-1).reindex(ret.index)
    # alpha vs SPY at the same beta, Newey-West 5 lags
    X = np.c_[np.ones(len(ex)), spy_ex.values]; b = np.linalg.lstsq(X, ex.values, rcond=None)[0]
    e = ex.values - X @ b; n = len(e); L = 5
    XtXi = np.linalg.inv(X.T @ X); S = (X * e[:, None]).T @ (X * e[:, None])
    for l in range(1, L + 1):
        G = (X[l:] * e[l:, None]).T @ (X[:-l] * e[:-l, None]); S += (1 - l / (L + 1)) * (G + G.T)
    V = XtXi @ S @ XtXi; t_alpha = b[0] / np.sqrt(V[0, 0])
    eq = (1 + ret).cumprod()
    yrs = len(ret) / 252
    return dict(cagr=eq.iloc[-1] ** (1 / yrs) - 1, vol=ret.std() * np.sqrt(252),
                sharpe=ex.mean() / ex.std() * np.sqrt(252), maxdd=(eq / eq.cummax() - 1).min(),
                beta=b[1], alpha_yr=b[0] * 252, t_alpha=t_alpha, avg_expo=w.reindex(ret.index).mean(),
                turnover_yr=w.diff().abs().reindex(ret.index).sum() / yrs)

rows = []
for c in E:
    m1 = evaluate(E[c]); m2 = evaluate(E[c], lag=2)
    pr = P_[c] if c in P_ else None
    auc = r2 = np.nan
    if pr is not None:
        ok = pr.notna() & y_fwd.notna() & (d.index.year >= TEST0)
        auc = roc_auc_score((y_fwd[ok] > 0).astype(int), pr[ok])
        if not c.startswith('logit'):
            hist_mean = y_fwd.expanding(1260).mean().shift(H + 1)[ok]
            r2 = 1 - ((y_fwd[ok] - pr[ok]) ** 2).sum() / ((y_fwd[ok] - hist_mean) ** 2).sum()
    rows.append(dict(name=c, **m1, t_alpha_lag2=m2['t_alpha'], cagr_lag2=m2['cagr'], auc_5d=auc, oos_r2_5d=r2))
R = pd.DataFrame(rows).set_index('name')
# Holm across all tested exposures (excluding the benchmark)
tested = R.drop('spy_hold')
from scipy.stats import norm
p = pd.Series(2 * (1 - norm.cdf(tested.t_alpha.abs())), tested.index)
order = np.argsort(p.values); m = len(p); holm = np.empty(m); run = 0
for i, k in enumerate(order):
    run = max(run, min(1, (m - i) * p.values[k])); holm[k] = run
R.loc[tested.index, 'p'] = p.values; R.loc[tested.index, 'p_holm'] = holm
R = R.sort_values('sharpe', ascending=False)
R.to_csv(f'{OUT}/timing_results.csv', float_format='%.4f')
E.to_csv(f'{OUT}/timing_exposures.csv.gz', float_format='%.4f')
# keep the stacked model's daily net return for part C
w = E['stack_everything']
ret = (rf.shift(-1) + w * d.ex.shift(-1) - 1e-4 * w.diff().abs()).shift(1)  # dated on the day earned
ret.rename('spy_timed').to_csv(f'{OUT}/spy_timed_daily.csv', float_format='%.6g')
# what drives the GBM 'all' model this year: permutation-free proxy = ridge coefficients on latest fit
pd.set_option('display.width', 250)
print(R[['cagr', 'vol', 'sharpe', 'maxdd', 'beta', 'alpha_yr', 't_alpha', 't_alpha_lag2', 'auc_5d', 'oos_r2_5d', 'avg_expo', 'turnover_yr', 'p_holm']].round(3).to_string())
print('latest exposures', E.iloc[-1].round(2).to_dict())

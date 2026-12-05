"""Every subset of the pots x 3 weighting rules, ranked, with luck corrections.

10 return streams (9 pots + the timed SPY from timing.py) -> 1023 subsets x {equal, inverse vol, min variance}
= 3069 portfolios. Weights set at each Friday close from the past 252 days only, held to the next Friday
(constant-weight within the week), 2 bp per unit of weight changed, test 2020-01 .. 2026-10.
Ranked by Sharpe; alpha t vs SPY (Newey-West 5), Holm over all 3069, deflated Sharpe ratio (Bailey &
Lopez de Prado 2014) for the number of trials, and rank stability 2020-22 vs 2023-26.
usage: python combos.py returns_pit.csv spy_timed_daily.csv out_dir
"""
import sys, os, itertools
import numpy as np, pandas as pd
from scipy.stats import norm, spearmanr, skew, kurtosis
from sklearn.covariance import LedoitWolf

R = pd.read_csv(sys.argv[1], index_col=0, parse_dates=True).fillna(0)
R['spy_timed'] = pd.read_csv(sys.argv[2], index_col=0, parse_dates=True).iloc[:, 0].reindex(R.index).fillna(0)
OUT = sys.argv[3]; os.makedirs(OUT, exist_ok=True)
names = list(R.columns); N = len(names); COST = 2e-4; START = pd.Timestamp('2020-01-01')
X = R.values; idx = R.index
fridays = [i for i, t in enumerate(idx) if i >= 252 and (i + 1 == len(idx) or idx[i + 1].week != t.week)]
# per-rebalance stats on the full 10-stream panel (sub-blocks are used per subset)
vols, covs = {}, {}
for i in fridays:
    h = X[i - 251:i + 1]
    vols[i] = h.std(0) + 1e-9
    covs[i] = LedoitWolf().fit(h).covariance_
test = np.where(idx >= START)[0]
week_of = np.searchsorted(fridays, test, side='left') - 1   # last rebalance strictly before day t
spy = R['SPY'].values[test]

def weights(sub, rule, i):
    if rule == 'equal': return np.ones(len(sub)) / len(sub)
    if rule == 'inverse_vol':
        w = 1 / vols[i][sub]; return w / w.sum()
    S = covs[i][np.ix_(sub, sub)]
    w = np.clip(np.linalg.solve(S, np.ones(len(sub))), 0, None)
    return w / w.sum() if w.sum() > 0 else np.ones(len(sub)) / len(sub)

def nw_t(ret):
    Z = np.c_[np.ones(len(ret)), spy]; b = np.linalg.lstsq(Z, ret, rcond=None)[0]; e = ret - Z @ b
    A = np.linalg.inv(Z.T @ Z); S = (Z * e[:, None]).T @ (Z * e[:, None])
    for l in range(1, 6):
        G = (Z[l:] * e[l:, None]).T @ (Z[:-l] * e[:-l, None]); S += (1 - l / 6) * (G + G.T)
    return b[0] * 252, b[1], b[0] / np.sqrt((A @ S @ A)[0, 0])

def sharpe(r): return r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else 0.0
split = idx[test] < pd.Timestamp('2023-01-01')
rows, daily = [], {}
for k in range(1, N + 1):
    for sub in itertools.combinations(range(N), k):
        sub = list(sub)
        for rule in (['equal'] if k == 1 else ['equal', 'inverse_vol', 'min_variance']):
            W = np.array([weights(sub, rule, i) for i in fridays])        # rebalance x k
            Wd = W[week_of]                                               # test day x k
            ret = (Wd * X[test][:, sub]).sum(1)
            chg = np.r_[0, np.abs(np.diff(Wd, axis=0)).sum(1)]
            ret = ret - COST * chg
            eq = np.cumprod(1 + ret); yrs = len(ret) / 252
            a, beta, t = nw_t(ret)
            rows.append(dict(pots='+'.join(names[j] for j in sub), n_pots=k, rule=rule,
                             has_exp2='exp2' in [names[j] for j in sub],
                             cagr=eq[-1] ** (1 / yrs) - 1, vol=ret.std() * np.sqrt(252), sharpe=sharpe(ret),
                             maxdd=(eq / np.maximum.accumulate(eq) - 1).min(), beta=beta, alpha_yr=a, t_alpha=t,
                             sharpe_2020_22=sharpe(ret[split]), sharpe_2023_26=sharpe(ret[~split]),
                             skew=skew(ret), kurt=kurtosis(ret, fisher=False), end_1000=1000 * eq[-1]))
            daily[rows[-1]['pots'] + ':' + rule] = ret
T = pd.DataFrame(rows)
M = len(T)
# Holm over all portfolios
p = 2 * (1 - norm.cdf(T.t_alpha.abs().values)); order = np.argsort(p); holm = np.empty(M); run = 0
for i, j in enumerate(order):
    run = max(run, min(1, (M - i) * p[j])); holm[j] = run
T['p_holm'] = holm
# Deflated Sharpe ratio (daily units), trials = M, variance of trial Sharpes from the trials themselves
n = len(test); sr_d = T.sharpe / np.sqrt(252); v = sr_d.var(); g = 0.5772156649
sr0 = np.sqrt(v) * ((1 - g) * norm.ppf(1 - 1 / M) + g * norm.ppf(1 - 1 / (M * np.e)))
T['deflated_sharpe_prob'] = norm.cdf((sr_d - sr0) * np.sqrt(n - 1) /
                                     np.sqrt(1 - T['skew'] * sr_d + (T['kurt'] - 1) / 4 * sr_d ** 2))
T['rank'] = T.sharpe.rank(ascending=False).astype(int)
T = T.sort_values('rank')
T.to_csv(f'{OUT}/combos_ranked.csv', index=False, float_format='%.4f')
rho = spearmanr(T.sharpe_2020_22, T.sharpe_2023_26).statistic
top = T.nlargest(100, 'sharpe_2020_22')
summary = dict(portfolios=M, sharpe_threshold_deflated=float(sr0 * np.sqrt(252)),
               pass_holm=int((T.p_holm < 0.05).sum()), pass_holm_no_exp2=int(((T.p_holm < 0.05) & ~T.has_exp2).sum()),
               pass_dsr95=int((T.deflated_sharpe_prob > 0.95).sum()),
               pass_dsr95_no_exp2=int(((T.deflated_sharpe_prob > 0.95) & ~T.has_exp2).sum()),
               rank_corr_2020_22_vs_2023_26=float(rho),
               top100_early_mean_sharpe_late=float(top.sharpe_2023_26.mean()),
               all_mean_sharpe_late=float(T.sharpe_2023_26.mean()),
               spy_sharpe_late=float(T[T.pots == 'SPY'].sharpe_2023_26.iloc[0]))
import json; json.dump(summary, open(f'{OUT}/combos_summary.json', 'w'), indent=1)
# how often each pot / rule appears in the top 5%
top5 = T[T['rank'] <= M // 20]
freq = {nm: float(top5.pots.str.split('+').apply(lambda s: nm in s).mean()) for nm in names}
json.dump(dict(pot_share_in_top5pct=freq, rule_share_in_top5pct=top5.rule.value_counts(normalize=True).to_dict()),
          open(f'{OUT}/combos_top5pct.json', 'w'), indent=1)
pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 70)
cols = ['rank', 'pots', 'rule', 'cagr', 'sharpe', 'maxdd', 'beta', 't_alpha', 'p_holm', 'deflated_sharpe_prob', 'sharpe_2020_22', 'sharpe_2023_26']
print(T[cols].head(15).round(3).to_string(index=False))
print('--- best without exp2'); print(T[~T.has_exp2][cols].head(15).round(3).to_string(index=False))
print('--- single pots'); print(T[T.n_pots == 1][cols].round(3).to_string(index=False))
print(json.dumps(summary, indent=1)); print(freq, top5.rule.value_counts(normalize=True).round(2).to_dict())

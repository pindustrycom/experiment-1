# One big ensemble: every model, past + present + future, combined

Joaquin, 2026-12-05: "can't we combine them all, the mathematical models, and build a big one based on past, present and future?"

Three layers, all strictly walk-forward (refit each January on earlier data only, 5-day purge), costs included,
Holm correction across everything tested (Sharma ch.9 costs, Coqueret & Guida ch.4/10 validation).

## 1. Market-timing model for SPY (`timing.py`, 2006-01 to 2026-10, 1 bp per unit traded)

21 inputs in three groups, all known at the close:
- **Past**: SPY returns 1/5/21/63/252d, distance to 50d and 200d averages, drawdown from 1-year high, realised vol 5/21/63d, QQQ vs SPY.
- **Present**: VIX, implied minus realised variance, VXN minus VIX, T-bill yield and its 3-month change, Monday next, turn of month.
- **Future**: HAR forecast of next-month vol (our timescale-ladder baseline), VIX minus that forecast, forecast vol slope, VIX 5-day change.

Models: ridge, logistic and gradient-boosted trees on each group and on all 21, plus earlier rules (200d trend, vol target,
VRP on/off, 1-day reversal, Monday, turn of month), plus a stacked meta-model learning weights over all of them from
their own out-of-sample forecasts. Forecast -> exposure by a fixed half-Kelly rule (mu / (2 var), 0 to 1.5x), not tuned.

| | Per year | Sharpe | Worst drop | Alpha t vs SPY | AUC 5d | Holm p |
|---|---|---|---|---|---|---|
| SPY hold | 11.0% | 0.55 | -55% | | | |
| Average of the 6 simple rules | 11.5% | 0.65 | -43% | 2.3 (2.0 with an extra day's lag) | | 0.40 |
| VRP on/off rule | 12.4% | 0.70 | -41% | 2.0 | | 0.78 |
| Logistic on "future" inputs | 14.7% | 0.70 | -31% | 2.1 (1.1 lagged) | 0.503 | 0.67 |
| **Stacked "everything" model** | 13.8% | 0.63 | -47% | **-0.5** | 0.509 | 1.0 |
| Gradient trees on all 21 inputs | 5.6% | 0.28 | -62% | -1.9 | 0.474 | 0.92 |

Out-of-sample R^2 of the 5-day forecast is 0.001 for the stack and negative for every other model. The bigger the model,
the worse it did: trees on all inputs are the worst row. The simple rules mostly cut risk (lower beta), they do not predict.
(The stack only trades from 2009, after 3 years of base forecasts, so its row includes 2006-08 in cash.)

## 2. Combining the pots' returns (`pots.py`, test 2020-01 to 2026-10, 2 bp per unit moved, max 40% per pot)

Eight weekly walk-forward combiners on the 9 pots with history (reversal on the point-in-time S&P 500):
equal weight, inverse vol, minimum variance (Ledoit-Wolf), shrunk max-Sharpe, online Hedge (multiplicative weights),
pot momentum, regime allocator, stacked ridge forecaster.

| | Per year | Sharpe | Worst drop | Beta | Alpha t | Holm p |
|---|---|---|---|---|---|---|
| SPY | 15.3% | 0.81 | -34% | 1.0 | | |
| Min variance, with Exp2 | 6.8% | 1.51 | -9% | 0.16 | 3.3 | **0.026** |
| Equal weight, with Exp2 | 15.9% | 1.12 | -25% | 0.67 | 2.7 | 0.19 |
| Equal weight, **without** Exp2 synthetic | 15.7% | 1.04 | -27% | 0.72 | 2.0 | 1.0 |
| Online Hedge, without Exp2 | 19.5% | 0.99 | -27% | 0.93 | 1.6 | 1.0 |
| Pot momentum, without Exp2 | 15.1% | 1.06 | -21% | 0.52 | 1.8 | 1.0 |
| Regime allocator, without Exp2 | 8.4% | 0.60 | -33% | 0.69 | -0.7 | 1.0 |

The only combination that passes Holm is minimum variance, and it passes because it puts most of its money in Exp2's
replay, which uses a synthetic variance swap we cannot trade (with real VIX products Exp2's Sharpe fell 1.54 -> ~0.95,
see the OpenBB study). Take Exp2 out and nothing passes. Fancier combiners (stacked ridge, regime, max-Sharpe) do
worse than equal weight, as the forecast-combination literature predicts (estimation error beats the gain).

## 3. The big one (`pots.py`, universes `big_one_*`)

All pots plus the timed SPY from part 1 instead of plain SPY. It changes almost nothing (equal weight Sharpe 1.08 vs 1.12;
without Exp2 1.00 vs 1.04): the timing layer has no signal to add.

## Verdict
Combining many models that each have no edge gives a smoother book, not an edge. Diversifying across pots is real
(equal weight without Exp2 cuts SPY's worst drop from -34% to -27% at about the same return), but the "big model" adds nothing on top
of simple averaging, and its forecasts are coin flips (AUC 0.47-0.52). Same answer as the up/down odds ML combo (AUC 0.501)
and the October allocator walk-forward (lost to SPY in 2026).

Caveats: pot histories are replays (13F/Pelosi copies and Exp2 are flattered); 2020-26 is short for part 2;
SPY data ends 2026-10-26.

Run: `python timing.py <papers-data>/prices out/` then `python pots.py research/audit_2026_11/inputs/returns_pit.csv out/spy_timed_daily.csv out/`.

## 4. Every combination, ranked (`combos.py`, results/combos_ranked.csv)

Joaquin, 2026-12-04: "try all the permutations and combinations of all the strategies on the pots and data we have, and rank them."
10 return streams (9 pots + timed SPY) -> all 1023 subsets x {equal, inverse vol, min variance} = **3,049 portfolios**,
weekly walk-forward weights from the past 252 days, 2 bp per unit moved, 2020-01 to 2026-10. Ranked by Sharpe, with
Holm over all 3,049 and the deflated Sharpe ratio (Bailey & Lopez de Prado), which raises the bar to Sharpe ~1.20 for this many tries.

| | Count |
|---|---|
| Pass Holm | 245, **all contain Exp2** (synthetic, untradeable) |
| Deflated Sharpe > 95% | 119, **all contain Exp2** |
| Without Exp2: pass either | **0 of 1,515** |

- Top of the table: min variance over Exp2 + one or two others (Sharpe 2.16, +17.7%/yr, worst drop -13%). Exp2 alone is rank 9; everything above it is the same book with a sliver of another pot.
- Best without Exp2: trend + best ideas + Pelosi + Exp7, equal weight, +17.3%/yr, Sharpe 1.25, worst drop -17%, alpha t 2.8, Holm 1.0, deflated-Sharpe probability 0.55 (a coin flip).
- **The ranking does not persist.** Without Exp2, the rank correlation between 2020-22 and 2023-26 is 0.04. The 50 best combinations in 2020-22 averaged Sharpe 0.94 in 2023-26, below the average combination (1.22) and the same as the 50 worst (0.94). Picking the top of this table is picking past luck.
- 66% of non-Exp2 combinations beat SPY's Sharpe (diversification lowers volatility), but only 27% beat its return.
- Equal weight has the highest median Sharpe (0.95) without Exp2; min variance the lowest (0.77).

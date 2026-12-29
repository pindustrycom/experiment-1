# Ladder vs VIX (2026-12-29)

`vix_compare.py` (needs ladder.py's `ladder.pkl` from the main-branch version of this folder, PR #46). Rerun on SPY
1-minute bars through 2026-12 (exp7-data release); VIX from the papers-data release (ends 2026-10-26, so the test
stops at Oct 2026). Test 2023-01 onwards, everything fitted on 2019-2022.

**Forecast race (QLIKE vs VIX, negative = better, DM t):**

| | month (46) | day (959) |
|---|---|---|
| HAR | +65% (t 2.8, worse) | 0% |
| ladder | -10% (t -0.3) | -9% (t -1.4) |
| VIX + ladder mix | -28% (t -0.9) | **-14% (t -2.4)** |

The ladder ties VIX on the month and adds real information next to it on the day (mix weights: 0.40 on log VIX,
0.70 on log ladder). HAR alone loses to VIX on the month by a lot, which is why the stock test (HAR vs IV) failed.

**Trade: short one-month SPX variance swap at VIX^2, synthetic (% of strike per month):**

| rule | months on | mean | t | worst month | won |
|---|---|---|---|---|---|
| always | 46 | +30.7 | 3.4 | -350 (Apr 2025) | 85% |
| only when VIX^2 > ladder forecast | 26 | +24.4 | 4.7 | -25 | 88% |
| only when VIX^2 > HAR forecast | 13 | +12.5 | 3.5 | -9 | 92% |

Months the ladder switched on averaged +43%, off months +15%: the gate ranks months well and dodged April 2025 and
August 2024. But random gates that trade 26 of the 46 months reach t >= 4.7 in 36% of draws (one -350% month
dominates the always-short t), so the higher t is not evidence of skill yet. Synthetic only; tradeable versions (VX
futures, ETPs, PR #13) kept ~60% of the synthetic Sharpe.

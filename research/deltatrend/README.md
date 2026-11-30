# DeltaTrend Trading (YouTube @deltatrendtrading): do the strategies in his videos work? (2026-11-30)

Joaquin asked to look into the channel. Paper research only, no real money.

**Verdict: nothing passes. And the channel mostly agrees.** DeltaTrend (a Columbia student, ~41.5k YouTube
subscribers, sells an AI research tool called QuantPad) is a *debunking* channel: he codes guru day-trading setups
(8AM ORB, TJR/ICT, FVGs, order blocks, Powell Trades, Fabio Valentini's IVB) and mostly shows they have no edge.
We rebuilt the ones with concrete rules and got the same answer: **27 rule variants, none beats costs after Holm
correction, none beats holding QQQ/SPY.** No paper pot offered.

## What the channel contains (survey)
14 long videos + 104 shorts (listed with yt-dlp in GitHub Actions; YouTube blocked captions with a bot check, so
rules come from his free code gist, video descriptions and post captions).

| Video | What he claims | Testable here? |
|---|---|---|
| "Does The 8AM ORB Work?" (RP Profits' 8AM opening range, NQ) + free Pine gist | "a resounding no" over 5 years, plus prop-firm pass sim | **Yes, full rules in the gist** |
| "The Quant Process ep. 4": ES ORB 09:30-10:00, first 1-min close outside, 1:1 triple barrier | baseline is a coin flip with negative mean R; only long-vs-short and gap size matter | **Yes** |
| Fabio Valentini IVB (long-only NQ opening-range breakout) | PF 2.26 over one year of NQ, "sounds good until you look closer" | Partly: exact IVB rules not published, tested the generic long-only ORB family |
| "I Coded FVGs — Do They Work?", "Coding every PD array" (order blocks, iFVGs) | mostly no | FVG yes (ICT convention), order blocks no (too discretionary) |
| "I Coded This Daytrading Guru's Strategy" (TJR, 7 years, 3k+ trades) | no alpha | No: rules not published |
| "I Coded Powell Trades' Strategy" | ~22% chance to pass a TopStep $150k combine, ~$206 EV/account, no positive per-trade EV; "not something I would deploy" | No: discretionary (rejection blocks + Fib) |
| "I Fixed Her Strategy" (Alorah Ziva) | his optimised version: ~5x Sharpe, 4x returns on a 1-year OOS | No: rules not published, 1-year OOS is too short to mean much |
| "Is Orderflow Imbalance Tradable?" (Cont-Kukanov-Stoikov 2011) | R² 63% same-bin, lagged one bin R² falls 78x, so not tradable | Agree, needs L1 quotes we don't have |
| Prop-firm Monte Carlo, EV, overfitting, Markov chains, options pricing | education, no trading rule | n/a |

## Results

### 1. RP Profits' 8AM ORB (his gist, rebuilt in Python, NQ)
Rules (gist defaults): zone = 08:00-08:15 NY 15-min candle; skip day if zone > 20 points; direction = 09:30 1-min
close above / below the zone, else ATR(14) fallback; limit entry at zone middle in 09:00-11:00; stop = farthest
Asia / London session high-low lying 5-10 points away (else 8); target 4R; one trade a day; flat 16:15;
2 NQ contracts on $50k, $1.40/contract/side, plus 1 tick slippage on stop/time exits.

| 2018-01 to 2026-11 | trades | win | PF | $/trade | t | total | max DD |
|---|---|---|---|---|---|---|---|
| Gist defaults | 761 | 20.6% | 0.97 | -$8 | -0.34 | **-$6,044** | -51% |
| 2018-2023 only | 610 | 20.0% | 0.93 | -$20 | -0.77 | -$12,041 | -51% |
| 2024-2026 only (when it went viral) | 151 | 23.2% | 1.16 | +$40 | 0.72 | +$5,997 | -13% |
| Buy & hold Nasdaq-100, same $50k, 1x | | | | | t 2.36 | **+$83,568** | -22% |

- Coin-flip direction with the same entries/exits (100 seeds): the gist beats 45% of them. The 09:30 direction signal adds nothing.
- 8 variants (no ATR fallback, break-even stop, RR 1 / 2, no zone filter, fade, 09:30 zone, rules scaled to price
  level): best is t 1.1 on 28 trades. RR 1 is significantly *negative* (t -4.0).
- The 2024-26 profit is the period the strategy was picked from; before that it lost every year 2018-2021.
  The fixed point rules (20/8/5-10 pts) were tuned at NQ ~20,000: in 2018 (NQ ~7,000) the same 8 points is a stop
  three times wider in % terms. Scaling the rules to price makes it flat in both halves (t -1.0 / 0.1).
- Bug we caught in our own first run, worth knowing about guru backtests: counting a target hit inside the same
  1-minute bar as the limit fill (we can't know the order) turned RR 1 into a fake t 6.3 / 63% win rate. Fixed by
  allowing only the stop on the fill bar. TradingView "bar magnifier" backtests can have the same blind spot.

### 2. Opening-range breakouts and FVGs on SPY / QQQ (2019-01 to 2026-10, 1-min RTH, 1.5 bp round trip)
| Rule | trades | net/trade | t | Sharpe | Sharpe 2019-23 | Sharpe 2024-26 |
|---|---|---|---|---|---|---|
| SPY ORB30 both sides 1:1 (Quant Process ep. 4) | 1,968 | -2.3 bp | -1.9 | -0.67 | -0.79 | -0.41 |
| QQQ ORB30 both sides 1:1 | 1,934 | -0.5 bp | -0.3 | -0.10 | -0.23 | 0.19 |
| QQQ ORB30 long-only 1:1 (best of 14) | 1,334 | +2.1 bp | 1.1 | 0.40 | 0.39 | 0.45 |
| QQQ ORB15 long-only 2:1 (IVB-style) | 1,454 | +1.4 bp | 0.7 | 0.26 | 0.30 | 0.18 |
| QQQ FVG 5m both sides 2:1 | 4,989 | -0.5 bp | -0.9 | -0.34 | -0.28 | -0.48 |
| SPY FVG 5m both sides 2:1 | 5,099 | -0.9 bp | -2.5 | -0.83 | -0.93 | -0.63 |
| Hold QQQ / SPY (close to close) | | | | 0.92 / 0.78 | | |

- His ep. 4 finding reproduces: the both-sides ORB is a coin flip that loses its costs; long beats short.
  Long-only ORB on QQQ is the only thing with a positive sign, and it is mostly the market's upward drift taken
  on about 2 days in 3: beta 0.18, alpha t -0.1 vs QQQ, Sharpe 0.40 vs 0.92 for just holding QQQ. Same story as research/monday_long.
- Gap size: no stable effect (QQQ smallest-gap quartile t -2.7, the other three not significant, no monotone pattern).

### 3. Multiple testing
27 rule variants, Holm across all of them (`results/all_tests.csv`). The only significant line is a *loser*
(NQ 8AM ORB with RR 1, t -4.0). Best positive line: t 1.1 (Holm 1.0). The project's bar is t 3.8 (edge tests,
2026-10-26). Sharma ch. 2 (factor zoo, Harvey et al.) and ch. 8 (publication decay) are the reason the bar is high:
these setups were picked after a run of good months and published on social media.

## Data and method
- NQ stand-in: Dukascopy USATECHIDXUSD (Nasdaq-100 CFD) 1-min bid candles, 2018-01 to 2026-11, trades nearly 24h
  (closes 16:15-18:00 NY like NQ), so the Asia, London and 08:00 sessions exist. No data gaps (no failed days).
  Same index points as NQ, minus the futures basis, which does not matter for intraday point moves. Release
  `deltatrend-data`, fetched by `.github/workflows/deltatrend.yml` (`fetch_dukascopy.py`), since the sandbox can't reach it.
- SPY/QQQ: exp7-data release (Tiingo IEX 1-min, regular hours only, which is why the 8AM ORB uses the CFD).
- Costs: NQ $1.40/contract/side + 1 tick slippage on stop and time exits (limit entries and targets fill at price);
  ETFs 1.5 bp round trip (~0.25 pt + commission on ES). Sharma ch. 9 costs for liquid index products are lower than
  his S&P 500 stock 5 bp, so this is fair to the strategies.
- Out-of-sample: the 2024-26 vs before split (the setups went viral 2024-25), plus a random-direction control.
  Universe: index products only, so survivorship does not apply.
- Assumptions where the gist is silent: stop levels must be on the losing side of entry; stop wins a same-minute
  tie; no target on the fill minute.

```
python run_orb8am.py      # DT_DATA=/path/to/deltatrend-data (USATECHIDXUSD_*.csv.gz)
python run_etf.py         # EXP7=/path/to/exp7-data (QQQ/, SPY/ monthly csv)
python summarize.py       # results/all_tests.csv
```

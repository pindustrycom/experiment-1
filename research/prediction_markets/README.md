# Prediction market mispricing (Kalshi, Polymarket) vs options, vol models and the other venue

Paper research only, nothing traded. Question (Joaquin, 2026-12-07, idea 4 of the "untried ideas" list): are
Kalshi / Polymarket contracts on markets and the economy (S&P 500 and Nasdaq-100 ranges, Fed decisions, CPI, jobs,
rates/FX/oil, crypto prices) mispriced against what options, base rates or the other venue imply, after fees?

**Verdict: no tradeable edge.** Prices are well calibrated once you use prices you could really have traded at.
Takers lose on average after fees in every group. Nothing passes Holm in both the in-sample period and the 2025
holdout. The one thing that looks like free money, small price gaps between Kalshi and Polymarket on the same Fed
decision, is 1 to 3 cents. It is measured on trade prices, not on order books, and it needs accounts on both venues.

## Data

| What | Source | Span |
|---|---|---|
| Every public Kalshi trade + market results | Hugging Face `TrevorJS/kalshi-trades` (CC-BY-4.0) | 2021-06 .. 2026-01 |
| of which market-related series | 38 series, 3.48M markets, 14.4M trades, 2.06B contracts | |
| Polymarket on-chain fills | Hugging Face `SII-WANGZJ/Polymarket_data` `quant.parquet` (read by HTTP range, `poly_extract.py`) | 2022-11 .. 2026-10-04 |
| of which finance/economics | 2,198 closed markets (volume >= $10k), 7.8M fills | |
| SPY / QQQ 1-minute | release `exp7-data` (Tiingo) | 2019 .. 2026 |
| VIX, VXN, S&P 500, Nasdaq-100 closes | FRED, fetched in Actions (`prediction-markets.yml`), release `prediction-markets-data` | |

Not available: **fed funds futures history.** Yahoo keeps only 4 of the 72 monthly ZQ contracts for 2021-26, and CME
FedWatch history is paid. So the Fed contracts are checked against their own outcomes and against Polymarket.
Polymarket's own API answered 406 to the GitHub runner, so the Polymarket part uses the public on-chain archive.

Groups: `index` (INX*, NASDAQ100*), `fed` (FED, FEDDECISION), `macro` (CPI*, PAYROLLS, U3, GDP, PCE, jobless
claims), `rates_fx_oil_gas` (10y note, EUR/USD, USD/JPY, WTI, gas), `crypto` (BTC/ETH daily and range).
Kalshi taker fee is 0.07 x P x (1-P) per contract. The S&P/Nasdaq series use 0.035, and 0.07 is run as a check.
Polymarket charged no fee on these markets. In-sample is before 2025-01-01. The holdout runs from 2025-01-01 to the
end of the data.

## Results

### 1. Who wins on Kalshi (`calib.py`, `results/taker_by_price.csv`, `taker_totals.csv`)

Taker return per dollar over all trades (gross / after fees):

| group | contracts | taker gross | taker net |
|---|---|---|---|
| S&P / Nasdaq | 480M | +0.5% | -0.5% |
| Fed | 314M | -4.9% | -6.4% |
| macro | 73M | -1.7% | -3.7% |
| rates / FX / oil / gas | 83M | -2.5% | -3.8% |
| crypto | 1,108M | -1.3% | -3.4% |

There is a strong longshot bias. Fed contracts bought at 1-5c (123M contracts) won 0.0% of the time. Macro contracts
at 1-5c won 0.7% against the 3.8% paid. But fading them means paying 95-99c to make 1-4c, so the edge is small. The
S&P/Nasdaq contracts are the fairest market of the five.

### 2. Calibration at fixed horizons (`results/calibration.csv`, `reliability.csv`)

We took the last trade price 1 day, 4 hours, 1 hour and 15 minutes before close, keeping only prices that were
fresh. We then fitted a logit slope of the outcome on the price's log-odds (slope 1 = calibrated, clustered by day).
S&P/Nasdaq: slope 0.99-1.06, not different from 1. Crypto: 1.08-1.20, so prices are a little too timid near the
close. Macro and rates/FX are noisy, with few events. Fed: almost perfectly separated a day out.

### 3. Fee-aware rules (`rules.py`, `results/rules_next_slip0.0.csv`)

The rules buy every contract priced at or below 5/10/20c on the other side, buy every favourite at or above
80/90/95c, or buy all YES or all NO. Each runs for each group at each horizon.
- **Naive version** (buy at the last trade price plus 1c): 3 of 155 rules "pass" (crypto 15m/1h longshot fades and
  macro 15m). Those are **stale-price artefacts**. The last trade can be up to an hour old, and the market has already
  moved.
- **Honest version**, which pays the next real taker price on our side after the signal: **0 of 122 pass**. Those
  three rules go to about zero.

### 4. S&P 500 / Nasdaq-100 vs an options-implied model (`index_model.py`, `index_combo.py`)

The model prices each contract with a lognormal using index = SPY (QQQ) x the prior-day index/ETF ratio (ex-dividend
days dropped). It uses sigma = k x VIX (VXN) scaled to the minutes left. The fitted k is 0.66 (SPX) and 0.63 (NDX):
intraday moves are about two thirds of what VIX implies (the variance premium).
- On its own the model is slightly worse than Kalshi (Brier 0.157 vs 0.155 at 15m in the holdout). In a joint logit it
  adds some information (t 3.2-4.7 at 15m and 4h).
- Trading the gap at the next real taker price loses in every holdout cell. With fees 0.035 or 0.07 and margins of
  2/5/10c, the return runs from -3% to -16% per dollar. The only cells significant after Holm are significantly
  **negative**.
- Blending Kalshi with the model (weights fitted before 2025) and trading the holdout: 15m and 4h lose (-5% to -14%);
  1h +1.5% to +5%, t < 1.

### 5. Fed decisions, one row per meeting (`fed.py`, `results/fed_meetings.csv`)

Buying Kalshi's favourite outcome at the price takers actually paid:

| entry | meetings | avg price | favourite won | return per $ | p (binomial) |
|---|---|---|---|---|---|
| 30 days before | 20 | 0.85 | 95% | +10.8% | 0.18 |
| 7 days before | 21 | 0.94 | 95% | +1.1% | 0.62 |
| 1 day before | 21 | 0.96 | 100% | +4.2% | 0.40 |

Favourites do slightly better than their price, which is the same longshot bias. But it is 20 meetings and one miss
(September 2024, when 50bp came instead of 25bp) erases a year of it. Polymarket shows the same thing (Fed favourites
at 90c+ a week out earned +2.7%). That is only 29 contracts over about 8 meeting days, so the t of 7 is not
believable.

### 6. Polymarket finance markets (`poly.py`, `results/poly_calibration.csv`, `poly_rules.csv`)

Polymarket's finance markets are as well calibrated as Kalshi's. Longshots at 10c or less won about as often as their
price (1-5%), and favourites at 90c or more mostly won 95-100%. **0 of 58 rules pass.** Most of Polymarket's finance volume
is from 2025-26, so the in-sample period is thin.

### 7. Kalshi vs Polymarket on the same Fed meeting (`results/fed_cross_venue_*.csv`)

There are 12 meetings with hourly volume-weighted prices on both venues (2024-06 .. 2025-10), giving about 7,700
hours (20,000 hour-outcomes).
- The mean gap is 1.5c (95th percentile 2-8c). Neither venue leads. Buying the cheaper venue's YES when the gap is
  over 3c returned -23%, and the Brier scores are the same (0.042 vs 0.040 a week out).
- **Locked-in cross-venue pairs** buy YES on the cheaper venue and NO on the dearer one. With 1c of slippage per leg
  plus the Kalshi fee, 12% of hour-outcomes show +1.6c per $1 pair. With 2c per leg, it is 2.4% of hour-outcomes at
  +3.3c, about 36 days before the meeting (~33%/yr on the cash tied up, on tiny size). This is measured on trades,
  not quotes, so the depth is unknown. It also needs the two venues' rules to settle the same way, plus funded
  accounts on both. Kalshi is generally limited to US residents, and Polymarket blocks some regions. It is a small
  arbitrage, not a forecasting edge.

## Caveats

Kalshi trade prices are a mix of bid and ask fills, and there is no order-book history. The "next taker price"
execution in parts 3-4 is the honest fix for that, but it is not a quote either. For Polymarket the end date is the
listed one, and some macro markets resolve after it. Fed outcomes are few (about 8 meetings a year). The Sharma ch.
9 rule (use realistic costs) is why every rule pays the fee and the real next price. The Coqueret & Guida ch. 10/12
rule (walk-forward, no tuning on the test period) is why k and the blend weights are frozen before 2025.

## Re-run

```
# Kalshi: download TrevorJS/kalshi-trades markets-*.parquet + trades-*.parquet to $DATA, then
python kalshi_extract.py $DATA $PM_WORK
python calib.py; python rules.py; EXEC=last python rules.py      # honest and naive execution
python index_model.py; python index_combo.py                     # needs release exp7-data + prediction-markets-data
python fed.py
python poly_extract.py $POLY $PM_WORK/poly_trades.parquet         # $POLY holds SII-WANGZJ markets.parquet
python poly.py
```

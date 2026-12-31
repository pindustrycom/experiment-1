# Vol signals on S&P 500 stocks (free data, 2019-10 to 2023-07)

Joaquin asked (2026-12-29) whether the volatility work from the BTC study, plus the reference book's factor rules, can be
used to measure stocks, using free data only.

    python build.py data_IV_USA.csv PIT_DIR OUT_DIR    # panel: one row per S&P 500 member per month-end
    python study.py OUT_DIR                            # forecasts + factor tests -> results/results.json

Data (both free, both downloadable from this sandbox):
- Options: [gauss314/options-IV-SP500](https://huggingface.co/datasets/gauss314/options-IV-SP500) (523 MB CSV): daily,
  2019-10-14 to 2023-07-28, ~3,900 US stocks, ATM IV plus six moneyness buckets, historical vol, option volume / OI.
- Universe and prices: point-in-time S&P 500 from github.com/Johnbrick123/sp500-data (as in PR #38), so each month uses
  the index as it was, including names that later left. 46 month-ends, 565 members, 95% of member-months matched to
  IV (renamed tickers mapped back, e.g. META -> FB; BRK-B, BF-B, NVR and a few others are missing).

## Part A: measuring vol, stock by stock

Target: next month's realized variance (log). Pooled regressions refitted every month on an expanding window, scored out
of sample on the last 34 months (16,246 stock-months). R^2 is against last month's realized vol as the naive forecast.

| forecast | R^2 vs last-month RV | cross-sectional rank corr |
|---|---|---|
| last month's RV (naive) | 0 | 0.60 |
| HAR on daily returns (our model type) | 0.13 | 0.57 |
| ATM implied vol, raw | 0.32 | 0.74 |
| ATM implied vol, bias-fitted | **0.40** | **0.74** |
| HAR + implied vol | 0.30 | 0.69 |

For stocks the options market already measures vol better than our return-based model, and adding HAR to IV makes it
slightly worse out of sample (t -2.3). Unlike BTC, there is no forecasting edge to sell here: IV is the best estimate.

## Part B: vol as a stock factor (Sharma rules)

Monthly, rank members (missing -> 50, re-rank), long top 5% / short bottom 5% equal weight, 5 bp per side on turnover,
beta-neutral variant with 3-year betas, Holm over 8 tests. Signs fixed beforehand from the literature.

| signal (literature) | long-short %/month | t | Holm p | top 5% vs EW members %/month |
|---|---|---|---|---|
| IV minus historical vol, short rich IV (Bali-Hovakimian) | -0.55 | -1.0 | 1.00 | -0.27 |
| IV minus our HAR forecast | -0.52 | -0.8 | 1.00 | -0.32 |
| smirk slope, short steep (Xing-Zhang-Zhao) | -0.72 | -2.9 | 0.03 | -0.46 |
| smile curvature | +0.73 | +1.0 | 1.00 | +0.45 |
| IV change, short rising IV (An et al.) | -0.43 | -0.8 | 1.00 | -0.44 |
| low IV (low-vol anomaly) | -1.78 | -1.4 | 0.99 | -0.48 |
| put/call volume | +0.31 | +0.8 | 1.00 | +0.11 |
| walk-forward combo (ch.5 weights) | -0.98 | -1.9 | 0.39 | -0.59 |

Equal-weight members: +1.05%/month (+10.7%/yr).

Nothing works as published. The only "significant" row, smirk slope, has the opposite sign to the paper, a rank IC of
0.00, and fades with wider tails (t -1.9 at 10%, -0.5 at 20%), so it is a tail artefact, not a factor. The dataset also
doesn't say whether its moneyness buckets are call or put moneyness (call moneyness assumed; if it is put moneyness the
sign flips), so it can't be read either way without our own chains. Most signs came out reversed because in 2020-23 the
highest-IV, beaten-down names bounced (top-IV 5% averaged +2%/month even in 2022).

Limits: 46 months only, one unusual stretch (Covid crash, meme rally, 2022 bear); ITM/OTM buckets undocumented; delisting
returns missing after a name leaves the index.

## What would extend it for free
- 2023-07 to now: ThetaData free tier (EOD option quotes from 2023-06, no IV: compute it ourselves; needs a free account).
- Live: our options-data collector (IV30, 25-delta skew, put/call for every S&P 500 stock) has been blocked by Cboe on
  GitHub runners since 2026-11-19 and needs a new source.

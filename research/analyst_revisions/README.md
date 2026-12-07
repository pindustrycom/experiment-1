# Analyst revision momentum (research only, paper only)

Question: does buying the S&P 500 stocks whose analyst views are being raised beat SPY after costs?

**Verdict: no edge.** None of the 12 primary tests passes Holm (best Holm p 0.78). The best single signal, distance to
the analysts' price target, ran +18.6%/yr vs SPY +14.2% (2012-02 to 2026-11), but its alpha vs SPY is t 1.4, it carries
beta 1.15, it lost to SPY in 2024 and 2025, and its edge over the equal-weight index (t 3.0) still misses the
project-wide bar (t 3.8 for ~300 strategies tried). Rating changes and target revisions alone have no signal at all.

## Data, and what limits the test
* True EPS-estimate revision history (I/B/E/S, Zacks, FactSet) is not free. Finnhub's free key returns 403 for
  eps-estimate, upgrade-downgrade and price-target; its recommendation trend only goes back to 2021-11.
* Used instead (fetched by `.github/workflows/analyst-revisions.yml`, Yahoo is blocked from the sandbox):
  Yahoo broker action history (205k actions 2012-2026, date, firm, up/down/init/main, prior and new price target)
  and Yahoo earnings dates (56k reports, consensus EPS just before the report vs reported EPS).
* Universe: point-in-time S&P 500 (Johnbrick123/sp500-data), prices of removed firms included, delisted -> cash.
* Coverage is thin early: about 50-65% of members have a broker action in the last 3 months in 2012-2017 and
  95%+ since 2023. Yahoo keeps little history for firms that left the index, so the early years mostly test survivors.
  That flatters the signal if anything.

## Method (Sharma, The Quantamental Revolution, ch.3 ESB 7 ARS and ESB 8 ART)
Monthly, at each month-end close, from events dated strictly before that day:
`netrev` (ups - downs)/(actions+1) over 3 months; `ptrev` mean log(new/prior target) over 3 months; `tgtdist` median of
each broker's latest target / close - 1 (names that split in the window skipped); `sue` latest earnings surprise / std of
the last 8 (report in the last 95 days, after-close reports dated next day); `art` mean rank of the first three; `all`
mean rank of art and sue (missing -> 0.5, re-rank). Long the top 10% equal weight; long-short top minus bottom 10%.
Costs 5 bp per side of turnover. Newey-West t (3 lags), Holm over 6 signals x (alpha vs SPY, long-short).

## Results (2012-02 to 2026-11, 179 months, after costs)
| signal | top 10% /yr | alpha vs SPY (t) | alpha vs EW (t) | long-short /yr (t) | rank IC (t) | Holm |
|---|---|---|---|---|---|---|
| netrev | 12.0% | -1.9% (-0.9) | -0.7% (-0.7) | -1.7% (-0.9) | 0.001 (0.1) | 1.0 |
| ptrev | 15.8% | +1.2% (0.5) | +3.6% (1.8) | +1.4% (0.5) | -0.006 (-0.5) | 1.0 |
| tgtdist | 18.6% | +2.2% (1.4) | +5.1% (3.0) | +5.3% (1.8) | 0.022 (2.3) | 0.78 |
| sue | 14.1% | -0.8% (-0.5) | +1.6% (1.3) | +0.1% (0.1) | 0.017 (2.6) | 1.0 |
| art | 15.8% | +0.3% (0.2) | +2.9% (1.9) | +2.6% (1.1) | 0.003 (0.4) | 1.0 |
| all | 14.6% | -0.7% (-0.5) | +2.1% (1.5) | +3.4% (1.6) | 0.011 (1.6) | 1.0 |

SPY +14.2%/yr, equal-weight members +12.7%/yr. Since 2023 every long book trails SPY (all: alpha -7.4%/yr, t -2.1).
The 2019-2022 stretch is the only good one (art long-short +10.9%/yr, t 2.2). Full tables: `results/table.csv`,
`results/results.json`, monthly returns `results/monthly.csv`, coverage `results/coverage_by_year.csv`.

Run: `python backtest.py /path/to/sp500-data` (folder with membership_intervals.parquet and prices.parquet).

# Short squeeze, short interest and borrow fees (2026-12-07)

**Question.** Do heavily shorted stocks that start rising squeeze higher (a long "squeeze" pot)? And is the classic
result, that heavily shorted stocks do worse, usable by us? Idea 5 of the 2026-12-07 new-ideas list.

**Verdict: no.** 40 tests, none positive after Holm. Every "high short interest + rising price" squeeze book lost to SPY,
before and after costs, in the S&P 500 and in the broad market. The shorts were mostly right: stocks with heavy
short volume or big fails-to-deliver kept falling (broad market, gross -4 to -26%/yr vs SPY, Holm p < 0.001), but
that is a short-side signal and a long-only "avoid them" filter adds nothing measurable in the S&P 500. Not adopted, no pot.

## Data (all free; fetched on GitHub Actions, release `squeeze-data`)

| Source | What | Span |
|---|---|---|
| FINRA bi-monthly short interest (cdn.finra.org `shrtYYYYMMDD.csv` + public Query API) | short interest, ADV, days to cover, all listed names | 2017-12 to 2026-11 (CDN keeps ~9 years) |
| FINRA Reg SHO daily short volume (`CNMSshvol`) | off-exchange short volume / volume | 2018-08 to 2026-12 |
| SEC fails-to-deliver | fails per settlement day | 2019-05 to 2026 |
| IBKR short-stock file (`ftp2.interactivebrokers.com`, user `shortstock`) | borrow fee, shares available, **today only** | 2026-12-07 snapshot |
| iBorrowDesk | borrow fee history | ~1 year per ticker and throttled (18 tickers in 25 min): **not usable** |
| Point-in-time S&P 500 (Johnbrick123/sp500-data, dead names kept) | prices | 2017-2026 |
| yfinance | broad-market prices (survivors only), SPY | 2017-2026 |

## Method (Sharma ch.3 as-was universe, ch.9 costs)

- Timing: FINRA publishes about 7 business days after settlement, so books form at the close of the 8th trading day
  after settlement and hold to the next one (~half a month). Short volume and fails books are weekly; fails are only
  used 15 trading days after their half-month ends (SEC posting lag).
- Universes: point-in-time S&P 500 (5 bp a side), and ~1,800 US common stocks with $2M+ daily dollar volume and a
  real (not split-adjusted) price of $5+ (25 bp a side). Funds, ETFs, SPACs, preferreds removed by name.
- Days to cover = short interest / average volume. FINRA floors its own figure at 1.0, so the raw ratio is ranked; in the
  broad market volume is ~6 months so a one-off volume spike doesn't look like "no shorts".
- Squeeze long = top-decile days to cover AND top-tercile 20-day return. Strict = top 5% and +25% in 20 days.
  Short covering = top decile, short interest falling, price up. Same "high signal + rising price" for short volume and fails.
- Long-short books charge both legs' costs and the short leg's borrow (IBKR fee today: top-decile mean 2.2%/yr).
- Newey-West t (2 lags), Holm across all 40 tests. Files: `results/all_tests.csv`.

## Results (annual excess return, net of costs; gross in brackets)

| Book | S&P 500 | Broad market |
|---|---|---|
| Squeeze long vs SPY | -4.7% (-3.1%), t -1.1 | -13.4% (-5.7%), t -2.4 |
| Strict squeeze (top 5%, +25% in 20d) vs SPY | - | -44.8% (-34.3%), t -2.6 |
| Short covering vs SPY | -5.3% (-3.2%), t -1.0 | -26.0% (-15.4%), t -3.7 |
| Most shorted decile vs SPY | -3.9% (-3.2%), t -1.2 | -8.4% (-4.3%), t -1.7 |
| S&P 500 without the most shorted decile vs all | +0.07%, t 0.4 | -0.3%, t -1.1 |
| High short-volume squeeze vs SPY (weekly) | -11.1% (-7.4%), t -2.6 | -27.9% (-8.8%), t -5.5 |
| High fails + rising vs SPY (weekly) | -11.6% (-8.6%), t -2.7 | -48.4% (-34.5%), t -5.9 |
| High fails long vs SPY | -5.0% (-3.1%) | -34.9% (-26.0%), t -5.3 |
| Least minus most shorted (long-short) | +2.5% (+4.8%), t 0.6 | -19.8% (-9.2%), t -4.2 |

- The broad least-minus-most-shorted result runs the "wrong" way because the least-shorted small caps are mostly
  the ones you *can't* short: in today's IBKR file 54% of the lowest days-to-cover decile cost 10%+/yr to borrow
  (median fee 12%) vs 4-5% of every other decile (median 0.4-0.5%). Short interest is low because borrow is scarce,
  and those overpriced names fall (Miller / D'Avolio). This is the "high borrow cost" half of the idea: real, but
  only on the short side, and with no free fee history we can't test it as a strategy.
- The broad universe has survivorship bias (yfinance drops delisted names). It flatters the long books, so the
  squeeze losses are if anything understated.
- Sharma's SIRF factor (ch.3, low short interest beats high) is weak in large caps here (+2.5%/yr, t 0.6) and he
  notes in ch.8 that it mean-reverts rather than persists.

## Possible follow-up (not built)

A daily job saving the IBKR short-stock file (one 2 MB file a day, free) would build our own borrow fee history
and make a proper "hard to borrow" test possible in about a year.

Scripts: `fetch.py` (data, runs in `.github/workflows/short-squeeze.yml`), `si_study.py`, `daily_study.py`,
`borrow_snapshot.py`, `summarize.py`, shared code in `common.py`. Run with `SQ_DATA=<dir with the release assets>`.

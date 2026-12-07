# Lazy prices: do companies whose 10-K / 10-Q text changes a lot do worse afterwards?

Joaquin, 2026-12-07 (idea 1 of the "things we haven't tried" list). Paper research only: no live pot.

**Verdict: no usable edge.** The effect points the right way (companies that keep their filings the same beat the ones
that rewrite them) and it was real in 2005-2015, but since 2016 it is zero, and over the whole period no measure passes
Holm (best adjusted p 0.76). Holding the "non-changers" earned 13% a year in 2016-2026 against SPY's 14.9%.

## The claim

Cohen, Malloy and Nguyen, "Lazy Prices" (Journal of Finance 2020; working paper from 2016): when a company's annual or
quarterly report differs a lot from the same report a year earlier, bad news tends to follow, and investors are slow to
read it. In 1995-2014 buying the firms with the most similar filings and shorting those with the most changed ones earned
about 30-60 bp a month, mostly from the shorts, and the Risk Factors section mattered most.

## What we did

- **Data** (`collect/`, workflow `lazy-prices.yml`; sec.gov is blocked from the research container, so it runs in
  Actions): every 10-K and 10-Q filed by S&P 500 members since 2004, point-in-time membership (sp500-data). 40,974
  filings of 795 companies, 40,480 with a filing a year earlier to compare to. 814 of 992 index labels were matched to an
  SEC CIK; 178 former members (bought out or failed) were not, which slightly flatters every book.
- **Measures**: cosine and Jaccard similarity of words, sentence overlap (close to the paper's edit measure), share of
  new sentences, and cosine / sentence overlap of Item 1A Risk Factors. Tables and XBRL headers removed.
- **Backtest** (`backtest.py`, Sharma's conventions): score usable 2 trading days after the filing, ranked against the
  same form's filings of the previous year (no look-ahead), monthly quintiles of index members that filed in the last
  95 days (~80 stocks per quintile), equal weight, 5 bp per side, 2005-01 to 2026-11. Fama-MacBeth slope with
  momentum, 1-month reversal, volatility, beta and size controls. Holm over the 6 measures x 2 tests.

## Results (long non-changers minus short changers, after costs)

| Measure | L/S %/month all | t | alpha vs SPY t | FM t | 2005-15 L/S t | 2016-26 L/S t | Holm p |
|---|---|---|---|---|---|---|---|
| Word cosine (paper's main) | +0.07 | 0.8 | 1.3 | 1.0 | 0.8 | 0.4 | 1.00 |
| Word Jaccard | +0.09 | 0.9 | 1.5 | 1.6 | 0.7 | 0.5 | 0.96 |
| Sentence overlap | +0.14 | 1.5 | 1.8 | 1.7 | **2.3** (alpha t 3.3) | 0.2 | 0.82 |
| New sentences share | +0.11 | 1.0 | 1.5 | 1.8 | 1.7 (alpha t 2.6) | 0.0 | 0.81 |
| Risk Factors cosine | +0.13 | 1.1 | 1.3 | 1.1 | 0.9 | 0.5 | 1.00 |
| Risk Factors sentences | +0.10 | 1.0 | 1.2 | 1.9 | 1.4 | 0.2 | 0.76 |

Long-only, 2016-2026 (what we could actually hold): non-changers (sentence overlap) +13.0%/yr net, all filers +13.0%,
equal weight minus the changers +13.1%, SPY +14.9%. In 2005-2015 the same non-changer book did +10.0% vs SPY +6.7%.

Event study: 6 months after the filing, the most-similar decile beat the most-changed decile by 1.0 point (t 1.5,
yearly means); 3 months, 0.4 point (t 1.1).

## Why it faded

The paper circulated from 2016 and the signal is cheap to compute, so it got traded (Sharma ch. 8.7, publication
decay). The S&P 500 is also the hardest place for it: the paper found the effect strongest in smaller, less-followed
stocks, and large caps' filings are read by machines within minutes. The pre-2016 result (sentence overlap alpha t 3.3)
is the paper's in-sample period and does not survive the multiple-test correction on the full sample.

Files: `results/results.json` (all numbers), `results/monthly_books.csv` (monthly quintile returns per measure),
`data/similarity.csv.gz` (one row per filing, scores only).

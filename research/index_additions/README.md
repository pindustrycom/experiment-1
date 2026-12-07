# S&P 500 index additions and deletions (2026-12-07)

Research only, paper only. Nothing is traded.

Idea 3 from the "things we haven't tried" list: when S&P announces that a stock will join (or leave) the S&P 500,
index funds must buy (or sell) it at the close before the change takes effect. Can we trade between the announcement
and that date, or fade the move afterwards, net of costs, and beat SPY?

## Verdict

**No usable edge today.** The classic index effect was real in 2000-09 and is gone since about 2010:

* **The whole effect is now the overnight jump.** Added stocks rise **+4.3% vs SPY between the announcement (after
  the close) and the next open** (2022-26, 81 additions, 89% up). Nobody outside S&P can buy before that, so it
  can't be captured.
* **Buying after the announcement and selling to the index funds:** +2.7% per trade in 2000-09 (t 5.1, passes Holm),
  **-0.5% in 2010-21, +0.9% in 2022-26 (t 0.2), +0.6% in 2024-26**. As a pot that sits in SPY between events,
  2022-26 makes 10.7%/yr vs SPY 10.9%, and 2024-26 8.5% vs 17.7%.
* **Shorting added stocks after they join (the reversal):** passes Holm only in 2000-09 (5 days, +1.3%). Since 2010
  it is noise, and the short pot loses badly in rallies (PLTR, APP, etc.: -68% drawdown 2022-26).
* **Buying deleted stocks after they leave (the bounce):** nothing in any period (20 days 2022-26: -6.7%, wrong sign).
* **The one lead: shorting deleted stocks from the announcement to the deletion date.** 2022-26: 67 deletions,
  median +1.8% per trade vs SPY after 10 bp, 66% winners, Wilcoxon p 0.015, but the t-test fails Holm (p 0.09, Holm
  1.0) and the mean is inflated by First Republic (-90% in that window). Without it: mean +1.6%, t 2.1, p 0.044,
  still far from Holm with 28 tests. Only deletions that keep trading (moved to MidCap): median +1.8%, p 0.18.
  We can't check it before 2022 (no announcement dates), so it stays a lead, not a pot.

Nothing passes Holm in 2010-26. This matches the published work: Greenwood & Sammon, "The Disappearing Index Effect"
(NBER w30748), find the S&P 500 addition return fell from ~7% in the 1990s to under 1% by the 2010s, because S&P now
pre-announces, more stocks are already owned by other index funds, and arbitrage capital front-runs the event.

**Russell reconstitution was not tested:** there is no free point-in-time Russell membership list (FTSE Russell sells
it), and reconstructing the 1000/2000 cut-off needs shares outstanding we don't have.

## Data

* Effective dates: point-in-time S&P 500 membership, github.com/Johnbrick123/sp500-data (release "data",
  `membership_intervals.parquet`, same source as PR #38). 2000-2026: 634 additions, 631 deletions.
* Prices: same data set, split+dividend adjusted open/close; it has prices before a stock joins and after a
  discretionary deletion.
* Announcement dates 2022-01 .. 2026-10: S&P DJI press releases, as parsed by
  github.com/dao528/Dream-Team-Final-Project (`data/clean/spdji_sp500_actions.csv`, release time in ET). 83 additions
  and 81 deletions matched.
* Announcement dates before 2022 (additions only): volume detector. S&P announces after the close, so the next
  session trades far above normal volume; the detector takes the highest abnormal-volume session in the 15 sessions
  before the funds trade. On 2022+ it finds the exact day for 58% of additions (`results/detector_accuracy.txt`).
  Trades on detected dates enter at the spike session's **close**. When it picks a day before the real announcement
  the trade catches part of the jump, so the **2000-21 run-up numbers are flattered**; the 2010-21 result is
  negative anyway.
* S&P DJI's own press site (press.spglobal.com) answers 403 to cloud machines and GitHub runners, so the older
  releases could not be read.

## Method

Timing (no look-ahead): announcement after the close of day A, first trade at the open of A+1. Index funds trade at
the close of E-1 (E = first day in or out of the index). Returns are market-adjusted (stock minus SPY over the same
window). Costs: 10 bp round trip (Sharma ch.4: ~5 bp a side for S&P 500 names); a 30 bp stress column is in
`results/tests.csv`. Shorts pay no borrow fee (flatters the short legs a little).

| Trade | Window |
|---|---|
| add_jump | close A -> open A+1 (not tradeable) |
| add_runup | long open A+1 -> close E-1 |
| add_fade5 / add_fade20 | short close E-1 -> 5 / 20 sessions later |
| drop_rundown | short open A+1 -> close E-1 |
| drop_bounce5 / drop_bounce20 | long close E-1 -> 5 / 20 sessions later |

Inference (Sharma ch.3-4 conventions): events with the same effective date move together, so they are averaged into
one cluster before a t-test across clusters; Wilcoxon signed-rank as a check on outliers; Holm across every trade x
period (2000-09, 2010-21, 2022-26, 2024-26). Pots: in SPY except while event trades are open, then equal weight in
them; CAGR, Sharpe and alpha t vs SPY by period.

## Results (net of 10 bp, market-adjusted, per trade)

| Trade | 2000-09 | 2010-21 | 2022-26 | 2024-26 |
|---|---|---|---|---|
| add_jump (not tradeable) | | | +4.27% (t 8.3) | +4.87% (t 7.5) |
| add_runup | **+2.72% (Holm 0.000)** | -0.52% | +0.90% (t 0.2) | +0.61% |
| add_fade5 | **+1.33% (Holm 0.015)** | +0.57% | +0.20% | -0.31% |
| add_fade20 | +2.07% (Holm 0.16) | +0.29% | +1.36% | +1.29% |
| drop_rundown | no dates | no dates | +2.86% (median +1.80, Holm 1.0) | +1.98% (Holm 0.94) |
| drop_bounce5 | -1.05% | +0.01% | -0.37% | +0.27% |
| drop_bounce20 | +11.3% (outliers) | +0.94% | -6.70% | +0.87% |

Pots vs SPY (CAGR): add_runup 2022-26 10.7% vs 10.9%, 2024-26 8.5% vs 17.7%. drop_rundown 2022-26 46% vs 10.9% looks
great but is First Republic plus being short in the 2022 bear market (27.7% without FRC, alpha t 1.9); 2024-26 21.2%
vs 17.7%, alpha t 0.7.

## Files

* `events.py` builds `results/events.csv` (every add/drop with effective date, true and detected announcement date).
* `study.py` builds `results/trades.csv`, `results/tests.csv`, `results/pots.csv`, `results/summary.json`.

```
python events.py SP500_DIR spdji_sp500_actions.csv results/events.csv
python study.py SP500_DIR results/events.csv results
```

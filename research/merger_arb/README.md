# Merger arbitrage (2026-12-07)

Research only, paper only. Nothing is traded.

Idea: after a takeover is announced, the target trades a little below the deal price. Buy it (and short the acquirer
when the target is paid in the acquirer's shares), wait for the deal to close and collect the gap. The return should
come from deal risk, not from guessing market direction. Sharma (ch.10, citing Mitchell and Pulvino 2001) says the
strategy pays like selling index puts: steady small gains, big losses in crashes, and that it "has had its challenges
of late".

## Verdict

Merger arbitrage is real but small. It earns about T-bills plus 1 to 2.5 points a year with low volatility, and it does
not come close to holding SPY. Nothing passes once the luck from a few stock deals is taken out. Not adopted.

## 1. Real merger arbitrage funds and ETFs (net of their fees and trading)

Yahoo adjusted closes, monthly, `funds.py`. T-bills = 13-week rate.

| Fund | Since | Return/yr | SPY/yr | T-bills/yr | Vol | Sharpe | SPY Sharpe | Max DD | Alpha/yr (t) | Beta up / down |
|---|---|---|---|---|---|---|---|---|---|---|
| MERFX The Merger Fund | 1993 | 5.1% | 10.6% | 2.5% | 3.9% | 0.66 | 0.59 | -14% | +1.5% (2.1) | 0.08 / 0.19 |
| ARBFX The Arbitrage Fund | 2000 | 3.6% | 8.3% | 1.9% | 7.7% | 0.25 | 0.48 | -19% | +0.8% (0.7) | 0.13 / 0.19 |
| MNA IQ Merger Arb ETF | 2009 | 2.7% | 13.7% | 1.5% | 4.7% | 0.26 | 0.87 | -10% | -0.5% (-0.4) | 0.09 / 0.28 |
| MRGR ProShares Merger ETF | 2013 | 2.2% | 14.3% | 1.8% | 3.8% | 0.12 | 0.89 | -7% | -0.2% (-0.2) | 0.02 / 0.14 |
| ARB AltShares Merger Arb ETF | 2020 | 4.5% | 15.7% | 3.0% | 3.0% | 0.47 | 0.85 | -3% | +0.7% (0.7) | 0.12 / 0.06 |
| EVNT AltShares Event-Driven | 2021 | 5.3% | 12.0% | 3.8% | 7.0% | 0.24 | 0.58 | -12% | -0.9% (-0.4) | 0.34 / 0.44 |

- Only the oldest fund (MERFX, helped by the 1990s) beats T-bills after the Holm correction (p 0.004). Its alpha does
  not pass (Holm 0.28). The ETFs we could actually buy (MNA, MRGR, ARB) are T-bills plus 0 to 1.5 points.
- The short-put shape shows up in 5 of 6 funds: beta to SPY is 1.5 to 3x higher in down months than in up months.
  Worst months are crashes (March 2020 for MNA and MRGR).

## 2. Our own backtest on S&P 500 takeover targets, 2009-2026

`study.py`. Prices from the point-in-time S&P 500 set (sp500-data, dead companies included, so the last close before
delisting is the deal payout).

**Deals.** SEC filings 2009-2026 (`fetch.py`, `fetch2.py`, run in GitHub Actions, saved to the `merger-arb-data`
release): merger proxies, SC 14D9, SC 13E3 and 14C from EDGAR's form index, plus every 425, S-4 and SC TO-T naming
each company from EDGAR full-text search (gives the deal partner). An episode counts as a takeover when the target
side has a 5%+ abnormal jump (10%+ when there is only a merger proxy). That flags 218 episodes, but many are noise:
EDGAR headers do not say reliably who is buying and who is being bought, so acquirers with an unrelated jump get in.
The fix that can be traded without hindsight: a deal is **confirmed** when, over the 20 days after the jump, the
stock's volatility (or its residual after the acquirer, for stock deals) is at most half its pre-deal level, i.e. the
price is pinned to the offer. Confirmed: 60 deals (52 completed, 3 broken, 2 closed after 2 years, 3 pending; 28 cash,
32 stock). Recall check: we find 93 of the 136 acquisitions on Wikipedia's S&P 500 change list since 2010.

**Trades.** Buy at the close on day 21 after the announcement (when the deal is confirmed). Stock deals short the
acquirer with a hedge from the target's own recent moves (0.7 at first), borrow 0.5%/yr. Exit at delisting, after 2
years, or at the data end. Each deal gets 1/max(open deals, 10) of the pot, the rest earns T-bills. Costs 10 bp per
side per leg (Sharma ch.3: ~5 bp for S&P 500 names, doubled for deal-news days).

| Variant (2009-07 to 2026-12) | Return/yr | Vol | Sharpe | Max DD | Alpha/yr (t) | Beta | Holm p (alpha) |
|---|---|---|---|---|---|---|---|
| Hedged, 10 bp (main) | 2.9% | 2.1% | 0.69 | -3% | +1.0% (2.0) | 0.04 | 0.33 |
| Hedged, 25 bp | 2.8% | 2.1% | 0.62 | -3% | +0.8% (1.7) | 0.04 | 0.55 |
| Hedged, exit on -8% day | 2.4% | 1.6% | 0.59 | -2% | +0.6% (1.6) | 0.03 | 0.67 |
| Cash deals only | 2.4% | 1.6% | 0.63 | -2% | +0.6% (1.9) | 0.03 | 0.48 |
| Unhedged | 4.9% | 3.1% | 1.10 | -4% | +2.4% (3.1) | 0.08 | 0.02 |
| All money in open deals, hedged | 8.0% | 11.8% | 0.58 | -20% | +4.1% (1.6) | 0.21 | 0.65 |
| All money in open deals, unhedged | 15.6% | 14.4% | 0.98 | -22% | +9.2% (3.0) | 0.37 | 0.03 |
| No confirmation, buy day 1 (all 203 flagged) | 11.5% | 14.2% | 0.73 | -23% | +0.7% (0.3) | 0.74 | 1.0 |
| SPY | 14.5% | | 0.93 | | | | |
| T-bills | 1.5% | | | | | | |

Per deal (main variant): completed deals made a median +3.1% over a median 124 trading days (about 6%/yr while the
money is in a deal); the three broken ones made a median -11%. On average only 2.3 deals are open, so most of the pot
sits in T-bills.

**Why the unhedged versions look good, and why that is not an edge.** They keep the acquirer's stock exposure on the
32 stock deals, and 2009-2026 was a bull market. Five trades make most of it: KLAC (deal blocked, then the chip rally,
+61%), PBCT, MXIM and CXO (paid in shares during the 2020-21 rally, +33 to +55%), VMC (hostile bid failed, stock rose,
+47%). Taking out the top 3 trades drops alpha t to 2.3, the top 5 to 1.8 (Sharpe 0.77, below SPY's 0.93). That is
equity beta and luck, not spread capture. The project bar after ~300 strategies tried is t 3.8; none of these reach it.

## Limits

- S&P 500 targets only: large deals have the thinnest spreads. Small-cap deals pay more but cost more to trade; the
  funds in part 1 cover them and do not do better.
- 60 confirmed deals is a small sample. Deals that broke before any SEC filing are missed (flatters the result).
- Buying on day 21 instead of day 1 gives up the first part of the spread; day 1 needs a clean deal list we do not
  have for free (the unconfirmed day-1 list is mostly not deals: beta 0.74).
- Only paper. Real arbitrage also needs borrow for acquirer shorts, which can be expensive or unavailable.

## Files

- `fetch.py`, `fetch2.py`: data (GitHub Actions, workflow `merger-arb.yml`), `funds.py`: fund table, `study.py`: deals,
  backtest and tests. `ciks.csv`: ticker to SEC CIK for S&P 500 names, `need_cik.csv`: names without one.
- `results/`: `results.json` (all numbers, yearly returns, Holm table), `deals.csv` (all 218 flagged episodes with the
  confirmation flag), `trades.csv` (main variant).

Run: unpack both assets of the `merger-arb-data` release into DATA, build the sp500-data panel (adjusted closes from
2008) as PANEL.pkl, then `python study.py DATA PANEL.pkl membership_intervals.parquet ciks.csv OUT`.

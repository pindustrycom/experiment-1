# "Options flow shows where NQ drifts" reel (@bridgingcycles), tested

Joaquin shared an Instagram reel (2026-12-04, @bridgingcycles, "What made me profitable w/ options") and pasted its
pitch: read options flow (net call premium, delta, gamma, vanna, charm, big expirations) to know where NQ drifts.
No rule or return figure is given; the call to action is a comment-for-cheat-sheet funnel. We tested every claim that
our data can test, on QQQ (NQ proxy) and SPY, 2019-01..2026-10, Tiingo IEX 1-minute bars, 2 bp per round trip.

**Verdict: none of the claims shows up in the prices. 24 tests, nothing survives Holm (best adjusted p 0.86).
No rule beats holding QQQ (+20.9%/yr, Sharpe 0.91); every rule loses money after costs. Not worth a paper pot.**

| Claim in the reel | How we tested it | Result |
|---|---|---|
| **Charm**: hedges decay, so NQ "grinds one way into the close" | Last hour long every day; follow the day's direction (open->15:00, prev close->15:30) into the close; Gao et al. first-30-min -> last-30-min | No drift. Best: QQQ follow open->15:00 = +1.6 bp/day gross, t 1.4; 2023+ t 0.25. All negative after 2 bp. Last-30-min follow rules turn *negative* in 2023+ (QQQ t -1.9, SPY t -2.6). |
| **Gamma**: near big strikes on expiration day price "pins or snaps through" | Monthly opex Fridays (94) vs other Fridays (300): close distance to nearest $1 / $5 strike; change in distance 15:00->close; size of last-hour move | Faint pull toward $5 strikes in the last hour (QQQ p 0.036, SPY p 0.12; Holm 0.86). Close level itself not closer to strikes (QQQ p 0.65). No "snap": last-hour move on opex is *smaller* (27 vs 29 bp). Not tradeable with the ETF anyway (it is a short-butterfly trade). |
| **Big expirations release it all**, levels stop working | Absolute daily move in the 5 days after monthly opex vs other days | Same (QQQ 105 vs 106 bp, p 0.77; SPY 80 vs 80 bp). |
| **Vanna**: after vol is crushed, dealers buy back hedges, so dips get bought | Day after a 10% one-day drop in VXN (QQQ) / VIX (SPY): long open->close; buy a 0.5% dip at 11:00 and hold to close | Opposite sign: dips after a crush lose (QQQ -48 bp, n 30; SPY -37 bp, n 34) vs ~0 on other dip days. Open->close after a crush ~0 (t -0.5, 0.0). SPY 2023+ dip t 3.5 is on 14 trades and flips sign vs the full sample: noise. |
| **Net drift**: call premium piling in while price is flat -> go long | Needs historical signed options flow (premium by trade, aggressor side) | **Not testable with our data.** Our options collector (options-data release) only has aggregate put/call volume since 2026-10-24 (19 days). Literature: only non-public *opening-buy* volume predicts (Pan & Poteshman 2006); public put/call ratios add little. |

Full table: `results/tests.csv` (gross and net bp, Newey-West t, 2023+ t, alpha vs holding, raw and Holm p).
Pin/vanna details: `results/extra.json`.

Notes
- Holm family = all 24 tests (2 markets x 12). p-values test the pattern itself (gross of costs); money columns are net.
- Every rule trades once a day or less, so it is out of the market most of the time; the "alpha vs holding" column is
  negative for all of them (best QQQ -1.3%/yr).
- Sharma (The Quantamental Revolution, ch. 2) on data-mined anomalies: these are stories about mechanisms, not
  measured effects, and they fail the simplest price test. The one real mechanism here (pinning) is small and lives
  in options pricing, not in direction.
- Daily expirations (0DTE) on SPY/QQQ since 2022 make "expiration day" every day; the 2023+ columns check that era.

Run:

    python flow.py EXP7_DIR PRICES_DIR OUT_DIR
    # EXP7_DIR = exp7-data release (QQQ/, SPY/ 1-min CSVs); PRICES_DIR = papers-data release prices/ (QQQ, SPY, ^VIX, ^VXN)

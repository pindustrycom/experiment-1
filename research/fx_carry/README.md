# FX carry re-check (2026-12-07)

Kakushadze & Serur 8.2 passed the October 151-strategies test (PR #26: +6.7%/yr, Sharpe 1.05, 2019-2026) with
rates worked back from the CurrencyShares funds. Re-run here with BIS daily policy rates (known from the next session),
Yahoo G10 spot (most pairs from 2003), monthly rebalance, 3 bp a side plus 0.4%/yr on gross, and the same rule held
with the CurrencyShares ETFs (5 bp a side, 0.5%/yr borrow on shorts). Workflow: .github/workflows/fx-carry.yml.



## Verdict

No edge worth a pot. Over the whole history every version earns +0.6 to +1.7%/yr over cash with Sharpe 0.1-0.2 and
t 0.6-1.3 (the bar is t > 2), and loses 36-47% at its worst (2008, then the flat 2010s). The ETF version a small
account could hold earns nothing (-0.6%/yr). 2023-2026 is decent (+3 to +5%/yr, Sharpe ~0.7), which is why the
October test on 2019-2026 looked good: that window is the strategy's good stretch, not its typical one.

Today's book (Dec 2026, BIS): long GBP, AUD (and NOK in G10), short JPY, CHF (and SEK).

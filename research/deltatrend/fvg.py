"""Fair value gap continuation (the 'I Coded FVGs' / ICT PD-array idea) on 5-minute RTH bars.
Bullish FVG: low[t] > high[t-2] after a strong candle t-1. Entry: limit at the gap middle on a later bar
of the same day; stop: beyond the first candle of the 3-candle pattern (ICT convention); target: rr x risk; flat at close.
Bearish mirror. One trade at a time, first signal after 10:00. Cost 1.5 bp round trip.
"""
import numpy as np
import pandas as pd

COST = 1.5e-4


def to5(d):
    g = d.groupby(d.index.date)
    out = []
    for day, x in g:
        r = x.resample("5min").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
        out.append(r)
    return pd.concat(out)


def run(d5, rr=2.0, sides=(1, -1), start=600, max_trades=3, cost=COST):
    rows = []
    for day, x in d5.groupby(d5.index.date):
        o, h, l, c = (x[k].to_numpy() for k in ["open", "high", "low", "close"])
        m = x.index.hour * 60 + x.index.minute
        n = len(x); i = 2; trades = 0
        while i < n - 1 and trades < max_trades:
            if m[i] < start:
                i += 1; continue
            side = 1 if l[i] > h[i - 2] else -1 if h[i] < l[i - 2] else 0
            if side not in sides or side == 0:
                i += 1; continue
            top, bot = (l[i], h[i - 2]) if side == 1 else (l[i - 2], h[i])
            entry = (top + bot) / 2; stop = l[i - 2] if side == 1 else h[i - 2]   # beyond the first candle of the pattern
            risk = abs(entry - stop)
            if risk <= 0:
                i += 1; continue
            tgt = entry + side * rr * risk
            j = i + 1; filled = False
            while j < n:
                if (side == 1 and l[j] <= entry) or (side == -1 and h[j] >= entry):
                    filled = True; break
                if (side == 1 and h[j] >= tgt) or (side == -1 and l[j] <= tgt):
                    break   # ran away without retest
                j += 1
            if not filled:
                i = j + 1; continue
            k = j; ex = None
            # entry bar: if it also trades through the stop, count the stop
            while k < n:
                if (side == 1 and l[k] <= stop) or (side == -1 and h[k] >= stop):
                    ex = stop; break
                if k > j and ((side == 1 and h[k] >= tgt) or (side == -1 and l[k] <= tgt)):
                    ex = tgt; break
                k += 1
            if ex is None:
                ex = c[-1]; k = n - 1
            rows.append(dict(day=pd.Timestamp(day), side=side, R=side * (ex - entry) / risk,
                             ret=side * (ex / entry - 1) - cost))
            trades += 1; i = k + 1
    return pd.DataFrame(rows)

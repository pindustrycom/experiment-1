"""'The Quant Process Ep. 4' opening-range breakout, as described: opening range 09:30-10:00 NY, event = first
1-minute close outside the range, 1:1 triple barrier (here: stop at the far side of the range, target the same
distance), timeout at the close. Run on SPY / QQQ 1-min RTH bars (exp7-data, Tiingo IEX 2019-2026; ES/NQ stand-in)
and on the Dukascopy CFDs. Cost: 1.5 bp round trip (about 0.25 pt slip + commission on ES).
Also tests the two context features the video found significant: long vs short, and overnight gap size.
"""
import glob
import numpy as np
import pandas as pd

COST = 1.5e-4


def load_etf(sym, root):
    d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{root}/{sym}/*.csv"))])
    d["date"] = pd.to_datetime(d["date"], utc=True).dt.tz_convert("America/New_York")
    d = d.drop_duplicates("date").set_index("date").sort_index()
    d = d[(d.index.hour * 60 + d.index.minute >= 570) & (d.index.hour * 60 + d.index.minute < 960)]
    # IEX prints bars on some holidays/half days: keep days with a full session
    n = d.groupby(d.index.date).size()
    return d[pd.Index(d.index.date).isin(n[n >= 300].index)]


def run(d, or_end=600, rr=1.0, cost=COST, long_only=False, stop_mode="far"):
    """rr=None -> no target, hold to the close. stop_mode far = other side of range, mid = range middle."""
    out = []
    prev_close = None
    for day, g in d.groupby(d.index.date):
        m = g.index.hour * 60 + g.index.minute
        if prev_close is None or len(g) < 300:
            prev_close = g["close"].iloc[-1]; continue
        o = g[(m >= 570) & (m < or_end)]
        rest = g[m >= or_end]
        hi, lo = o["high"].max(), o["low"].min(); w = hi - lo
        gap = g["open"].iloc[0] / prev_close - 1
        prev_close = g["close"].iloc[-1]
        brk = rest[(rest["close"] > hi) | (rest["close"] < lo)]
        if w <= 0 or brk.empty:
            continue
        if long_only:
            brk = brk[brk["close"] > hi]
            if brk.empty:
                continue
        t0 = brk.index[0]; side = 1 if brk["close"].iloc[0] > hi else -1
        px = brk["close"].iloc[0]
        stop = (lo if side == 1 else hi) if stop_mode == "far" else (hi + lo) / 2
        risk = abs(px - stop); tgt = px + side * rr * risk if rr else (np.inf if side == 1 else -np.inf)
        after = rest[rest.index > t0]
        res, why = None, "time"
        for _, b in after.iterrows():
            if (side == 1 and b["low"] <= stop) or (side == -1 and b["high"] >= stop):
                res, why = stop, "stop"; break
            if (side == 1 and b["high"] >= tgt) or (side == -1 and b["low"] <= tgt):
                res, why = tgt, "target"; break
        if res is None:
            res = after["close"].iloc[-1] if len(after) else px
        ret = side * (res / px - 1) - cost
        out.append(dict(day=pd.Timestamp(day), side=side, R=side * (res - px) / risk, ret=ret, why=why, gap=gap,
                        or_w=w / px, mins=(t0 - o.index[0]).seconds // 60))
    return pd.DataFrame(out).set_index("day")

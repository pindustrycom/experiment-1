"""'RP Profits' 8AM ORB as published in DeltaTrend's free gist (gist.github.com/deltatrend/ec550d13...), rebuilt
in Python on 1-min Nasdaq-100 CFD bars (stand-in for NQ futures; same index points).

Gist defaults (restated): zone = 08:00-08:15 NY high/low, skip day if zone > 20 pts; direction = 09:30 1-min close
above zone high (long) / below zone low (short), else ATR(14) fallback later; limit entry at zone mid inside
09:00-11:00; stop = farthest of Asia (18:00-03:00) / London (03:30-11:30) highs/lows lying 5-10 pts from entry
(else 8 pts); target = 4R; one trade per day; flat at 16:15 NY; 2 NQ contracts, $50k, $1.40/contract/side.
Our cost add-on: 1 tick (0.25 pt) slippage on stop and time exits (limit entry/target fill at price).
Assumptions where the gist is silent: stop candidates must be on the losing side of entry; if stop and target
fall in the same minute we count the stop.
"""
import numpy as np
import pandas as pd
from common import session_day

PT_USD = 20.0   # NQ $ per point


def run(df, zone_max=20.0, rr=4.0, sl_lo=5.0, sl_hi=10.0, sl_def=8.0, contracts=2, comm=1.40, slip=0.25,
        be=False, direction_rule="orb", seed=None, atr_fallback=True, zone_start="08:00", scale_ref=None):
    """scale_ref: if set (e.g. 21000), point parameters are scaled by price/scale_ref each day, so the rules
    mean the same in % terms in 2018 (NDX ~7000) as at the 2025 level the gist was written for."""
    rng = np.random.default_rng(seed)
    hm = df.index.hour * 60 + df.index.minute
    day = session_day(df.index)
    o, h, l, c = (df[k].to_numpy() for k in ["open", "high", "low", "close"])
    tr = np.maximum(h - l, np.maximum(abs(h - np.roll(c, 1)), abs(l - np.roll(c, 1))))
    atr = pd.Series(tr).rolling(14).mean().to_numpy()
    zs = int(zone_start[:2]) * 60 + int(zone_start[3:])
    out = []
    for d, ix in pd.Series(np.arange(len(df))).groupby(day.values):
        ix = ix.to_numpy(); m = hm[ix]
        # session bars of this trading day
        asia = ix[(m >= 18 * 60) | (m < 3 * 60)]
        z = ix[(m >= zs) & (m < zs + 15)]
        if len(z) < 10 or len(asia) < 60:
            continue
        zh, zl = h[z].max(), l[z].min(); mid = (zh + zl) / 2
        f = mid / scale_ref if scale_ref else 1.0
        rec = dict(day=d, zone=zh - zl, side=0, pnl=0.0, pts=0.0, why="")
        if zh - zl > zone_max * f:
            rec["why"] = "zone_too_large"; out.append(rec); continue
        rth = ix[(m >= 9 * 60 + 30) & (m < 16 * 60 + 15)]
        if len(rth) < 300:
            continue
        side, start = 0, None
        win_end = 11 * 60
        for k in rth:
            mk = hm[k]
            if mk >= win_end:
                break
            if mk == 9 * 60 + 30:
                side = 1 if c[k] > zh else -1 if c[k] < zl else 0
            elif atr_fallback:
                side = 1 if c[k] > zh + atr[k] else -1 if c[k] < zl - atr[k] else 0
            if side:
                start = k; break
        if not side:
            rec["why"] = "no_direction"; out.append(rec); continue
        if direction_rule == "random":
            side = int(rng.choice([-1, 1]))
        elif direction_rule == "fade":
            side = -side
        # limit fill at mid
        entry_k = None
        for k in rth[rth > start]:
            if hm[k] >= win_end:
                break
            if (side == 1 and l[k] <= mid) or (side == -1 and h[k] >= mid):
                entry_k = k; break
        if entry_k is None:
            rec["why"] = "no_fill"; rec["side"] = side; out.append(rec); continue
        px = min(mid, o[entry_k]) if side == 1 else max(mid, o[entry_k])
        # stop from Asia / London levels seen so far
        lon = ix[(m >= 3 * 60 + 30) & (ix < entry_k)]
        lv = [h[asia].max(), l[asia].min()] + ([h[lon].max(), l[lon].min()] if len(lon) else [])
        cand = [abs(px - v) for v in lv if sl_lo * f <= abs(px - v) <= sl_hi * f and (px - v) * side > 0]
        sd = max(cand) if cand else sl_def * f
        stop, tgt = px - side * sd, px + side * rr * sd
        moved = False; exit_px = None
        for k in rth[rth >= entry_k]:
            hit_s = (l[k] <= stop) if side == 1 else (h[k] >= stop)
            # on the fill minute we cannot know whether the favourable extreme came before the fill: no target
            hit_t = k > entry_k and ((h[k] >= tgt) if side == 1 else (l[k] <= tgt))
            if hit_s:
                exit_px = stop - side * slip; rec["why"] = "stop" if not moved else "be"; break
            if hit_t:
                exit_px = tgt; rec["why"] = "target"; break
            if be and not moved and k > entry_k and ((h[k] - px) if side == 1 else (px - l[k])) >= sd:
                stop = px; moved = True
            if hm[k] >= 16 * 60 + 14:
                exit_px = c[k] - side * slip; rec["why"] = "time"; break
        if exit_px is None:
            exit_px = c[rth[-1]] - side * slip; rec["why"] = "time"
        pts = (exit_px - px) * side
        rec.update(side=side, entry=px, stop_dist=sd, pts=pts,
                   pnl=pts * PT_USD * contracts - 2 * comm * contracts)
        out.append(rec)
    return pd.DataFrame(out).set_index("day")

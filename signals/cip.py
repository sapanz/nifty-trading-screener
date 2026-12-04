"""CIP - change in polarity (long): old resistance becomes support, on DAILY candles.

  1. A resistance ZONE that the stock has faced at least `min_touch` times: swing highs (the highest high of the 3 sessions either side) that sit within `tol` of each other,
     at least `min_gap` sessions apart, each followed by a pullback of at least `pull` % before the next touch (it touched the zone and came back). No close above the zone
     between the first touch and the breakout, no high more than `poke` above it.
  2. A breakout: a GREEN candle whose close is above the zone (the session before closed inside or under it).
  3. The retest: price first moves at least `away` % above the zone, then comes back down - within `window` sessions - and a GREEN candle forms ON the old resistance (its low gets
     down to the zone's top plus a `buf` % buffer, it closes inside or above the zone). A close more than `fail` % under the zone's bottom means the breakout failed.
  4. The trigger: a daily close above that green candle's high within `trigger_days` sessions without trading under its low. The stop is just under the candle's low.

`scan` returns (setups that triggered, setups armed now). Nothing looks ahead: a swing high counts only after `K` sessions have confirmed it, every test at session t uses candles up to t.
"""
from __future__ import annotations

import numpy as np

from signals.tl_breakout import K, swing_highs


def zone_at(h: np.ndarray, c: np.ndarray, piv: list[int], b: int, p) -> dict | None:
    """The resistance zone the candle at session b breaks out of (the one with the most touches, the most recent on a tie), or None."""
    cand = [q for q in piv if b - p.cip_lookback <= q <= b - K - 1]
    best = None
    for a in cand:
        level = h[a]
        near = [q for q in cand if abs(h[q] - level) <= p.cip_tol * level]
        touches = []
        for q in sorted(near):
            if not touches or q - touches[-1] >= p.cip_min_gap:
                touches.append(q)
        if len(touches) < p.cip_min_touch or a not in touches:
            continue
        top, bot = float(max(h[q] for q in touches)), float(min(h[q] for q in touches)) * (1 - p.cip_depth / 100)
        if not (c[b] > top and c[b - 1] <= top):
            continue
        t0 = touches[0]
        if (c[t0:b] > top).any() or (h[t0:b] > top * (1 + p.cip_poke / 100)).any():
            continue                                                # the resistance did not hold: something already closed above it
        ok = True
        for k, q in enumerate(touches):                             # each touch came back: a pullback before the next touch (or the breakout)
            nxt = touches[k + 1] if k + 1 < len(touches) else b
            if h[q] * (1 - p.cip_pull / 100) < l_min(h, q + 1, nxt):
                ok = False
                break
        if not ok:
            continue
        key = (len(touches), touches[-1])
        if best is None or key > best[0]:
            best = (key, {"touches": touches, "top": top, "bot": bot})
    return best[1] if best else None


def l_min(arr: np.ndarray, lo: int, hi: int) -> float:
    return float("inf") if hi <= lo else float(arr[lo:hi].min())


def scan(o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray, p, first: int = 210) -> tuple[list[dict], list[dict]]:
    n = len(c)
    if n < first + 20:
        return [], []
    piv = swing_highs(h, 0, n - 1)
    out, armed, last_b = [], [], -10 ** 9
    for b in range(first, n):
        if b - last_b < p.cip_spacing or not (c[b] > o[b]):
            continue
        z = zone_at(h, c, [q for q in piv if q + K <= b - 1], b, p)
        if z is None:
            continue
        last_b = b
        top, bot = z["top"], z["bot"]
        reach, floor = top * (1 + p.cip_buf / 100), bot * (1 - p.cip_fail / 100)
        peak = float(h[b])
        for k in range(b + 1, min(n, b + 1 + p.cip_window)):
            if c[k] < floor:
                break                                               # the breakout failed
            if peak >= top * (1 + p.cip_away / 100) and l[k] <= reach and c[k] > o[k] and c[k] >= bot:
                rec = {"b": b, "j": k, "zone": (bot, top), "touches": z["touches"], "hi": float(h[k]), "lo": float(l[k]), "peak": peak, "i": None}
                dead = False
                for i in range(k + 1, min(n, k + 1 + p.cip_trigger_days)):
                    if l[i] < l[k]:
                        dead = True                                 # it traded under the green candle's low: not support
                        break
                    if c[i] > h[k]:
                        out.append({**rec, "i": i})
                        dead = True
                        break
                if not dead and k + p.cip_trigger_days >= n - 1:
                    armed.append(rec)
                break                                               # the first green candle on the zone only
            peak = max(peak, float(h[k]))
    return out, armed

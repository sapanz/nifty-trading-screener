"""Falling-trendline breakout + red candle (long): the user's own setup, found on DAILY candles.

  1. A falling trendline drawn by eye (see `falling_line`): from a prominent swing high through later, lower swing highs, above every high since its start, touched by at least
     `min_touch` swing highs (each within `tol` of it, all before the breakout) and falling at least `min_fall`% from its start to the breakout.
  2. A green breakout candle that closes above the line (the session before closed on or under it) and above the highest close of the last 5 sessions, on at least
     `min_vol` times its 20-day average volume.
  3. A pause: within `wait` sessions a red candle or a doji (body at most a quarter of its range) that stays above the line (its low no more than 3% under it), OR a halt right
     after the breakout - 2 to `halt_days` candles inside a box no taller than `halt_range`, none of them far under the line.
  4. The trigger: a daily close above the pause's high within `trigger_days` sessions (its low is not broken first). The stop is just under the pause's low (the candle's or the
     box's), the target is `rr` times the risk above the entry.

`scan` returns (setups that triggered, setups armed right now); `price_action.scan_stock` turns them into triggers / pending rows. Nothing looks ahead: every test at session
t uses candles up to t, a swing high is confirmed only `K` sessions later.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

K = 3                       # a swing high is the highest high of the 3 sessions either side


def swing_highs(h: np.ndarray, lo: int, hi: int) -> list[int]:
    return [i for i in range(max(lo, K), hi - K + 1) if h[i] > h[i - K:i].max() and h[i] >= h[i + 1:i + K + 1].max()]


def falling_line(h: np.ndarray, c: np.ndarray, t: int, lookback: int = 160, tol: float = 0.012, min_touch: int = 3, min_span: int = 25, poke: float = 0.010,
                 top_frac: float = 0.90, min_gap: int = 5, min_fall: float = 4.0) -> dict | None:
    """The falling resistance line as of session t (candles up to t only), drawn the way it is drawn by eye:
      - it starts at a prominent swing high (within `top_frac` of the highest high of the last `lookback` sessions, the latest 10 excluded) and runs through a later, lower swing high;
      - it sits ABOVE every high since its start (none pokes through by more than `poke`) and no close is more than 1.2% over it;
      - at least `min_touch` swing highs touch it (each within `tol` of the line, at least 3 sessions apart) - only highs that came BEFORE session t count, so a high made in
        the rally after the line broke is never a touch;
      - it must be falling: at least `min_fall` percent lower at t than where it started (a nearly flat line is a resistance level, not a trendline).
    The line with the most touches wins, the longer one on a tie. {a, b, slope, touches [indices], span} or None."""
    lo = max(K, t - lookback)
    win = h[lo:t - 10]
    if len(win) < 30:
        return None
    piv = swing_highs(h, lo, t - K)
    anchors = [p for p in piv if p <= t - min_span and h[p] >= top_frac * win.max()]
    best = None
    xs = np.arange(t + 1)
    for a in anchors:
        for b in [p for p in piv if p >= a + min_gap and h[p] < h[a]]:
            slope = (h[b] - h[a]) / (b - a)
            if slope >= 0:
                continue
            line = h[a] + slope * (xs[a:t + 1] - a)
            if (h[a:t] > line[:-1] * (1 + poke)).any() or (c[a:t] > line[:-1] * 1.012).any():
                continue                                            # a high pokes through it, or a close well above it: it is not holding as resistance
            touches = [a]
            for q in piv:
                at_q = h[a] + slope * (q - a)
                if q > a and abs(h[q] - at_q) <= tol * at_q and q - touches[-1] >= 3:
                    touches.append(q)
            if len(touches) < min_touch:
                continue
            key = (len(touches), t - a)
            if best is None or key > best[0]:
                best = (key, {"a": a, "b": b, "slope": float(slope), "touches": touches, "span": t - a})
    if best is None:
        return None
    ln = best[1]
    if (-ln["slope"] * (t - ln["a"])) / h[ln["a"]] * 100 < min_fall:
        return None
    return ln


def channel_line(h: np.ndarray, l: np.ndarray, c: np.ndarray, t: int, lookback: int = 160, tol: float = 0.012, min_touch: int = 3, min_span: int = 25, poke: float = 0.010,
                 min_gap: int = 5, rail_touch: int = 2, min_width: float = 0.03) -> dict | None:
    """A rising or flat CHANNEL as of session t (candles up to t only), for a breakout through its upper rail: an upper line through at least `min_touch` swing highs (the
    same rules as `falling_line`: above every high since its start, no close well over it) that does not fall, and a parallel LOWER rail through at least `rail_touch` swing
    lows with no low under it by more than `poke`, the channel at least `min_width` (share of the upper rail) wide at t. Falling lines need no lower rail (see `falling_line`).
    {a, b, slope, touches, span, channel: True, rail: {y0 (the lower rail's value at session a), touches}} or None. The line with the most touches (both rails) wins."""
    lo = max(K, t - lookback)
    if t - lo < 30:
        return None
    piv = swing_highs(h, lo, t - K)
    lows = [i for i in range(lo, t - K + 1) if i >= K and l[i] < l[i - K:i].min() and l[i] <= l[i + 1:i + K + 1].min()]
    xs = np.arange(t + 1)
    best = None
    for a in [q for q in piv if q <= t - min_span]:
        for b in [q for q in piv if q >= a + min_gap]:
            slope = (h[b] - h[a]) / (b - a)
            if slope < 0:
                continue
            line = h[a] + slope * (xs[a:t + 1] - a)
            if (h[a:t] > line[:-1] * (1 + poke)).any() or (c[a:t] > line[:-1] * 1.012).any():
                continue
            touches = [a]
            for q in piv:
                at_q = h[a] + slope * (q - a)
                if q > a and abs(h[q] - at_q) <= tol * at_q and q - touches[-1] >= 3:
                    touches.append(q)
            if len(touches) < min_touch:
                continue
            y0 = float((l[a:t] - slope * (xs[a:t] - a)).min())                      # the lower rail: parallel, resting on the lowest low
            rail = y0 + slope * (xs[a:t + 1] - a)
            if (rail[-1] <= 0) or (line[-1] - rail[-1]) / line[-1] < min_width:
                continue
            rt = []
            for q in lows:
                if q >= a and abs(l[q] - (y0 + slope * (q - a))) <= tol * (y0 + slope * (q - a)) and (not rt or q - rt[-1] >= 3):
                    rt.append(q)
            if len(rt) < rail_touch:
                continue
            key = (len(touches) + len(rt), t - a)
            if best is None or key > best[0]:
                best = (key, {"a": a, "b": b, "slope": float(slope), "touches": touches, "span": t - a, "channel": True, "rail": {"y0": y0, "touches": rt}})
    return None if best is None else best[1]


def _red_path(o, h, l, c, t, at, p, n) -> dict | None:
    """The first red candle / doji within `wait` sessions after the breakout (its low no more than 3% under the line), and what became of it:
    triggered (a close above its high within `trigger_days` sessions, its low not broken first), armed (still waiting) or dead (None)."""
    pv = None
    for k in range(t + 1, min(t + 1 + p.tl_wait, n)):
        rng = h[k] - l[k]
        if (c[k] < o[k] or (rng > 0 and abs(c[k] - o[k]) <= 0.25 * rng)) and l[k] >= at(k) * 0.97:
            pv = k
            break
        if c[k] < at(k) * 0.97:
            return None                                             # it fell back through the line: the breakout failed
    if pv is None:
        return None
    rec = {"kind": "red", "start": pv, "end": pv, "hi": float(h[pv]), "lo": float(l[pv]), "n": 1}
    for k in range(pv + 1, min(pv + 1 + p.tl_trigger_days, n)):
        if l[k] < l[pv]:
            return None                                             # the candle's low is broken before the trigger: no setup
        if c[k] > h[pv]:
            return {**rec, "i": k}
    if pv + p.tl_trigger_days >= n and not any(l[k] < l[pv] for k in range(pv + 1, n)):
        return {**rec, "i": None}                                   # fresh, its high not yet closed above, its low intact
    return None


def _halt_path(o, h, l, c, t, at, p, n) -> dict | None:
    """A halt right after the breakout: 2 to `halt_days` candles that stay inside a box no taller than `halt_range` (of its high), none of them more than 3% under the line.
    Triggered by a daily close above the box's high (the trigger candle's low not under the box's low); armed while the box is still forming on the last candles."""
    for d in range(t + 3, min(t + 2 + p.tl_halt_days, n + 1)):
        box_h, box_l = float(h[t + 1:d].max()), float(l[t + 1:d].min())
        if (box_h - box_l) / box_h > p.tl_halt_range or any(l[k] < at(k) * 0.97 for k in range(t + 1, d)):
            return None                                             # too loose (it is trending, not halting) or it dipped well under the line
        if d == n:                                                  # the box runs to the last candle: armed
            return {"kind": "range", "start": t + 1, "end": d - 1, "hi": box_h, "lo": box_l, "n": d - 1 - t, "i": None}
        if l[d] < box_l:
            return None                                             # the box is broken before a trigger
        if c[d] > box_h:
            return {"kind": "range", "start": t + 1, "end": d - 1, "hi": box_h, "lo": box_l, "n": d - 1 - t, "i": d}
    return None


def breakouts(o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray, v: np.ndarray, p, first: int = 210, min_vol: float | None = None, channel: bool = False) -> list[dict]:
    """Every breakout of a falling trendline (long side; run it on inverted prices for the short side): a GREEN candle that closes above the line (the session before closed on or
    under it, within 0.3%) and above the highest close of the last 5 sessions, on at least `min_vol` (default `p.tl_min_vol`) times its 20-day average volume, the line having
    `p.tl_touches`+ touches (see `falling_line`); with `channel` a rising or flat channel's upper rail counts too (see `channel_line`). Each: t (the breakout session), line {a, slope, touches, span}, vol. At least `p.tl_spacing` sessions between two breakouts."""
    n = len(c)
    need = p.tl_min_vol if min_vol is None else min_vol
    if n < first + 20:
        return []
    v20 = pd.Series(v).rolling(20).mean().shift(1).to_numpy()
    out, last_t = [], -10 ** 9
    for t in range(first, n - 1):
        if t - last_t < p.tl_spacing or not (c[t] > o[t] and c[t] > c[t - 5:t].max()):
            continue
        vol = v[t] / v20[t] if v20[t] and not np.isnan(v20[t]) else np.nan
        if need and not vol >= need:
            continue                                                # the breakout candle's volume is too thin
        ln = falling_line(h, c, t, p.tl_lookback, p.tl_tol, p.tl_touches, p.tl_min_span, p.tl_poke, p.tl_anchor_frac, min_fall=p.tl_min_fall)
        if ln is None and channel:
            ln = channel_line(h, l, c, t, p.tl_lookback, p.tl_tol, p.tl_touches, p.tl_min_span, p.tl_poke)
        if ln is None:
            continue
        a, slope = ln["a"], ln["slope"]
        if not (c[t] > h[a] + slope * (t - a) and c[t - 1] <= (h[a] + slope * (t - 1 - a)) * 1.003):
            continue
        last_t = t
        out.append({"t": t, "line": ln, "vol": float(vol)})
    return out


def scan(o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray, v: np.ndarray, p, first: int = 210) -> tuple[list[dict], list[dict]]:
    """(triggered setups, armed setups). Each: t (breakout session), kind ("red" candle or "range" halt), start / end (the halt's first and last candle), hi / lo (its high and low),
    n (candles), i (the trigger session, None while armed), line {a, slope, touches, span}, vol. When both a red candle and a range qualify for one breakout the earlier trigger wins
    (the red candle on a tie)."""
    n = len(c)
    out, armed = [], []
    for bo in breakouts(o, h, l, c, v, p, first):
        t, ln = bo["t"], bo["line"]
        a, slope = ln["a"], ln["slope"]
        at = lambda k: h[a] + slope * (k - a)                       # noqa: E731
        found = [x for x in (_red_path(o, h, l, c, t, at, p, n), _halt_path(o, h, l, c, t, at, p, n) if p.tl_halt else None) if x is not None]
        done = [x for x in found if x["i"] is not None]
        if done:
            out.append({"t": t, "line": ln, "vol": bo["vol"], **min(done, key=lambda x: (x["i"], x["kind"] != "red"))})
        elif found:
            armed.append({"t": t, "line": ln, "vol": bo["vol"], **min(found, key=lambda x: x["kind"] != "red")})
    return out, armed

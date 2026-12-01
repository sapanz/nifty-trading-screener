"""Falling-trendline breakout + red candle (long): the user's own setup, found on DAILY candles.

  1. The stock is in an uptrend: the close is above a RISING short-term average (the 21-session average is higher than 5 sessions earlier) and above its long-term average.
  2. A falling trendline - from the highest high of the last `lookback` sessions through at least `min_touch` later swing highs (each within `tol` of the line) - with no close
     meaningfully above it since the anchor.
  3. A green breakout candle that closes above the line (the session before closed on or under it) and above the highest close of the last 5 sessions, on at least
     `min_vol` times its 20-day average volume.
  4. Within `wait` sessions a red candle or a doji (body at most a quarter of its range) that stays above the line (its low no more than 3% under it).
  5. The trigger: a daily close above that candle's high within `trigger_days` sessions (the low of the candle is not broken first). The stop is just under the candle's low,
     the target is `rr` times the risk above the entry.

`scan` returns (setups that triggered, setups armed right now); `price_action.scan_stock` turns them into triggers / pending rows. Nothing looks ahead: every test at session
t uses candles up to t, a swing high is confirmed only `K` sessions later.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

K = 3                       # a swing high is the highest high of the 3 sessions either side


def swing_highs(h: np.ndarray, lo: int, hi: int) -> list[int]:
    return [i for i in range(max(lo, K), hi - K + 1) if h[i] > h[i - K:i].max() and h[i] >= h[i + 1:i + K + 1].max()]


def falling_line(h: np.ndarray, c: np.ndarray, t: int, lookback: int = 160, tol: float = 0.025, min_touch: int = 3, min_span: int = 25) -> dict | None:
    """The best falling line as of session t (candles up to t only): anchored on the highest high of the last `lookback` sessions (the most recent 10 excluded), through later
    swing highs. The line with the most touches wins, the longer one on a tie. {a, b, slope, touches [indices], span} or None."""
    lo = max(K, t - lookback)
    win = h[lo:t - 10]
    if len(win) < 30:
        return None
    a = lo + int(np.argmax(win))
    if a > t - min_span:
        return None
    piv = [p for p in swing_highs(h, a + 6, t - K) if h[p] < h[a]]
    best = None
    xs = np.arange(a, t)
    for b in piv:
        slope = (h[b] - h[a]) / (b - a)
        if slope >= 0:
            continue
        line = h[a] + slope * (xs - a)
        if (c[a:t] > line * 1.012).any():
            continue                                                # a close well above the line since the anchor: it is not holding as resistance
        touches = [p for p in [a] + piv if abs(h[p] - (h[a] + slope * (p - a))) <= tol * (h[a] + slope * (p - a))]
        if len(touches) < min_touch:
            continue
        key = (len(touches), t - a)
        if best is None or key > best[0]:
            best = (key, {"a": a, "b": b, "slope": float(slope), "touches": touches, "span": t - a})
    return best[1] if best else None


def sma(x: np.ndarray, n: int) -> np.ndarray:
    return pd.Series(x).rolling(n).mean().to_numpy()


def scan(o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray, v: np.ndarray, p, first: int = 210) -> tuple[list[dict], list[dict]]:
    """(triggered setups, armed setups). Each: t (breakout session), pv (the red candle), i (the trigger session, None while armed), line {a, slope, touches, span}, vol."""
    n = len(c)
    if n < first + 20:
        return [], []
    fast = sma(c, p.tl_fast_sma)
    slow = sma(c, 200)
    v20 = pd.Series(v).rolling(20).mean().shift(1).to_numpy()
    out, armed, last_t = [], [], -10 ** 9
    for t in range(first, n - 1):
        if t - last_t < p.tl_spacing or not (c[t] > o[t] and c[t] > c[t - 5:t].max()):
            continue
        if np.isnan(fast[t]) or np.isnan(fast[t - p.tl_rising]) or not (c[t] > fast[t] > fast[t - p.tl_rising]):
            continue                                                # the uptrend: above a rising short-term average ...
        if p.tl_above_long and not (c[t] > slow[t]):
            continue                                                # ... and above the long-term one
        vol = v[t] / v20[t] if v20[t] and not np.isnan(v20[t]) else np.nan
        if p.tl_min_vol and not vol >= p.tl_min_vol:
            continue                                                # the breakout candle's volume is too thin
        ln = falling_line(h, c, t, p.tl_lookback, p.tl_tol, p.tl_touches, p.tl_min_span)
        if ln is None:
            continue
        a, slope = ln["a"], ln["slope"]
        at = lambda k: h[a] + slope * (k - a)                       # noqa: E731
        if not (c[t] > at(t) and c[t - 1] <= at(t - 1) * 1.003):
            continue
        last_t = t
        pv = None
        for k in range(t + 1, min(t + 1 + p.tl_wait, n)):
            rng = h[k] - l[k]
            if (c[k] < o[k] or (rng > 0 and abs(c[k] - o[k]) <= 0.25 * rng)) and l[k] >= at(k) * 0.97:
                pv = k
                break
            if c[k] < at(k) * 0.97:
                break                                               # it fell back through the line: the breakout failed
        if pv is None:
            continue
        rec = {"t": t, "pv": pv, "line": ln, "vol": float(vol)}
        trig = None
        for k in range(pv + 1, min(pv + 1 + p.tl_trigger_days, n)):
            if l[k] < l[pv]:
                break                                               # the candle's low is broken before the trigger: no setup
            if c[k] > h[pv]:
                trig = k
                break
        if trig is not None:
            out.append({**rec, "i": trig})
        elif pv + p.tl_trigger_days >= n and not any(l[k] < l[pv] for k in range(pv + 1, n)):
            armed.append({**rec, "i": None})                        # the candle is fresh, its high not yet closed above, its low intact
    return out, armed

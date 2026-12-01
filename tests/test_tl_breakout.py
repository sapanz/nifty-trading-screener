"""The user's trendline breakout + red candle (signals/tl_breakout.py, kind "tlrc" in signals/price_action.py), on a hand-built series."""
import numpy as np, pandas as pd
from signals import price_action as pa
from signals import tl_breakout as tb

def frame(red_after=True, vol_mult=3.0, n_after=6):
    """A stock rising for 200 sessions, a peak (the line's anchor) at 205, two lower swing highs on a falling line, a pullback below it, then a ramp and a breakout."""
    n = 300
    c = np.empty(n)
    c[:206] = np.linspace(100, 200, 206)
    # falling highs: line through (205, 220) with slope -0.4; swing highs at 225 and 245 and 265 sit on it
    base = np.full(n, np.nan)
    for i in range(206, n):
        base[i] = 220 - 0.4 * (i - 205)
    c[206:] = np.minimum(base[206:] * 0.955, 181.0)                # closes well under the line, flat
    h = np.r_[c[:205] * 1.004, 220.0, c[206:] * 1.004]
    for k in (225, 245, 265):
        h[k] = base[k]
        c[k] = base[k] * 0.985
    # the final ramp: rising closes into the breakout at t = 282
    t = 282
    for j, i in enumerate(range(t - 8, t)):
        c[i] = base[i] * (0.955 + 0.0055 * (j + 1))
    c[t] = base[t] * 1.012
    o = np.r_[c[0], c[:-1]] * 1.0
    o[t] = c[t - 1] * 1.002
    h[t - 8:t] = np.maximum(h[t - 8:t], c[t - 8:t] * 1.004)
    h[t] = c[t] * 1.006
    l = np.minimum(o, c) * 0.996
    v = np.full(n, 1_000_000.0); v[t] = 1_000_000.0 * vol_mult
    # the red candle on t+1: opens up near the high of the breakout, closes lower (red), stays above the line
    r = t + 1
    o[r] = c[t] * 1.004; c[r] = c[t] * 0.994; h[r] = o[r] * 1.002; l[r] = c[r] * 0.996
    if not red_after:
        c[r] = o[r] * 1.01; h[r] = c[r] * 1.002
    # the trigger: a close above the red candle's high within 3 sessions, then a drift up
    for k in range(r + 1, n):
        o[k] = c[k - 1]; c[k] = o[k] * (1.012 if k == r + 1 else 1.004); h[k] = c[k] * 1.003; l[k] = o[k] * 0.998
    h[r + 1] = max(h[r + 1], c[r + 1] * 1.003)
    n = min(n, r + 1 + n_after)
    idx = pd.bdate_range("2025-01-01", periods=n)
    return pd.DataFrame({"open": o[:n], "high": np.maximum(h[:n], np.maximum(o[:n], c[:n])), "low": np.minimum(l[:n], np.minimum(o[:n], c[:n])), "close": c[:n], "volume": v[:n]}, index=idx), t, r


def _tlrc(df, **kw):
    trig, pend = pa.scan_stock(df, pa.Params(**kw))
    return [t for t in trig if t["kind"] == "tlrc"], [t for t in pend if t["kind"] == "tlrc"]


def test_the_falling_line_has_four_touches():
    df, t, _ = frame()
    ln = tb.falling_line(df["high"].to_numpy(float), df["close"].to_numpy(float), t)
    assert ln["touches"] == [205, 225, 245, 265] and ln["span"] == 77 and ln["slope"] < 0


def test_trigger_stop_and_target():
    df, t, r = frame()
    trig, pend = _tlrc(df)
    assert len(trig) == 1 and not pend
    s = trig[0]
    assert s["side"] == "long" and s["i"] == 285 and s["target_kind"] == "multiple" and s["rr"] == 3.0
    assert s["level"] == df["high"].iloc[r]
    assert abs(s["stop"] - df["low"].iloc[r] * (1 - 0.003)) < 1e-9                           # just under the red candle's low
    risk = df["close"].iloc[285] - s["stop"]
    assert abs(s["target"] - (df["close"].iloc[285] + 3 * risk)) < 1e-9
    g = s["geo"]
    assert g["break_date"] == df.index[t].strftime("%Y-%m-%d") and g["red_date"] == df.index[r].strftime("%Y-%m-%d") and len(g["touches"]) == 4 and g["line"][1] > g["line"][3]
    assert abs(s["f"]["vol"] - 3.0) < 1e-9                                                   # the volume carried is the breakout candle's (3x), not the trigger day's
    assert "falling trendline through 4 swing highs over 77 sessions" in s["reason"] and "3.0x its average volume" in s["reason"] and "SMA" not in s["reason"].upper()


def test_armed_while_the_trigger_close_has_not_come():
    df, _, r = frame()
    trig, pend = _tlrc(df.iloc[:r + 1])                                                      # the red candle is the last bar
    assert not trig and len(pend) == 1
    p = pend[0]
    assert abs(p["entry"] - df["high"].iloc[r] * 1.003) < 1e-9 and "waiting for a daily close above" in p["reason"] and p["rr"] == 3.0 and abs(p["f"]["vol"] - 3.0) < 1e-9


def test_the_breakout_needs_volume():
    df, _, _ = frame(vol_mult=1.2)
    assert _tlrc(df) == ([], [])
    assert len(_tlrc(df, tl_min_vol=0)[0]) == 1                                              # with no volume check it is found


def test_a_green_candle_is_not_the_red_candle():
    df, _, _ = frame(red_after=False)
    assert _tlrc(df)[0] == []


def test_the_line_needs_enough_touches():
    df, _, _ = frame()
    assert _tlrc(df, tl_touches=5) == ([], [])


def test_a_broken_low_cancels_the_setup():
    df, _, r = frame()
    df = df.copy()
    df.iloc[r + 1, df.columns.get_loc("low")] = df["low"].iloc[r] * 0.99                       # the red candle's low is taken out before a close above its high
    assert _tlrc(df)[0] == []


def test_no_moving_average_is_needed():
    df, t, _ = frame()
    assert not any("sma" in f.lower() for f in pa.Params.__dataclass_fields__ if f.startswith("tl_"))      # the rule has no moving-average setting
    falling = df.copy()                                                                        # the closes 30-9 sessions before the breakout sit just under the line (the average is not rising)
    cols = falling.columns.get_loc("close")
    for k in range(t - 30, t - 8):
        if k not in (245, 265):
            falling.iloc[k, cols] = min(df["close"].iloc[k] * 1.1, 0.99 * (220 - 0.4 * (k - 205)))
    assert len(_tlrc(falling)[0]) == 1


def test_the_kind_is_registered():
    assert "tlrc" in pa.KINDS and pa.NAMES[("tlrc", "long")] == "Trendline breakout + red candle"

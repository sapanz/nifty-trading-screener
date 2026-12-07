"""The user's trendline breakout + pause (a red candle, or a small range) (signals/tl_breakout.py, kind "tlrc" in signals/price_action.py), on a hand-built series."""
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
    atr = s["f"]["atr_pct"] / 100 * df["close"].iloc[285]
    assert abs(s["stop"] - (df["low"].iloc[r] - pa.Params().tl_stop_atr * atr)) < 1e-9       # one ATR under the red candle's low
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
    assert _tlrc(df, tl_halt=False)[0] == []                                                  # (with halts on, the quiet candles that follow can still form a small range)


def test_the_line_needs_enough_touches():
    df, _, _ = frame()
    assert _tlrc(df, tl_touches=5) == ([], [])


def test_a_broken_low_cancels_the_setup():
    df, _, r = frame()
    df = df.copy()
    df.iloc[r + 1, df.columns.get_loc("low")] = df["low"].iloc[r] * 0.99                       # the red candle's low is taken out before a close above its high
    assert _tlrc(df, tl_halt=False)[0] == []                                                  # (with halts on, the two candles are a box with a lower low and still trigger)
    dh, t = _halt_frame()
    dh = dh.copy()
    dh.iloc[t + 4, dh.columns.get_loc("low")] = 189.5                                          # the trigger candle undercuts the box's low: the box is broken
    assert _tlrc(dh)[0] == []


def test_no_moving_average_is_needed():
    df, t, _ = frame()
    assert not any("sma" in f.lower() for f in pa.Params.__dataclass_fields__ if f.startswith("tl_"))      # the rule has no moving-average setting
    falling = df.copy()                                                                        # the closes 30-9 sessions before the breakout sit just under the line (the average is not rising)
    cols = falling.columns.get_loc("close")
    for k in range(t - 30, t - 8):
        if k not in (245, 265):
            falling.iloc[k, cols] = min(df["close"].iloc[k] * 1.1, 0.99 * (220 - 0.4 * (k - 205)))
    assert len(_tlrc(falling)[0]) == 1


def _halt_frame():
    """The same breakout, but instead of a red candle the price halts for 3 green candles in a tight box (190.6-192.3) and then closes above it."""
    df, t, _ = frame()
    df = df.copy()
    rows = [(191.0, 192.0, 190.6, 191.6), (191.2, 192.2, 190.8, 191.8), (191.4, 192.3, 190.9, 192.0), (192.0, 193.8, 191.9, 193.5)]       # open, high, low, close of t+1 .. t+4
    for k, (o_, h_, l_, c_) in enumerate(rows, start=1):
        df.iloc[t + k, [df.columns.get_loc(x) for x in ("open", "high", "low", "close")]] = [o_, h_, l_, c_]
    return df, t


def test_a_small_range_after_the_breakout_is_a_pause_too():
    df, t = _halt_frame()
    trig, pend = _tlrc(df)
    assert len(trig) == 1 and not pend
    s = trig[0]
    assert s["i"] == t + 4 and s["level"] == 192.3 and abs(s["stop"] - (190.6 - pa.Params().tl_stop_atr * s["f"]["atr_pct"] / 100 * df["close"].iloc[s["i"]])) < 1e-9
    g = s["geo"]
    assert g["halt"] == "range" and g["halt_n"] == 3 and g["red_date"] == df.index[t + 1].strftime("%Y-%m-%d") and g["halt_to"] == df.index[t + 3].strftime("%Y-%m-%d")
    assert "3-candle range" in s["reason"] and "190.6-192.3" in s["reason"]
    assert _tlrc(df, tl_halt=False)[0] == []                                                  # with the halt switched off nothing is found (no red candle in it)


def test_a_forming_range_is_armed():
    df, t = _halt_frame()
    trig, pend = _tlrc(df.iloc[:t + 4])                                                       # the box is still forming on the last candle
    assert not trig and len(pend) == 1
    p = pend[0]
    assert p["geo"]["halt"] == "range" and abs(p["entry"] - 192.3 * 1.003) < 1e-9 and "waiting for a daily close above 192.3" in p["reason"]


def test_a_range_that_is_too_tall_is_not_a_halt():
    df, t = _halt_frame()
    assert _tlrc(df, tl_halt_range=0.004)[0] == []                                            # the box is 0.9% tall: a 0.4% limit rejects it


def test_the_red_candle_wins_a_tie():
    df, _, _ = frame()
    s = _tlrc(df)[0][0]
    assert s["geo"]["halt"] == "red"                                                          # both a red candle and a range trigger on the same session: the red candle is kept


def test_the_line_must_be_falling_enough():
    df, t, _ = frame()
    assert len(_tlrc(df)[0]) == 1                                                             # the line falls 14% from its start to the breakout
    assert _tlrc(df, tl_min_fall=20) == ([], [])                                              # a line that must fall 20% is not this one


def test_a_high_poking_through_the_line_rejects_it():
    df, t, _ = frame()
    h, c = df["high"].to_numpy(float).copy(), df["close"].to_numpy(float)
    assert tb.falling_line(h, c, t)["a"] == 205
    k = 235                                                                                    # a swing high 3% above the line between the touches
    h[k] = (220 - 0.4 * (k - 205)) * 1.03
    ln = tb.falling_line(h, c, t)
    assert ln is None or ln["a"] != 205                                                       # the 205 line is not a resistance line any more


def test_only_highs_before_the_breakout_are_touches():
    df, t, _ = frame()
    ln = tb.falling_line(df["high"].to_numpy(float), df["close"].to_numpy(float), t)
    assert max(ln["touches"]) <= t - tb.K and min(ln["touches"]) == ln["a"]


def test_the_kind_is_registered():
    assert "tlrc" in pa.KINDS and pa.NAMES[("tlrc", "long")] == "Trendline breakout + pause"


# ---------------------------------------------------------------- the quality tag and the trailing exit
from signals import price_action_board as pb  # noqa: E402
from signals import price_action_model as pm  # noqa: E402


def test_the_quality_tag_is_a_healthy_market():
    p = pa.Params()
    assert p.tl_q_breadth == 0.70 and p.tl_q_risk == 0.0 and p.tl_q_atr == 0.0 and p.tl_stop_atr == 1.0 and p.tl_max_risk == 20.0
    assert pa.tl_quality(2.0, 1.0, 0.70, p) == {"risk": True, "atr": True, "breadth": True, "ok": True}          # stop size and range are not tested any more
    assert not pa.tl_quality(8.0, 5.0, 0.69, p)["ok"] and pa.tl_quality(5, float("nan"), 0.8, p)["ok"] is True
    assert pa.tl_quality(5, 3.5, None, p)["ok"] is False and pa.tl_quality(5, 3.5, float("nan"), p)["ok"] is False        # missing breadth is a fail


def _bars(highs, lows, opens, closes):
    return [np.array(x, float) for x in (opens, highs, lows, closes)]


def test_the_trailing_exit_holds_the_initial_stop_then_trails_the_lows():
    n = 40
    o = np.full(n, 100.0); h = np.full(n, 101.0); l = np.full(n, 99.0); c = np.full(n, 100.5)
    for k in range(1, n):                                                                     # a steady climb: the lows rise 1 a session
        o[k], h[k], l[k], c[k] = 100 + k, 102 + k, 99.5 + k, 101 + k
    r = pm.outcome_trail(o, h, l, c, 0, stop=95.0, trail=5, max_hold=30)
    assert r["x_out"] == "time" and r["x_bars"] == 30 and r["x_R"] > 3                         # never stopped: closed after 30 sessions at a large gain
    d = l.copy(); d[20] = 100.0                                                                # a sharp dip to 100 at session 20: far above the 95 stop, but under the trailing stop
    r2 = pm.outcome_trail(o, h, d, c, 0, stop=95.0, trail=5, max_hold=30)
    assert r2["x_out"] == "stop" and r2["x_exit_i"] == 20 and r2["x_exit"] == l[14:19].min() and r2["x_R"] > 0      # stopped at the trailed level (the lowest low of the 5 sessions that ended 2 sessions before)
    e = o.copy(); e[2] = 90.0                                                                  # a gap down through the initial stop fills at the open
    r3 = pm.outcome_trail(e, h, l, c, 0, stop=95.0, trail=5, max_hold=30)
    assert r3["x_out"] == "stop" and r3["x_exit"] == 90.0 and r3["x_R"] < -1


def test_events_and_history_rows_carry_the_quality_tag_and_the_trailing_result():
    df, _, _ = frame(n_after=40)
    ctx, ev, scans = pb.collect({"AAA": df})
    tl = ev[ev["kind"] == "tlrc"]
    assert len(tl) == 1 and bool(tl.iloc[0]["x_out"]) and not np.isnan(tl.iloc[0]["x_R"]) and "q_ok" in tl and not np.isnan(tl.iloc[0]["atr_pct"])
    rows = [x for y in pb.history(ev).values() for x in y if x["kind"] == "tlrc"]
    assert len(rows) == 1 and isinstance(rows[0]["quality"], bool) and {"R_trail", "out_trail", "bars_trail", "exit_trail", "exit_date_trail"} <= set(rows[0])


def test_the_page_has_the_quality_filter_and_the_exit_choice():
    from pathlib import Path
    html = (Path(__file__).resolve().parent.parent / "docs" / "index.html").read_text()
    assert 'id="paQual"' in html and 'id="paExit"' in html and 'r.exitMode === "trail"' in html and "Quality tag: passed" in html and "QUALITY" in html
    assert "(state.paQual === \"all\" || (r.kind !== \"tlrc\" && r.kind !== \"cip\" && r.kind !== \"tlb\") || r.quality)" in html

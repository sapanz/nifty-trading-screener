"""The plain trendline breakout, both ways (kind "tlb": signals/tl_breakout.breakouts + signals/price_action.scan_stock): a line with 3+ touches broken by a candle that closes through it
on high volume; the breakout candle's close is the trigger. The short is the same scan on inverted prices."""
from pathlib import Path

import numpy as np
import pandas as pd

from signals import price_action as pa
from signals import price_action_board as pb
from signals import price_action_model as pm
from signals import tl_breakout as tb
from tests.test_tl_breakout import frame

T = 282                                                      # the breakout session of the hand-built series


def _invert(df: pd.DataFrame, scale: float = 40000.0) -> pd.DataFrame:
    """The same candles on inverted prices (scale / price, high <-> low): a falling line broken up becomes a rising line broken down."""
    return pd.DataFrame({"open": scale / df["open"], "high": scale / df["low"], "low": scale / df["high"], "close": scale / df["close"], "volume": df["volume"]}, index=df.index)


def _tlb(df, **kw):
    return [t for t in pa.scan_stock(df, pa.Params(**kw))[0] if t["kind"] == "tlb"]


def test_a_falling_line_with_four_touches_broken_on_volume_triggers_at_the_breakout_close_with_an_atr_stop():
    df, t, _ = frame()
    trig = _tlb(df)
    assert [x["i"] for x in trig] == [t] and trig[0]["side"] == "long"
    s = trig[0]
    atr = s["f"]["atr_pct"] / 100 * df["close"].iloc[t]
    assert abs(s["stop"] - (df["low"].iloc[t] - pa.Params().tlb_stop_atr * atr)) < 1e-9                      # one ATR under the breakout candle's low
    risk = df["close"].iloc[t] - s["stop"]
    assert s["target_kind"] == "multiple" and s["rr"] == 3.0 and abs(s["target"] - (df["close"].iloc[t] + 3 * risk)) < 1e-9
    g = s["geo"]
    assert len(g["touches"]) == 4 and g["break_date"] == df.index[t].strftime("%Y-%m-%d") and g["line"][1] > g["line"][3] and g["touches"][0][1] == g["line"][1]
    assert "falling trendline through 4 swing highs" in s["reason"] and "green daily candle" in s["reason"] and "3.0x its 20-day average volume" in s["reason"]
    assert abs(s["f"]["vol"] - 3.0) < 1e-9 and not [x for x in pa.scan_stock(df)[1] if x["kind"] == "tlb"]       # no waiting state: the breakout is the trigger


def test_no_trigger_on_thin_volume_or_with_fewer_than_three_touches():
    thin, _, _ = frame(vol_mult=1.2)
    assert not _tlb(thin)                                                                                    # under 1.5x its average volume
    assert _tlb(thin, tlb_min_vol=1.0)                                                                       # the volume check is the only thing in the way
    df, _, _ = frame()
    assert not _tlb(df, tl_touches=5)                                                                        # the line has 4 touches
    h = df["high"].to_numpy(float).copy()
    h[245], h[265] = h[245] * 0.9, h[265] * 0.9                                                              # two of the touches are not touches any more: 2 swing highs
    two = df.assign(high=h)
    assert not _tlb(two)


def test_the_short_is_the_mirror_a_rising_line_with_touches_broken_down_by_a_red_candle_on_volume():
    df, t, _ = frame()
    inv = _invert(df)
    trig = _tlb(inv)
    assert [x["i"] for x in trig] == [t] and trig[0]["side"] == "short"
    s = trig[0]
    c = inv["close"].iloc[t]
    atr = s["f"]["atr_pct"] / 100 * c
    assert inv["close"].iloc[t] < inv["open"].iloc[t] and abs(s["stop"] - (inv["high"].iloc[t] + pa.Params().tlb_stop_atr * atr)) < 1e-9 and s["stop"] > c
    assert s["target"] < c and abs((c - s["target"]) - 3 * (s["stop"] - c)) < 1e-9 and s["rr"] == 3.0
    g = s["geo"]
    assert len(g["touches"]) == 4 and g["line"][1] < g["line"][3] and g["touches"][0][1] == g["line"][1]            # a rising line through swing lows (real prices)
    assert "rising trendline through 4 swing lows" in s["reason"] and "red daily candle" in s["reason"]
    assert pa.KIND_NAMES["tlb"] == "Trendline breakout" and pa.NAMES[("tlb", "short")] == "Trendline breakout (short)" and pb.setup_name("tlb", "short", g) == "Trendline breakout (short)"
    assert not [x for x in pa.scan_stock(df)[0] if x["kind"] == "tlb" and x["side"] == "short"]                  # the original series has no breakdown


def test_the_plan_for_a_short_multiple_is_the_mirror_and_each_kind_has_its_own_risk_limit():
    p = pa.Params()
    pl = pa.plan_multiple(100.0, 105.0, 3.0, p, "short")
    assert pl["stop"] == 105.0 and pl["target"] == 85.0 and pl["rr"] == 3.0 and abs(pl["risk_pct"] - 5.0) < 1e-9 and abs(pl["reward_pct"] - 15.0) < 1e-9
    assert pa.plan_multiple(100.0, 95.0, 3.0, p, "short") is None                                            # the stop must be above the entry
    assert pa.plan_multiple(100.0, 140.0, 3.0, pa.Params(max_risk_pct=50.0), "short") is None                 # 3 x a 40% risk takes the target under zero
    assert pa.max_risk("tlb", p) == p.tlb_max_risk == 20.0 and pa.max_risk("cip", p) == p.cip_max_risk and pa.max_risk("zone", p) == p.max_risk_pct


def test_the_model_tags_the_long_in_a_healthy_market_only_and_never_the_short():
    df, t, _ = frame()
    inv = _invert(df)
    for frames, side in (({"A": df, "B": df}, "long"), ({"A": inv, "B": inv}, "short")):
        ev, scans = pm.collect(frames, None, pa.Params())
        rows = ev[ev["kind"] == "tlb"]
        assert len(rows) and set(rows["side"]) == {side} and "q_ok" in rows
        if side == "short":
            assert not rows["q_ok"].any()
        assert all(isinstance(x, (bool, np.bool_)) for x in rows["q_ok"])
        assert rows["target"].notna().all() and (rows["stop"] > rows["entry"]).all() == (side == "short")


def test_the_page_lists_draws_and_filters_the_trendline_breakout_and_no_longer_has_the_retest():
    html = (Path(__file__).resolve().parent.parent / "docs" / "index.html").read_text()
    assert 'value="tlb">Trendline breakout' in html and '"tlrc", "cip", "tlb"]' in html and 's.kind === "tlb" && g.line' in html
    assert 'value="retest"' not in html.split('id="paKind"')[1].split("</select>")[0] and '"retest", "flag"' not in html
    assert "Break and retest" not in html and "tlb_quality" in html
    assert "def retest_scan" not in Path(pa.__file__).read_text() and "KINDS" in dir(pa) and "retest" not in pa.KINDS


def _channel_frame(n=300, t=292, vol=3.0):
    """A rising channel: the upper rail 100 + 0.2 x is touched by the swing highs every 30 sessions, a parallel lower rail 12 under it by the swing lows; at `t` a green candle closes 1.5% over the upper rail."""
    x = np.arange(n)
    up = 100 + 0.2 * x
    c = 94 + 0.2 * x + 5.5 * np.sin(2 * np.pi * x / 30)
    h, l, o = c + 0.5, c - 0.5, np.r_[c[0], c[:-1]]
    h, l = np.maximum(h, np.maximum(o, c) + 0.2), np.minimum(l, np.minimum(o, c) - 0.2)
    o[t], c[t] = c[t - 1], up[t] * 1.015
    h[t], l[t] = c[t] * 1.003, o[t] * 0.995
    v = np.full(n, 1e6)
    v[t] = vol * 1e6
    return pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "volume": v}, index=pd.bdate_range("2025-01-01", periods=n)), t


def test_a_rising_channel_with_a_second_rail_is_found_and_broken_through_the_upper_rail_on_volume():
    df, t = _channel_frame()
    h, l, c, o, v = (df[k].to_numpy(float) for k in ("high", "low", "close", "open", "volume"))
    ch = tb.channel_line(h, l, c, t)
    assert ch and ch["channel"] and len(ch["touches"]) >= 3 and len(ch["rail"]["touches"]) >= 2 and ch["slope"] > 0
    assert [b["t"] for b in tb.breakouts(o, h, l, c, v, pa.Params(), channel=True)] == [t] and not tb.breakouts(o, h, l, c, v, pa.Params())      # a falling line alone does not see it
    trig = _tlb(df)
    assert [x["i"] for x in trig] == [t] and trig[0]["side"] == "long"
    g = trig[0]["geo"]
    assert g["channel"] is True and g["rail"][1] < g["line"][1] and g["rail"][3] < g["line"][3] and len(g["rail_touches"]) >= 2 and "channel" in trig[0]["reason"]
    assert not _tlb(df, tlb_channel=False)                                                                  # the option turns channels off
    thin, _ = _channel_frame(vol=1.2)
    assert not _tlb(thin)                                                                                   # still needs the volume


def test_a_channel_needs_its_second_rail():
    df, t = _channel_frame()
    l = df["low"].to_numpy(float).copy()
    l[100:t - 1] = l[100:t - 1] * 0.8                                                                       # the lows fall far from any parallel rail: no second rail, no channel
    assert tb.channel_line(df["high"].to_numpy(float), l, df["close"].to_numpy(float), t) is None


def test_the_short_channel_is_the_mirror_a_falling_or_flat_channel_broken_down_through_its_lower_rail():
    df, t = _channel_frame()
    inv = _invert(df)
    trig = _tlb(inv)
    assert [x["i"] for x in trig] == [t] and trig[0]["side"] == "short"
    g = trig[0]["geo"]
    assert g["channel"] is True and g["rail"][1] > g["line"][1] and "falling or flat channel" in trig[0]["reason"] and "lows" in trig[0]["reason"]

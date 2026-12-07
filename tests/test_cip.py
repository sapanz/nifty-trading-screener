"""CIP (change in polarity): a resistance zone faced twice or more is broken by a green candle, price comes back and a green candle forms on the old resistance."""
from pathlib import Path

import numpy as np

from signals import cip
from signals import price_action as pa

P = pa.Params()
HTML = (Path(__file__).resolve().parent.parent / "docs" / "index.html").read_text()


def _build(pad=220, touch2=99.5, retest_low=100.6, retest_green=True, retest_close=103.0, after=None, breakout_close=103.0):
    """220 quiet sessions around 70, then: a swing high at 100, a pullback, a second touch, a pullback, the breakout, a run to 108, the retest candle and what follows."""
    rng = np.random.default_rng(3)
    closes = list(70 + rng.normal(0, 0.4, pad))
    rows = [(c, c + 0.3, c - 0.3, c) for c in closes]                       # (open, high, low, close); open = close here: a flat quiet start
    o = list(np.array([r[0] for r in rows])); h = [r[1] for r in rows]; l = [r[2] for r in rows]; c = [r[3] for r in rows]

    def add(op, hi, lo, cl):
        o.append(op); h.append(hi); l.append(lo); c.append(cl)
    for px in (75, 80, 85, 90, 95, 97, 99):                                  # the run up to the first touch
        add(px - 2, px + 0.5, px - 2.5, px)
    add(99, 100.0, 97.5, 98)                                                 # swing high 1 = 100
    for px in (96, 94, 92, 91, 92, 94, 96, 98):                              # pullback (9%), then back up
        add(px - 1, px + 0.4, px - 1.4, px)
    add(98, touch2, 96.5, 97)                                                # swing high 2
    for px in (95, 93, 92, 93, 95):                                          # pullback again
        add(px + 1, px + 1.2, px - 0.8, px)
    add(95, 103.5, 94.8, breakout_close)                                     # the breakout: a green candle closing above the zone top
    for px in (105, 107, 108):                                               # price runs 8% above the zone
        add(px - 2, px + 0.5, px - 2.2, px)
    for px in (106, 104):                                                     # and comes back down
        add(px + 1.5, px + 1.7, px - 0.3, px)
    if retest_green:
        add(101.5, 103.5, retest_low, retest_close)                          # the green candle on the old resistance
    else:
        add(retest_close, retest_close + 0.3, retest_low, retest_low + 0.2)  # a red candle there instead
    for hi_, lo_, cl in (after or [(104.5, 102.5, 104.2), (105.5, 103.5, 105.2)]):
        add(cl - 1, hi_, lo_, cl)
    return tuple(np.array(x, float) for x in (o, h, l, c))


def test_the_setup_triggers_on_a_close_above_the_green_candle_on_the_old_resistance():
    o, h, l, c = _build()
    hits, armed = cip.scan(o, h, l, c, P)
    assert len(hits) == 1 and not armed
    t = hits[0]
    assert len(t["touches"]) == 2 and t["zone"][1] == 100.0 and t["b"] < t["j"] < t["i"]
    assert t["hi"] == 103.5 and t["lo"] == 100.6 and c[t["i"]] > t["hi"]


def test_one_touch_is_not_a_resistance_and_a_third_touch_counts():
    o, h, l, c = _build(touch2=99.5)
    assert cip.scan(o, h, l, c, pa.Params(cip_min_touch=3))[0] == []         # only two touches in the data
    assert len(cip.scan(o, h, l, c, pa.Params(cip_min_touch=2))[0]) == 1
    h2 = h.copy(); h2[236] = 95.0                                            # the second swing high is no longer a touch of the zone
    assert cip.scan(o, h2, l, c, P)[0] == []


def test_the_candle_on_the_zone_must_be_green_and_near_it():
    o, h, l, c = _build(retest_green=False)
    assert cip.scan(o, h, l, c, P)[0] == []                                  # a red candle there is no support
    o, h, l, c = _build(retest_low=103.4, retest_close=104.0)                # a green candle that never came down to the zone (103.4 > 100 x 1.015)
    assert cip.scan(o, h, l, c, P)[0] == []
    o, h, l, c = _build(retest_low=101.4, retest_close=103.0)                # within the buffer above the zone: still counts
    assert len(cip.scan(o, h, l, c, P)[0]) == 1


def test_the_green_candles_low_must_hold_until_the_trigger_and_an_untriggered_one_is_armed():
    o, h, l, c = _build(after=[(104.5, 100.0, 104.2)])                       # trades under the candle's low (100.6) before closing above its high
    assert cip.scan(o, h, l, c, P)[0] == []
    o, h, l, c = _build(after=[(103.0, 101.5, 102.5)])                       # neither a close above its high nor a break of its low: armed, waiting
    hits, armed = cip.scan(o, h, l, c, P)
    assert hits == [] and len(armed) == 1 and armed[0]["hi"] == 103.5


def test_a_breakout_that_closes_back_under_the_zone_fails():
    o, h, l, c = _build()
    c2, l2 = c.copy(), l.copy()
    j = int(np.where(c == c.max())[0][0])
    c2[j + 3], l2[j + 3] = 95.0, 94.5                                        # a close more than 2% under the zone's bottom in the retest window
    assert cip.scan(o, h, l2, c2, P)[0] == []


def test_the_kind_is_registered_in_the_scan_the_model_and_the_page():
    assert "cip" in pa.KINDS and pa.KIND_NAMES["cip"] == "CIP - change in polarity"
    assert 'value="cip"' in HTML and '"tlrc", "cip", "tlb"]' in HTML and 's.kind === "cip"' in HTML
    import pandas as pd
    o, h, l, c = _build(pad=470)
    n = len(c)
    df = pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "volume": np.full(n, 1e6)}, index=pd.bdate_range("2022-01-03", periods=n))
    trig, _ = pa.scan_stock(df, P)
    got = [t for t in trig if t["kind"] == "cip"]
    assert len(got) == 1
    t = got[0]
    j = int(np.where(np.isclose(h, 103.5))[0][-1])                             # the green candle on the old resistance (low 100.6)
    atr_abs = t["f"]["atr_pct"] / 100 * c[t["i"]]
    assert abs(t["stop"] - (l[j] - P.cip_stop_atr * atr_abs)) < 1e-6 and t["stop"] < l[j] * (1 - 0.003)      # the stop is 1 ATR under the candle's low, not just under it
    assert t["target_kind"] == "multiple" and abs(t["rr"] - 3.0) < 1e-9


def test_a_wide_stop_up_to_the_cip_limit_is_allowed_and_the_tag_is_breadth():
    assert P.cip_max_risk == 20.0 and P.max_risk_pct == 12.0 and P.cip_q_breadth == 0.70 and P.cip_stop_atr == 1.0
    root = Path(__file__).resolve().parent.parent / "signals"
    assert 'extra = {"q_ok": bool(b == b and b >= p.cip_q_breadth)}' in (root / "price_action_model.py").read_text()
    assert '"cip_quality"' in (root / "price_action_board.py").read_text() and 'r.kind in ("tlrc", "cip", "tlb")' in (root / "price_action_board.py").read_text()
    assert "qualTitle(s.kind)" in HTML and "Quality tag (trendline, CIP)" in HTML

"""Bullish SMA support: the signal rules, the trade plan, the order mechanics, the sector flag and the page section."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from signals import sma_support as ss


def _frame(closes, opens=None, highs=None, lows=None, vol=1e6, start="2024-01-01"):
    c = np.array(closes, float)
    o = np.array(opens, float) if opens is not None else np.r_[c[0], c[:-1]]
    h = np.array(highs, float) if highs is not None else np.maximum(o, c) * 1.002
    l = np.array(lows, float) if lows is not None else np.minimum(o, c) * 0.998
    v = np.full(len(c), vol) if np.isscalar(vol) else np.array(vol, float)
    return pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "volume": v}, index=pd.bdate_range(start, periods=len(c)))


def _uptrend_with_a_pullback(n=300):
    """A steady climb (the 21-day average rises about 0.4% a session), a dip to the average, then a green candle that closes on it."""
    c = list(100 * 1.004 ** np.arange(n))
    return c






def _sig(df, **kw):
    s = {"tf": "D", "i": 100, "date": df.index[100], "entry": float(df["high"].iloc[100]), "stop": float(df["low"].iloc[100]) * 0.999, "target": float(df["high"].iloc[100]) * 1.05}
    return {**s, **kw}


def test_the_order_fills_only_next_session_above_the_high_and_a_gap_fills_at_the_open():
    c = [100.0] * 120
    o, h, l = list(c), [101.0] * 120, [99.0] * 120
    o[101], h[101], l[101], c[101] = 100.5, 101.5, 100.2, 101.2                   # trades above 101 and stays above the stop
    df = _frame(c, o, h, l)
    sig = {"tf": "D", "i": 100, "date": df.index[100], "entry": 101.0, "stop": 98.9, "target": 106.0}
    tr = ss.outcome(df, sig)
    assert tr and tr["entry_i"] == 101 and tr["entry"] == 101.0
    o[101], h[101] = 102.0, 102.5                                                  # gaps over the high: filled at the open
    assert ss.outcome(_frame(c, o, h, l), sig)["entry"] == 102.0
    h[101] = 100.9; o[101] = 100.0                                                 # never trades above: no trade
    assert ss.outcome(_frame(c, o, h, l), sig) is None
    o[101], h[101] = 100.5, 101.5
    h[102] = 101.4                                                                 # trades above only on the 2nd session after: a daily order is for one session
    h[101] = 100.9
    h[102] = 101.6
    assert ss.outcome(_frame(c, o, h, l), sig) is None


def test_stop_comes_first_and_the_target_is_a_limit_and_costs_are_taken():
    c = [100.0] * 130
    o, h, l = list(c), [101.0] * 130, [99.0] * 130
    h[101], l[101] = 101.5, 100.2
    sig = {"tf": "D", "i": 100, "date": pd.bdate_range("2024-01-01", periods=130)[100], "entry": 101.0, "stop": 98.9, "target": 106.0}
    h[103], l[103] = 106.5, 98.5                                                   # one candle through both the target and the stop
    tr = ss.outcome(_frame(c, o, h, l), sig)
    assert tr["reason"] == "stop" and tr["exit"] == 98.9
    l[103] = 100.0
    tr = ss.outcome(_frame(c, o, h, l), sig)
    assert tr["reason"] == "target" and tr["exit"] == 106.0
    pct, r = ss.pct_and_r(tr, sig)
    assert abs(pct - ((106 / 101 - 1) * 100 - 0.10)) < 1e-9 and r > 0


def test_the_sector_flag_needs_three_stocks_and_an_index_above_a_rising_average():  # also the weak flags
    idx = pd.bdate_range("2023-01-02", periods=400)
    up = lambda k: pd.DataFrame({"open": 100 * 1.003 ** np.arange(400) * (1 + 0.0001 * k), "high": 1, "low": 1, "close": 100 * 1.003 ** np.arange(400) * (1 + 0.0001 * k), "volume": 1e6}, index=idx)
    down = lambda k: pd.DataFrame({"open": 100 * 0.997 ** np.arange(400), "high": 1, "low": 1, "close": 100 * 0.997 ** np.arange(400), "volume": 1e6}, index=idx)
    frames = {"A": up(0), "B": up(1), "C": up(2), "X": down(0), "Y": down(0), "Z": down(0), "LONE": up(3)}
    flags = ss.sector_flags(frames, {"A": "Up", "B": "Up", "C": "Up", "X": "Down", "Y": "Down", "Z": "Down", "LONE": "Tiny"})
    assert set(flags) == {"Up", "Down"}                                           # a one-stock sector is not measured
    assert ss._asof(flags["Up"]["d"], idx[-1]) and ss._asof(flags["Up"]["w"], idx[-1])
    assert not ss._asof(flags["Down"]["d"], idx[-1]) and not ss._asof(flags["Down"]["w"], idx[-1])
    assert ss._asof(None, idx[-1]) is False
    assert ss._asof(flags["Down"]["dw"], idx[-1]) and ss._asof(flags["Down"]["ww"], idx[-1]) and not ss._asof(flags["Up"]["dw"], idx[-1])
    assert ss.flag_for(flags["Down"], "D", "short") is flags["Down"]["dw"] and ss.flag_for(flags["Up"], "W", "long") is flags["Up"]["w"] and ss.flag_for(None, "D", "long") is None


def test_the_target_is_the_resistance_when_it_pays_one_and_a_half_r_else_three_r_and_never_under_one_and_a_half():
    wH = np.array([100.0] * 60)
    wH[30] = 130.0
    for k in (29, 31):
        wH[k] = 105.0
    p = ss._plan(110.0, 105.0, wH, wH, 59)                               # the weekly peak at 130 is 4 R away: capped at 4 R = 130 -> resistance
    assert p["target_kind"] == "resistance" and abs(p["rr"] - 4.0) < 1e-9
    p = ss._plan(110.0, 100.0, wH, wH, 59)                               # the peak is 2 R away: used
    assert p["target_kind"] == "resistance" and abs(p["target"] - 130.0) < 1e-9 and p["rr"] >= 1.5
    wH2 = np.array([100.0] * 60)
    wH2[30] = 112.0
    p = ss._plan(110.0, 100.0, wH2, wH2, 59)                              # a resistance 0.2 R away is noise: 3 R
    assert p["target_kind"] == "3R" and abs(p["rr"] - 3.0) < 1e-9


def test_the_payload_and_the_page_section():
    html = (Path(__file__).resolve().parent.parent / "docs" / "index.html").read_text()
    for needle in ('id="smaSide"', 'Bearish resistance (sell, F&amp;O)', 'r.side === "short" ? "Sell below" : "Buy above"', 'id="smaSup"', 'id="smaTf"', 'id="smaVol"', "function renderSmaSupport", 'liveJson("sma_support.json", "dashboard-setups")', '"smas"'):
        assert needle in html, needle
    assert "sma_support.json" in (Path(__file__).resolve().parent.parent / "scripts" / "build_dashboard_setups.py").read_text()




def _downtrend(n=300):
    return list(100 * 0.996 ** np.arange(n))


def test_a_red_candle_under_a_falling_average_is_a_short_signal_and_the_plan_is_below_its_low_above_its_high():
    c = _downtrend(300)
    o, h, l = list(np.r_[c[0], c[:-1]]), [x * 1.003 for x in c], [x * 0.997 for x in c]
    sma = pd.Series(c).rolling(21).mean().to_numpy()
    t = 299
    o[t], c[t] = sma[t] * 0.994, sma[t] * 0.984                 # a red candle closing under the average, its high (set below) reaching up to it
    h[t], l[t] = sma[t] * 0.996, sma[t] * 0.98
    df = _frame(c, o, h, l)
    sig = [s for s in ss.signals(df, "D", None, "short") if s["i"] == t]
    assert len(sig) == 1
    s = sig[0]
    assert s["side"] == "short" and abs(s["entry"] - l[t]) < 1e-9 and abs(s["stop"] - h[t] * 1.001) < 1e-9 and s["slope"] <= -1.0
    assert s["rr"] >= 1.5 and s["target"] < s["entry"] < s["stop"] and s["target_kind"] in ("support", "3R") and s["target"] > 0
    assert not [x for x in ss.signals(df, "D", None, "long") if x["i"] == t]         # a red candle in a falling market is no long signal


def test_the_short_order_mechanics_are_the_mirror():
    c = [100.0] * 130
    o, h, l = list(c), [101.0] * 130, [99.0] * 130
    l[101], h[101] = 98.5, 99.8                                                    # trades below 99 next session and stays under the stop
    df = _frame(c, o, h, l)
    sig = {"tf": "D", "side": "short", "i": 100, "date": df.index[100], "entry": 99.0, "stop": 101.1, "target": 93.0}
    tr = ss.outcome(df, sig)
    assert tr and tr["entry_i"] == 101 and tr["entry"] == 99.0
    o[101], l[101] = 98.0, 97.5                                                    # gaps under the low: filled at the open
    assert ss.outcome(_frame(c, o, h, l), sig)["entry"] == 98.0
    o[101], l[101], h[101] = 100.0, 99.2, 99.8
    assert ss.outcome(_frame(c, o, h, l), sig) is None                              # never trades under it
    o[101], l[101], h[101] = 100.0, 98.5, 99.8
    l[103], h[103] = 92.0, 101.5                                                   # through both the target and the stop in one candle: the stop
    t2 = ss.outcome(_frame(c, o, h, l), sig)
    assert t2["reason"] == "stop" and t2["exit"] == 101.1
    h[103] = 100.0
    t3 = ss.outcome(_frame(c, o, h, l), sig)
    assert t3["reason"] == "target" and t3["exit"] == 93.0
    pct, r = ss.pct_and_r(t3, sig)
    assert abs(pct - (-(93 / 99 - 1) * 100 - 0.10)) < 1e-9 and r > 0


def test_build_has_shorts_for_f_and_o_stocks_only():
    from datetime import datetime
    c = _downtrend(300)
    o, h, l = list(np.r_[c[0], c[:-1]]), [x * 1.003 for x in c], [x * 0.997 for x in c]
    sma = pd.Series(c).rolling(21).mean().to_numpy()
    t = 299
    o[t], c[t], h[t], l[t] = sma[t] * 0.994, sma[t] * 0.984, sma[t] * 0.996, sma[t] * 0.98
    frames = {"A": _frame(c, o, h, l), "B": _frame(c, o, h, l), "C": _frame(c, o, h, l)}
    out = ss.build(frames, {"A": "Down", "B": "Down", "C": "Down"}, {"A"}, datetime(2025, 3, 3))
    json.dumps(out)
    shorts = [r for r in out["rows"] if r["side"] == "short"]
    assert {r["symbol"] for r in shorts} == {"A"} and all(r["status"] == "waiting" and r["stop"] > r["entry"] > r["target"] for r in shorts)
    assert shorts[0]["sector_ok"] is True and "red daily candle" in shorts[0]["reason"] and "sell below its low" in shorts[0]["reason"]






def test_the_page_has_the_sma_backtest_view():
    html = (Path(__file__).resolve().parent.parent / "docs" / "index.html").read_text()
    for needle in ('id="smaViewHist"', "Backtest: past trades", 'id="smaHistRows"', "function renderSmaHist", "function smaTradeChart", 'liveJson("sma_hist.json", "dashboard-setups")', '"smah"', "sma_hist/c/"):
        assert needle in html, needle
    assert "sma_hist" in (Path(__file__).resolve().parent.parent / "scripts" / "build_dashboard_setups.py").read_text()






def test_backtest_page_reads_the_columns_the_build_writes_and_sorts_by_volume_reward_and_risk():
    import re
    page = (Path(__file__).resolve().parent.parent / "docs" / "index.html").read_text()
    cols = re.search(r"var SMA_COL = \{([^}]*)\}", page).group(1)
    idx = {k.strip(): int(v) for k, v in (p.split(":") for p in cols.split(","))}
    assert [k for k, _ in sorted(idx.items(), key=lambda kv: kv[1])] == ss.HIST_COLS                    # the page reads the same columns the build writes
    sel = re.search(r'<select id="smaHSort"[^>]*>(.*?)</select>', page, re.S).group(1)
    for value in ("new", "old", "best", "worst", "vr", "rr", "risk"):
        assert f'<option value="{value}"' in sel
    assert '<option value="slope"' not in sel and '<option value="trend"' not in sel


def test_the_page_has_no_trend_filters_hides_the_sector_for_the_bullish_lists_and_sorts_the_live_list_newest_first():
    page = (Path(__file__).resolve().parent.parent / "docs" / "index.html").read_text()
    for gone in ('id="smaTrend"', 'id="smaW30"', "Clear uptrend", "clearOnly", "w30Only", "Steepest average", "clear_percentile", "C.sl", "C.tr", "C.wu"):
        assert gone not in page, gone
    for needle in ('smaSecTh', "if (!bull) tr.appendChild(el(\"td\", { \"class\": r.sector_ok", 'value="new">Newest signal first', 'value="risk">Smallest risk', "a.signal_date < b.signal_date ? 1",
                   'tr.appendChild(cell(shortDate(r.signal_date)', '"In the trade"', 'smaQual: true' ):
        assert needle in page, needle
    assert "sessions ago" not in page[page.index("function renderSmaSupport"):page.index("function renderSmaSupport") + 6000]            # the signal date replaces "triggered N sessions ago"
    assert 'smaSide: "long", smaTf: "D", smaVol: "any"' in page and "Swing crossover (quality)" in page



# ---------------------------------------------------------------- the weekly long (the 30-week strategy)
def _weekly_world(climb=115, after=9, crash=True, flat_after=3, close_under=None):
    """A daily series built from weekly bars: a 1% a week climb, a pullback (-2.5% a week) until the close is within 2% of the 30-week average, a GREEN weekly candle on the average
    (the signal week; the week before has the lower low), `after` weeks of climbing, then - with `crash` - a week that closes just under the average, and flat weeks after it."""
    bars = []                                                                    # (open, high, low, close) per week

    def add(o, c, h=None, l=None):
        bars.append((o, h if h is not None else max(o, c) * 1.003, l if l is not None else min(o, c) * 0.997, c))
    p = 100.0
    for _ in range(climb):
        add(p, p * 1.01); p *= 1.01
    while True:                                                                  # the pullback
        closes = [b[3] for b in bars]
        if p <= 1.02 * np.mean(closes[-29:]):
            break
        add(p, p * 0.975, l=p * 0.97 * 0.97); p *= 0.975
    prev_low_week = len(bars) - 1
    closes = [b[3] for b in bars]
    sma0 = np.mean(closes[-29:])
    if close_under is None:
        c = 1.03 * sma0
        new_sma = (np.sum(closes[-29:]) + c) / 30
        add(p, c, h=c * 1.004, l=new_sma * 1.01)                                 # the signal week: a green candle on the average, its low just above it
    else:                                                                        # a green candle that closes `close_under` UNDER the average (the open is lower still)
        c = (1 - close_under) * np.sum(closes[-29:]) / (30 - (1 - close_under))
        add(c * 0.985, c, h=c * 1.004, l=c * 0.99)
    p = c
    sig_week = len(bars) - 1
    for _ in range(after):
        add(p, p * 1.01); p *= 1.01
    if crash:
        closes = [b[3] for b in bars]
        sma_now = (np.sum(closes[-29:]) + 0.0) / 29
        cc = 0.985 * sma_now
        add(p, cc, h=p * 1.001, l=cc * 0.998); p = cc
    for _ in range(flat_after):
        add(p, p, h=p * 1.001, l=p * 0.999)
    O, H, L, C, idx = [], [], [], [], []
    days = pd.bdate_range("2021-01-04", periods=5 * len(bars))
    for k, (o, h, l, c_) in enumerate(bars):
        for d in range(5):
            op = o if d == 0 else C[-1]
            cl = o + (c_ - o) * (d + 1) / 5
            hi = h if d == 1 else max(op, cl) * 1.0005
            lo = l if d == 2 else min(op, cl) * 0.9995
            O.append(op); H.append(max(hi, op, cl)); L.append(min(lo, op, cl)); C.append(cl)
    return pd.DataFrame({"open": O, "high": H, "low": L, "close": C, "volume": 1e6}, index=days), sig_week, prev_low_week, len(bars)


def test_the_weekly_long_stop_is_the_lower_of_the_two_lows_and_there_is_no_target_or_sector_test():
    df, w, prev, _ = _weekly_world()
    wk = ss.weekly_bars(df.set_axis(pd.DatetimeIndex(df.index).normalize()))
    sigs = [s for s in ss.signals(df, "W", None, "long") if s["w"] == w]
    assert len(sigs) == 1
    s = sigs[0]
    low_week, low_prev = float(wk["low"].iloc[w]), float(wk["low"].iloc[w - 1])
    assert low_prev < low_week and abs(s["stop"] - low_prev * (1 - ss.STOP_BUFFER)) < 1e-9          # the previous week's lower low sets the stop
    assert abs(s["entry"] - float(wk["high"].iloc[w])) < 1e-9
    assert s["target"] is None and s["target_kind"] == "trail" and s["rr"] is None and s["reward_pct"] is None
    assert 1.0 <= s["risk_pct"] <= 8.0 and s["sector_ok"] is False                                   # signalled without any sector flag


def test_the_weekly_long_holds_until_a_weekly_close_under_the_average_and_sells_at_the_next_open():
    df, w, _, nweeks = _weekly_world()
    s = [x for x in ss.signals(df, "W", None, "long") if x["w"] == w][0]
    tr = ss.outcome(df, s)
    assert tr["reason"] == "trail" and tr["entry"] >= s["entry"]
    dates = pd.DatetimeIndex(df.index)
    wk_end = dates[tr["exit_i"] - 1]
    assert wk_end.day_of_week == 4 and dates[tr["exit_i"]].day_of_week == 0                              # sold at the open of the Monday after a Friday close under the average
    assert abs(tr["exit"] - float(df["open"].iloc[tr["exit_i"]])) < 1e-9
    wk, wsma = ss._weekly(df)
    last = [i for i in range(len(wk)) if wk.index[i] <= wk_end][-1]
    assert wk["close"].iloc[last] < wsma[last]                                                       # that week closed under the 30-week average
    assert all(wk["close"].iloc[j] >= wsma[j] for j in range(w + 1, last))                           # and no earlier week did since the entry
    pct, r = ss.pct_and_r(tr, s)
    assert pct > 0 and r > 0


def test_the_weekly_long_stop_comes_first_and_an_uncrashed_trade_is_still_open():
    df, w, _, _ = _weekly_world()
    s = [x for x in ss.signals(df, "W", None, "long") if x["w"] == w][0]
    broken = df.copy()
    e = ss.outcome(df, s)["entry_i"]
    broken.iloc[e + 6, broken.columns.get_loc("low")] = s["stop"] * 0.99                              # a few sessions in, a low through the stop
    t2 = ss.outcome(broken, s)
    assert t2["reason"] == "stop" and t2["exit_i"] == e + 6 and abs(t2["exit"] - s["stop"]) < 1e-9
    held, w2, _, _ = _weekly_world(crash=False, flat_after=0)
    s3 = [x for x in ss.signals(held, "W", None, "long") if x["w"] == w2][0]
    t3 = ss.outcome(held, s3)
    assert t3["reason"] == "open" and not t3.get("exit_due")                                         # still above the average: still held


def test_market_breadth_is_the_share_of_stocks_above_their_own_30_week_average():
    up, down = _weekly_world(crash=False, flat_after=0)[0], _weekly_world(crash=False, flat_after=0)[0]
    down = down.assign(open=down["open"].to_numpy()[::-1], high=down["high"].to_numpy()[::-1], low=down["low"].to_numpy()[::-1], close=down["close"].to_numpy()[::-1])
    br = ss.breadth_weekly({"A": up, "B": down})
    assert br.dropna().between(0, 1).all() and ss.breadth_at(br, br.index[-1]) in (0.0, 50.0, 100.0)
    assert ss.breadth_at(None, pd.Timestamp("2022-01-07")) is None and ss.breadth_at(br, pd.Timestamp("1999-01-01")) is None
    both_up = ss.breadth_weekly({"A": up, "B": up})
    assert ss.breadth_at(both_up, both_up.index[-1]) == 100.0


def test_the_payloads_carry_the_weekly_long_with_breadth_no_target_and_the_trail_exit_code():
    from datetime import datetime
    df, w, _, _ = _weekly_world(crash=False, flat_after=0)
    frames = {"A": df, "B": df}
    out = ss.build(frames, {"A": "Up", "B": "Up"}, {"A"}, datetime(2024, 1, 1))
    json.dumps(out)
    rows = [r for r in out["rows"] if r["tf"] == "W" and r["side"] == "long"]
    for r in rows:
        assert r["trail"] is True and r["target"] is None and r["rr"] is None and r["reward_pct"] is None and r["breadth"] is not None and "sell at the next Monday's open" in r["reason"]
    assert out["breadth_now"] is not None
    cdf, cw, _, _ = _weekly_world()
    hist = ss.history({"A": cdf, "B": cdf}, {}, {"A"})
    col = {k: i for i, k in enumerate(hist["cols"])}
    wlong = [r for r in hist["rows"] if r[col["tf"]] == 1 and r[col["side"]] == 0]
    assert wlong and all(r[col["target"]] == 0 and r[col["out"]] in (0, 3) and 0 <= r[col["br"]] <= 100 for r in wlong) and any(r[col["out"]] == 3 for r in wlong)
    assert ss.HIST_OUT == ["stop", "target", "time", "trail"]
    assert all(-1 <= r[col["br"]] <= 100 for r in hist["rows"] if r[col["tf"]] == 0)                 # the daily rows carry the daily market breadth too (-1 when unknown)
    assert out["breadth_now_d"] is not None and out["gate_breadth"] == ss.GATE_BREADTH == 70.0


def test_the_page_has_the_breadth_filter_the_weekly_preset_and_ignores_the_sector_for_the_weekly_long():
    html = (Path(__file__).resolve().parent.parent / "docs" / "index.html").read_text()
    for needle in ('id="smaBr"', 'id="smaBrLbl"', 'id="smaPresetW"', "function smaWeeklyLong()", "function smaBrMin()", "br: 15", "r[C.br] >= smaBrMin()",
                   '"Sold after a weekly close under the average"', "if (r.trail) {"):
        assert needle in html, needle


def test_a_green_weekly_candle_closing_just_under_the_average_is_still_support(monkeypatch):
    near, w, _, _ = _weekly_world(close_under=0.006)
    wk, wsma = ss._weekly(near)
    assert wk["close"].iloc[w] < wsma[w] and wk["close"].iloc[w] > wk["open"].iloc[w]                  # green, and under the average
    hit = [x for x in ss.signals(near, "W", None, "long") if x["w"] == w]
    assert len(hit) == 1 and -1.0 <= hit[0]["close_pct"] < 0 and "closed 0.6% under it" in ss.reason({**hit[0], "side": "long", "tf": "W"}, ss.TF["W"])
    assert ss.outcome(near, hit[0]) is not None
    far, w2, _, _ = _weekly_world(close_under=0.016)                                                   # 1.6% under: too far
    assert not [x for x in ss.signals(far, "W", None, "long") if x["w"] == w2]
    monkeypatch.setitem(ss.TF["W"], "close_under_pct", 0.0)                                            # with the allowance at 0 the 0.6% case is not a signal either
    assert not [x for x in ss.signals(near, "W", None, "long") if x["w"] == w]
    on_it, w3, _, _ = _weekly_world()
    assert [x for x in ss.signals(on_it, "W", None, "long") if x["w"] == w3]                           # a close above the average is a signal with or without the allowance
    assert not [x for x in ss.signals(near, "D", None, "long") if x.get("close_pct") is not None]       # the daily list is untouched


def test_the_today_page_shows_the_market_gate_and_the_breadth_filter_covers_both_bullish_lists():
    html = (Path(__file__).resolve().parent.parent / "docs" / "index.html").read_text()
    assert 'id="tdMkt"' in html and "breadth_now_d" in html and "gate_breadth" in html and "Market gate - CIP, trendline and positional setups" in html and "Swing crossover:" in html
    assert 'state.smaSide === "long" && state.smaBr !== "any"' in html and '$("smaBrLbl").hidden = state.smaSide !== "long"' in html


# ---------------------------------------------------------------- the daily long (the 21-day crossover)
def _cross_world(n=330, t=300, dip=True, after=None, vol_t=None):
    """A steady climb, a 7-session dip that takes the close under the 21-day average, then a green candle at `t` that closes back above it (the crossover). `after` = [(open, high, low, close)]
    for the sessions that follow `t` (default: the climb resumes)."""
    c = list(100 * 1.004 ** np.arange(n))
    if dip:
        for k in range(t - 7, t):
            c[k] = c[k - 1] * 0.988
        c[t] = c[t - 8] * 1.02
        for k in range(t + 1, n):
            c[k] = c[k - 1] * 1.004
    o, h, l = list(np.r_[c[0], c[:-1]]), [x * 1.003 for x in c], [x * 0.997 for x in c]
    if dip:
        o[t], l[t], h[t] = c[t - 1], c[t - 1] * 0.99, c[t] * 1.005
    for j, (oo, hh, ll, cc) in enumerate(after or []):
        o[t + 1 + j], h[t + 1 + j], l[t + 1 + j], c[t + 1 + j] = oo, hh, ll, cc
    vol = [1e6] * n
    if vol_t:
        vol[t] = vol_t
    return _frame(c, o, h, l, vol=vol), t


def test_a_green_close_above_the_average_after_a_close_under_it_is_a_signal_with_the_stop_at_its_low_and_no_target():
    df, t = _cross_world()
    sma = df["close"].rolling(21).mean().to_numpy()
    assert df["close"].iloc[t - 1] <= sma[t - 1] and df["close"].iloc[t] > sma[t]
    sig = [x for x in ss.signals(df, "D", None) if x["i"] == t]
    assert len(sig) == 1
    s = sig[0]
    assert abs(s["entry"] - df["high"].iloc[t]) < 1e-9 and abs(s["stop"] - df["low"].iloc[t] * 0.999) < 1e-9 and s["stop"] < s["entry"]
    assert s["target"] is None and s["target_kind"] == "trail" and s["rr"] is None and s["vr"] is not None and "w30up" not in s and "gap50" not in s
    assert not [x for x in ss.signals(df, "D", None) if x["i"] == t + 1]                          # the next candle is already above the average: no second signal


def test_no_signal_for_a_red_candle_or_when_the_close_before_was_already_above_the_average():
    df, t = _cross_world()
    o, c = df["open"].to_numpy().copy(), df["close"].to_numpy().copy()
    o[t], c[t] = c[t] * 1.01, c[t]                                                                   # the same close, but a red candle
    red = df.copy(); red["open"] = o
    assert not [x for x in ss.signals(red, "D", None) if x["i"] == t]
    plain, _ = _cross_world(dip=False)
    assert not [x for x in ss.signals(plain, "D", None) if x["i"] == t]                             # a steady climb never closes under the average: no crossover


def test_the_crossover_order_fills_next_session_only_and_the_stop_is_the_candles_low():
    df, t = _cross_world()
    sig = [x for x in ss.signals(df, "D", None) if x["i"] == t][0]
    tr = ss.outcome(df, sig)
    assert tr and tr["entry_i"] == t + 1 and tr["entry"] >= sig["entry"]
    never, t2 = _cross_world(after=[(df["close"].iloc[t] * 0.995, sig["entry"] * 0.999, df["close"].iloc[t] * 0.99, df["close"].iloc[t] * 0.996)])       # the next session never trades above the high
    assert ss.outcome(never, [x for x in ss.signals(never, "D", None) if x["i"] == t2][0]) is None
    px = sig["entry"]
    stopped, t3 = _cross_world(after=[(px * 1.002, px * 1.01, px * 0.995, px * 1.005), (px * 1.0, px * 1.003, sig["stop"] * 0.99, px * 0.97)])      # trades through the stop on day 2
    t_ = ss.outcome(stopped, [x for x in ss.signals(stopped, "D", None) if x["i"] == t3][0])
    assert t_["reason"] == "stop" and t_["exit_i"] == t3 + 2 and abs(t_["exit"] - sig["stop"]) < 1e-9


def test_the_crossover_is_sold_when_a_red_candle_closes_under_the_average_and_the_next_session_breaks_its_low():
    df, t = _cross_world()
    sig = [x for x in ss.signals(df, "D", None) if x["i"] == t][0]
    px = df["close"].iloc[t]
    sma_ = df["close"].rolling(21).mean().to_numpy()
    base = [(px * 1.0, sig["entry"] * 1.01, px * 0.999, sig["entry"] * 1.005)]                        # day 1: the order fills, the trade is on
    red_close = sma_[t + 2] * 0.97                                                                   # day 2: a red candle that closes well under the average (its low is the exit level)
    red = (px * 1.03, px * 1.03, red_close * 0.995, red_close)
    low = red_close * 0.995
    broken, tb = _cross_world(after=base + [red, (red_close * 1.001, red_close * 1.01, low * 0.98, red_close * 0.99)])                        # day 3 trades under the red candle's low
    tr = ss.outcome(broken, [x for x in ss.signals(broken, "D", None) if x["i"] == tb][0])
    assert tr["reason"] == "trail" and tr["exit_i"] == tb + 3 and abs(tr["exit"] - low) < 1e-9
    kept, tk = _cross_world(after=base + [red, (red_close * 1.001, red_close * 1.02, low * 1.01, red_close * 1.015)])                          # day 3 holds above it: the exit signal is forgotten
    tr2 = ss.outcome(kept, [x for x in ss.signals(kept, "D", None) if x["i"] == tk][0])
    assert tr2["reason"] == "open"
    # a red close under the average on the LAST session is watched: out if the next session trades under its low
    watch, tw = _cross_world(n=303, t=300, after=base + [red])
    tr3 = ss.outcome(watch, [x for x in ss.signals(watch, "D", None) if x["i"] == tw][0])
    assert tr3["reason"] == "open" and abs(tr3["watch"] - low) < 1e-9


def test_build_publishes_the_crossover_with_a_quality_tag_and_no_target():
    from datetime import datetime
    df, t = _cross_world(n=t_ if (t_ := 301) else 301, t=300)
    frames = {"A": df, "B": df, "C": df}
    out = ss.build(frames, {"A": "Up", "B": "Up", "C": "Up"}, {"A"}, datetime(2025, 3, 3))
    json.dumps(out)
    keys = {(r["symbol"], r["tf"]) for r in out["rows"]}
    assert len(keys) == len(out["rows"]) and {("A", "D"), ("B", "D"), ("C", "D")} <= keys
    row = next(r for r in out["rows"] if r["symbol"] == "A" and r["tf"] == "D" and r["side"] == "long")
    assert row["trail"] is True and row["target"] is None and row["rr"] is None and row["reward_pct"] is None and isinstance(row["quality"], bool) and "red candle closes under the average" in row["reason"]
    assert out["defaults"]["D"] == 0.0 and out["cross_gate"] == {"breadth": 80.0, "vol": 19.4, "liq": 0.4} and out["market_vol_now"] is not None


def test_the_quality_tag_needs_a_strong_or_restless_market_and_a_mid_or_small_cap_stock():
    q = ss.crossover_quality
    assert q(85, 12, 0.3) and q(40, 25, 0.1) and q(80, None, 0.4)
    assert not q(60, 15, 0.3) and not q(90, 30, 0.5) and not q(90, 30, None) and not q(None, None, 0.1) and not q(float("nan"), float("nan"), 0.2)


def test_the_backtest_list_has_the_crossover_rows_the_quality_column_and_the_cols_in_order():
    df0, t = _cross_world(n=360, t=300, vol_t=3e6)
    sig = [x for x in ss.signals(df0, "D", None) if x["i"] == t][0]
    px = sig["entry"]
    df, _ = _cross_world(n=360, t=300, vol_t=3e6, after=[(px * 1.002, px * 1.01, px * 0.995, px * 1.005), (px, px * 1.003, sig["stop"] * 0.99, px * 0.97)])        # filled on day 1, stopped on day 2
    frames = {"A": df, "B": df}
    h_ = ss.history(frames, {"A": "Up", "B": "Up"}, {"A"})
    json.dumps(h_)
    assert h_["cols"] == ss.HIST_COLS and h_["cols"][-4:] == ["vr", "sec", "br", "q"] and h_["fo"] == [s for s in h_["symbols"] if s == "A"]
    col = {k: i for i, k in enumerate(h_["cols"])}
    rows = [r for r in h_["rows"] if r[col["tf"]] == 0 and r[col["side"]] == 0]
    assert rows and all(r[col["ent"]] >= r[col["sig"]] and r[col["ext"]] >= r[col["ent"]] and r[col["target"]] == 0 and r[col["out"]] in (0, 3, 2) and r[col["q"]] in (0, 1) for r in rows)
    assert any(r[col["out"]] == 0 for r in rows)




def test_the_weekly_quality_tag_needs_a_broad_market_and_a_mid_or_small_cap_stock():
    q = ss.weekly_quality
    assert q(70, 0.4) and q(85, 0.1) and not q(69, 0.2) and not q(80, 0.5) and not q(80, None) and not q(None, 0.1) and not q(float("nan"), 0.1)
    df = _weekly_world()[0]
    h = ss.history({"A": df, "B": df}, {}, {"A"})
    col = {k: i for i, k in enumerate(h["cols"])}
    assert all(r[col["q"]] in (0, 1) for r in h["rows"] if r[col["tf"]] == 1)


def test_quality_setups_only_is_the_default_for_both_bullish_lists_and_an_old_saved_value_does_not_override_it():
    page = (Path(__file__).resolve().parent.parent / "docs" / "index.html").read_text()
    assert "paFavOnly: false, smaQual: true };" in page                                           # on by default
    assert 'if ("smaQual2" in s) state.smaQual = !!s.smaQual2;' in page and "smaQual2: state.smaQual," in page      # saved under a new key: values saved before the change are ignored
    assert 'var SMA_PRESET_W = { smaSide: "long", smaTf: "W", smaVol: "any", smaFo: false, smaQual: true }' in page
    assert "No quality setup right now - the market gate is off" in page


def test_quality_only_applies_to_the_bearish_lists_too_and_they_have_none():
    page = (Path(__file__).resolve().parent.parent / "docs" / "index.html").read_text()
    assert "function smaQualOn() { return !!state.smaQual; }" in page and '$("smaQualLbl").hidden = false;' in page
    assert "The bearish lists have no quality setups" in page and "The bearish lists have no quality trades" in page
    df, t = _cross_world(n=301, t=300)
    from datetime import datetime
    out = ss.build({"A": df, "B": df}, {"A": "Up", "B": "Up"}, {"A", "B"}, datetime(2025, 3, 3))
    assert all(r["quality"] is False for r in out["rows"] if r["side"] == "short")                  # the tag is never set on a short


def test_there_is_no_sector_filter_so_an_unticked_quality_box_shows_every_bearish_setup():
    page = (Path(__file__).resolve().parent.parent / "docs" / "index.html").read_text()
    for gone in ('id="smaSec"', 'id="smaSecWrap"', "state.smaSec", 'smaSec:', '"smaSec"'):
        assert gone not in page, gone
    assert "smaSecTh" in page and "if (!bull) tr.appendChild(el(\"td\", { \"class\": r.sector_ok" in page          # the sector stays as information on the bearish list


def test_every_control_wired_in_the_sma_section_exists_and_no_listener_is_left_without_an_element():
    import re
    page = (Path(__file__).resolve().parent.parent / "docs" / "index.html").read_text()
    wired = re.search(r'\[\["smaQual", "checked"\].*?\]\]\.forEach', page, re.S).group(0)
    pairs = re.findall(r'\["([A-Za-z0-9]+)", "(?:value|checked)"\]', wired)
    assert len(pairs) == wired.count('", "value"]') + wired.count('", "checked"]') and all(f'id="{i}"' in page for i in pairs), pairs

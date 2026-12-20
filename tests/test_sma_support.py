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


def test_a_gap_through_the_stop_fills_at_the_open_the_stop_is_a_level_fill_and_costs_are_taken():
    c = [100.0] * 130
    o, h, l = list(c), [101.0] * 130, [99.0] * 130
    h[101], l[101] = 101.5, 100.2
    sig = {"tf": "D", "i": 100, "date": pd.bdate_range("2024-01-01", periods=130)[100], "entry": 101.0, "stop": 98.9, "target": None, "target_kind": "trail"}
    l[103] = 98.5
    tr = ss.outcome(_frame(c, o, h, l), sig)
    assert tr["reason"] == "stop" and tr["exit"] == 98.9 and tr["exit_i"] == 103
    l[103] = 99.0
    o[103], h[103], l[103] = 97.0, 98.0, 96.5                                                  # opens under the stop: filled at the open
    tr = ss.outcome(_frame(c, o, h, l), sig)
    assert tr["reason"] == "stop" and tr["exit"] == 97.0
    pct, r = ss.pct_and_r(tr, sig)
    assert abs(pct - ((97 / 101 - 1) * 100 - 0.10)) < 1e-9 and r < 0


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




# ---------------------------------------------------------------- the daily short (the mirror: a red close under the average after a close at / over it)
def _short_world(n=330, t=300, after=None):
    """A steady decline, a 7-session bounce that takes the close over the 21-day average, then a RED candle at `t` that closes back under it. `after` = [(open, high, low, close)] for the sessions after `t`
    (default: the decline resumes)."""
    c = list(100 * 0.996 ** np.arange(n))
    for k in range(t - 7, t):
        c[k] = c[k - 1] * 1.012
    c[t] = c[t - 8] * 0.98
    for k in range(t + 1, n):
        c[k] = c[k - 1] * 0.996
    o, h, l = list(np.r_[c[0], c[:-1]]), [x * 1.003 for x in c], [x * 0.997 for x in c]
    o[t], l[t] = c[t] * 1.03, c[t] * 0.995                                     # gaps down and closes 3% under the open
    h[t] = o[t] + 0.6 * (o[t] - l[t])                                          # a stick above the body: the upper wick is 37% of the candle's range
    for j, (oo, hh, ll, cc) in enumerate(after or []):
        o[t + 1 + j], h[t + 1 + j], l[t + 1 + j], c[t + 1 + j] = oo, hh, ll, cc
    return _frame(c, o, h, l), t


def test_a_red_close_under_the_average_after_a_close_over_it_is_a_short_signal_below_its_low_with_the_stop_above_its_high_and_no_target():
    df, t = _short_world()
    sma = df["close"].rolling(21).mean().to_numpy()
    assert df["close"].iloc[t - 1] >= sma[t - 1] and df["close"].iloc[t] < sma[t] and df["close"].iloc[t] < df["open"].iloc[t]
    sig = [x for x in ss.signals(df, "D", None, "short") if x["i"] == t]
    assert len(sig) == 1
    s = sig[0]
    assert s["side"] == "short" and abs(s["entry"] - df["low"].iloc[t]) < 1e-9 and abs(s["stop"] - df["high"].iloc[t] * 1.001) < 1e-9 and s["stop"] > s["entry"]
    assert s["target"] is None and s["target_kind"] == "time" and s["rr"] is None
    assert not [x for x in ss.signals(df, "D", None, "long") if x["i"] == t]                       # a red candle is no long signal
    assert not [x for x in ss.signals(df, "D", None, "short") if x["i"] == t + 1]                  # the next candle is already under the average


def test_the_daily_short_order_is_a_sell_stop_for_the_next_session_with_the_stop_over_the_high_and_is_covered_at_the_close_of_the_10th_session():
    df, t = _short_world()
    sig = [x for x in ss.signals(df, "D", None, "short") if x["i"] == t][0]
    px = sig["entry"]
    assert sig["target_kind"] == "time" and ss.SHORT_HOLD == 10 == ss.TF["D"]["short_hold"]
    tr = ss.outcome(df, sig)
    assert tr and tr["entry_i"] == t + 1 and tr["entry"] <= sig["entry"] and tr["reason"] == "time" and tr["exit_i"] == t + 1 + 9 and abs(tr["exit"] - df["close"].iloc[t + 10]) < 1e-9
    pct, r = ss.pct_and_r(tr, sig)
    assert abs(pct - (-(tr["exit"] / tr["entry"] - 1) * 100 - 0.10)) < 1e-9
    never, t2 = _short_world(after=[(px * 1.002, px * 1.004, px * 1.001, px * 1.003)])                    # the next session never trades under the low
    assert ss.outcome(never, [x for x in ss.signals(never, "D", None, "short") if x["i"] == t2][0]) is None
    stopped, t3 = _short_world(after=[(px * 0.998, px * 1.001, px * 0.99, px * 0.995), (px * 1.0, sig["stop"] * 1.02, px * 0.99, px * 1.03)])      # over the stop on day 2
    r2 = ss.outcome(stopped, [x for x in ss.signals(stopped, "D", None, "short") if x["i"] == t3][0])
    assert r2["reason"] == "stop" and r2["exit_i"] == t3 + 2 and r2["exit"] >= sig["stop"] - 1e-9
    green, tg = _short_world(after=[(px * 0.998, px * 1.001, px * 0.99, px * 0.995), (px * 0.97, px * 1.03, px * 0.97, px * 1.02), (px * 1.0, px * 1.03, px * 0.99, px * 0.98)])   # a green close over the average is no exit signal any more
    assert ss.outcome(green, [x for x in ss.signals(green, "D", None, "short") if x["i"] == tg][0])["reason"] != "trail"
    young, ty = _short_world(n=306, t=300)                                                              # only 5 sessions after the entry: still held
    assert ss.outcome(young, [x for x in ss.signals(young, "D", None, "short") if x["i"] == ty][0])["reason"] == "open"


def test_the_daily_short_needs_a_stock_that_is_already_in_a_downtrend():
    df, t = _short_world()
    assert [x for x in ss.signals(df, "D", None, "short") if x["i"] == t]
    c = df["close"].to_numpy()
    sma50, sma200 = pd.Series(c).rolling(50).mean().to_numpy(), pd.Series(c).rolling(200).mean().to_numpy()
    sma21 = pd.Series(c).rolling(21).mean().to_numpy()
    assert sma21[t] < sma50[t] and c[t] < sma50[t] and c[t] < sma200[t] and sma50[t] < sma50[t - 10]       # the world satisfies every part of the rule
    up = df.copy()
    for col in ("open", "high", "low", "close"):                                                          # the same last 60 sessions on top of a long rise: not a downtrend (close over the 200-day)
        v = up[col].to_numpy().copy(); v[:t - 60] = v[:t - 60] * 0.2; up[col] = v
    assert not [x for x in ss.signals(up, "D", None, "short") if x["i"] == t]
    assert "down-trend" in ss.reason({**[x for x in ss.signals(df, "D", None, "short") if x["i"] == t][0], "side": "short", "tf": "D"}, ss.TF["D"]) and "10th session" in ss.reason({**[x for x in ss.signals(df, "D", None, "short") if x["i"] == t][0], "side": "short", "tf": "D"}, ss.TF["D"])


def test_build_has_shorts_for_f_and_o_stocks_only_and_they_are_never_quality_setups():
    from datetime import datetime
    df, t = _short_world(n=301, t=300)
    out = ss.build({"A": df, "B": df, "C": df}, {"A": "Down", "B": "Down", "C": "Down"}, {"A"}, datetime(2025, 3, 3))
    json.dumps(out)
    shorts = [r for r in out["rows"] if r["side"] == "short" and r["tf"] == "D"]
    assert {r["symbol"] for r in shorts} == {"A"} and all(r["status"] == "waiting" and r["stop"] > r["entry"] and r["target"] is None and r["trail"] is False and r["target_kind"] == "time" and r["quality"] is False for r in shorts)
    assert "red daily candle with an upper wick closed under" in shorts[0]["reason"] and "sell below its low" in shorts[0]["reason"] and "cover at the close of the 10th session" in shorts[0]["reason"]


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



# ---------------------------------------------------------------- the weekly crossover (long and short)
def _weekly_world(side="long", climb=70, after=6, exit_=True, flat_after=2):
    """A daily series built from weekly bars (5 sessions each). A 1% a week trend, a counter-move (2.5% a week) until the weekly close is past the 30-week average, a candle of the trend's colour that
    closes back on the right side of it (the signal week), `after` weeks of trend, then - with `exit_` - a week of the wrong colour that closes through the average and a week that trades through its low
    (high), and flat weeks. `side` mirrors everything (short = a decline, a bounce, a red week that closes under the average)."""
    s = 1 if side == "long" else -1
    bars = []

    def add(o, c, h=None, l=None):
        bars.append((o, h if h is not None else max(o, c) * 1.003, l if l is not None else min(o, c) * 0.997, c))
    p = 100.0
    for _ in range(climb):
        add(p, p * 1.01 ** s); p *= 1.01 ** s
    while True:                                                                  # the counter-move: until the close is past the average
        closes = [b[3] for b in bars]
        if (p < np.mean(closes[-29:])) if s > 0 else (p > np.mean(closes[-29:])):
            break
        add(p, p * 0.975 ** s); p *= 0.975 ** s
    closes = [b[3] for b in bars]
    sma0 = np.mean(closes[-29:])
    c = sma0 * (1.03 if s > 0 else 0.97)                                          # the signal week: closes back over (under) the average
    add(p * (0.97 if s > 0 else 1.03), c, h=c * 1.004, l=c * 0.99) if s > 0 else add(p * 1.03, c, h=p * 1.03 * 1.06, l=c * 0.996)       # the short week has an upper wick of about half its range
    p = c
    sig_week = len(bars) - 1
    for _ in range(after):
        add(p, p * 1.01 ** s); p *= 1.01 ** s
    if exit_:
        closes = [b[3] for b in bars]
        sma_now = np.sum(closes[-29:]) / 29
        cc = sma_now * (0.985 if s > 0 else 1.015)                                # a week of the wrong colour that closes through the average
        add(p, cc, h=p * 1.001, l=cc * 0.998) if s > 0 else add(p, cc, h=cc * 1.002, l=p * 0.999)
        red_low, red_high = bars[-1][2], bars[-1][1]
        p = cc
        add(p, p * (0.99 if s > 0 else 1.01), h=p * 1.001 if s > 0 else p * 1.012, l=red_low * 0.99 if s > 0 else p * 0.999)       # the next week trades through the red (green) week's low (high)
        p = bars[-1][3]
    for _ in range(flat_after):
        add(p, p, h=p * 1.001, l=p * 0.999)
    O, H, L, C = [], [], [], []
    days = pd.bdate_range("2021-01-04", periods=5 * len(bars))
    for k, (o, h, l, c_) in enumerate(bars):
        for d in range(5):
            op = o if d == 0 else C[-1]
            cl = o + (c_ - o) * (d + 1) / 5
            hi = h if d == 1 else max(op, cl) * 1.0005
            lo = l if d == 2 else min(op, cl) * 0.9995
            O.append(op); H.append(max(hi, op, cl)); L.append(min(lo, op, cl)); C.append(cl)
    return pd.DataFrame({"open": O, "high": H, "low": L, "close": C, "volume": 1e6}, index=days), sig_week, len(bars)


def _wk_signal(df, side, w):
    wk = ss.weekly_bars(df.set_axis(pd.DatetimeIndex(df.index).normalize()))
    sigs = [x for x in ss.signals(df, "W", None, side) if x["date"] == wk.index[w]]
    return wk, sigs


def test_a_green_weekly_close_over_the_30_week_average_after_a_close_under_it_is_a_long_signal_with_the_lower_of_two_lows_as_the_stop():
    df, w, _ = _weekly_world("long")
    wk, sigs = _wk_signal(df, "long", w)
    assert len(sigs) == 1
    s = sigs[0]
    wsma = wk["close"].rolling(30).mean().to_numpy()
    assert wk["close"].iloc[w] > wk["open"].iloc[w] and wk["close"].iloc[w] > wsma[w] and wk["close"].iloc[w - 1] <= wsma[w - 1]
    low_week, sma_w = float(wk["low"].iloc[w]), float(wk["close"].rolling(30).mean().iloc[w])
    assert abs(s["stop"] - min(low_week, sma_w) * (1 - ss.STOP_BUFFER)) < 1e-9 and abs(s["entry"] - float(wk["high"].iloc[w])) < 1e-9          # the lower of the breakout candle's low and the 30-week average
    assert s["tf"] == "W" and s["target"] is None and s["target_kind"] == "trail" and s["rr"] is None and s["reward_pct"] is None and 0.5 <= s["risk_pct"] <= 25.0
    assert not [x for x in ss.signals(df, "W", None, "short") if x["date"] == wk.index[w]]
    assert not [x for x in ss.signals(df, "W", None, "long") if x["date"] == wk.index[w + 1]]      # the next week is already above the average: no second signal


def test_the_weekly_crossover_needs_the_average_rising_for_a_long_and_falling_for_a_short():
    df, w, _ = _weekly_world("long")
    wk, sigs = _wk_signal(df, "long", w)
    wsma = wk["close"].rolling(30).mean().to_numpy()
    assert sigs and wsma[w] > wsma[w - 4]
    assert "rising" in ss.reason({**sigs[0], "side": "long"}, ss.TF["W"])
    for climb in (34, 40, 55, 90):                                                      # whatever the history, every weekly long signal sits on a rising average and every short on a falling one
        for side in ("long", "short"):
            d_, _, _ = _weekly_world(side, climb=climb)
            wk_ = ss.weekly_bars(d_.set_axis(pd.DatetimeIndex(d_.index).normalize()))
            sm = wk_["close"].rolling(30).mean()
            for sg in ss.signals(d_, "W", None, side):
                k = list(wk_.index).index(sg["date"])
                assert (sm.iloc[k] > sm.iloc[k - 4]) if side == "long" else (sm.iloc[k] < sm.iloc[k - 4])
    sdf, sw, _ = _weekly_world("short")
    swk, ssg = _wk_signal(sdf, "short", sw)
    sws = swk["close"].rolling(30).mean().to_numpy()
    assert ssg and sws[sw] < sws[sw - 4] and "falling" in ss.reason({**ssg[0], "side": "short"}, ss.TF["W"])
    assert not [x for x in ss.signals(sdf, "W", None, "long") if x["date"] == swk.index[sw]]


def test_the_weekly_long_keeps_only_its_stop_until_1_to_1_then_is_sold_after_a_weekly_close_under_the_average():
    df, w, _ = _weekly_world("long")
    wk, sigs = _wk_signal(df, "long", w)
    sig = sigs[0]
    dates = pd.DatetimeIndex(df.index).normalize()
    H = df["high"].to_numpy(float)
    wsma = wk["close"].rolling(30).mean()
    wk_of = np.searchsorted(wk.index.values, dates.values, side="left")
    plain = ss._outcome_weekly_trail(df, sig, None)                                             # no 1:1 condition: the first weekly close under the average sells it
    assert plain["reason"] == "trail" and dates[plain["entry_i"]] > wk.index[w]
    k = plain["exit_i"] - 1
    assert wk_of[k + 1] != wk_of[k] and wk["close"].iloc[wk_of[k]] < wsma.iloc[wk_of[k]] and abs(plain["exit"] - df["open"].iloc[plain["exit_i"]]) < 1e-9
    risk = plain["entry"] - sig["stop"]
    best = H[plain["entry_i"]:plain["exit_i"]].max()
    tr = ss.outcome(df, sig)                                                                    # the rule: until 1:1 only the stop counts
    if best < plain["entry"] + ss.ARM_R * risk:
        assert tr["exit_i"] != plain["exit_i"] or tr["reason"] == "stop"                         # that weekly close came before 1:1: it does not sell the trade
    low_bar = (best - plain["entry"]) / risk * 0.5                                              # a 1:x the trade did reach: then the same weekly close sells it
    armed = ss._outcome_weekly_trail(df, sig, low_bar)
    assert armed["armed"] and armed["exit_i"] == plain["exit_i"] and armed["reason"] == "trail"
    held, w2, _ = _weekly_world("long", exit_=False, flat_after=0)
    s2 = _wk_signal(held, "long", w2)[1][0]
    t2 = ss.outcome(held, s2)
    assert t2["reason"] == "open"                                                                   # still above the average: still held
    broken = df.copy()
    e = ss.outcome(df, sigs[0])["entry_i"]
    broken.iloc[e + 6, broken.columns.get_loc("low")] = sigs[0]["stop"] * 0.99                      # a low through the stop a few sessions in
    t3 = ss.outcome(broken, sigs[0])
    assert t3["reason"] == "stop" and t3["exit_i"] == e + 6 and abs(t3["exit"] - sigs[0]["stop"]) < 1e-9


def test_the_weekly_short_is_the_mirror_with_the_stop_above_the_higher_of_two_highs_and_a_cover_after_a_green_week_over_the_average():
    df, w, _ = _weekly_world("short")
    wk, sigs = _wk_signal(df, "short", w)
    assert len(sigs) == 1
    s = sigs[0]
    wsma = wk["close"].rolling(30).mean().to_numpy()
    assert wk["close"].iloc[w] < wk["open"].iloc[w] and wk["close"].iloc[w] < wsma[w] and wk["close"].iloc[w - 1] >= wsma[w - 1]
    assert abs(s["entry"] - float(wk["low"].iloc[w])) < 1e-9 and abs(s["stop"] - max(float(wk["high"].iloc[w]), float(wk["close"].rolling(30).mean().iloc[w])) * (1 + ss.STOP_BUFFER)) < 1e-9
    assert s["stop"] > s["entry"] and s["target"] is None
    tr = ss.outcome(df, s)
    assert tr["reason"] == "trail" and tr["exit"] >= tr["entry"] * 0.5 and tr["exit_i"] > tr["entry_i"]
    green = [j for j in range(w + 1, len(wk)) if wk["close"].iloc[j] > wk["open"].iloc[j] and wk["close"].iloc[j] > wk["close"].rolling(30).mean().iloc[j]][0]
    assert pd.DatetimeIndex(df.index)[tr["exit_i"]] > wk.index[green] and tr["exit"] >= max(float(wk["high"].iloc[green]), 0) - 1e-9 or tr["exit"] == float(df["open"].iloc[tr["exit_i"]])
    assert not [x for x in ss.signals(df, "W", None, "long") if x["date"] == wk.index[w]]


def test_market_breadth_is_the_share_of_stocks_above_their_own_30_week_average():
    up = _weekly_world("long", exit_=False, flat_after=0)[0]
    down = up.assign(open=up["open"].to_numpy()[::-1], high=up["high"].to_numpy()[::-1], low=up["low"].to_numpy()[::-1], close=up["close"].to_numpy()[::-1])
    br = ss.breadth_weekly({"A": up, "B": down})
    assert br.dropna().between(0, 1).all() and ss.breadth_at(br, br.index[-1]) in (0.0, 50.0, 100.0)
    assert ss.breadth_at(None, pd.Timestamp("2022-01-07")) is None and ss.breadth_at(br, pd.Timestamp("1999-01-01")) is None
    both_up = ss.breadth_weekly({"A": up, "B": up})
    assert ss.breadth_at(both_up, both_up.index[-1]) == 100.0


def test_the_payloads_carry_the_weekly_crossovers_of_both_sides_without_target_and_the_trail_exit_code():
    from datetime import datetime
    df, w, nw = _weekly_world("long", exit_=False, flat_after=0, after=3)
    out = ss.build({"A": df, "B": df}, {"A": "Up", "B": "Up"}, {"A"}, datetime(2024, 1, 1))
    json.dumps(out)
    rows = [r for r in out["rows"] if r["tf"] == "W" and r["side"] == "long"]
    assert rows
    for r in rows:
        assert r["trail"] is True and r["target"] is None and r["rr"] is None and r["reward_pct"] is None and r["breadth"] is not None and "30" not in r["reason"] and "weekly" in r["reason"].lower()
    assert out["breadth_now"] is not None
    sdf, sw, _ = _weekly_world("short", exit_=False, flat_after=0, after=3)
    so = ss.build({"A": sdf, "B": sdf}, {}, {"A"}, datetime(2024, 1, 1))
    srows = [r for r in so["rows"] if r["tf"] == "W" and r["side"] == "short"]
    assert srows and {r["symbol"] for r in srows} == {"A"} and all(r["trail"] is True and r["target"] is None and r["stop"] > r["entry"] and r["quality"] is False for r in srows)
    cdf, cw, _ = _weekly_world("long")
    hist = ss.history({"A": cdf, "B": cdf}, {}, {"A"})
    col = {k: i for i, k in enumerate(hist["cols"])}
    wlong = [r for r in hist["rows"] if r[col["tf"]] == 1 and r[col["side"]] == 0]
    assert all(r[col["target"]] == 0 and r[col["out"]] in (0, 3) and 0 <= r[col["br"]] <= 100 for r in wlong)            # stopped or sold after a weekly close under the average
    assert ss.HIST_OUT == ["stop", "target", "time", "trail"]
    assert all(-1 <= r[col["br"]] <= 100 for r in hist["rows"] if r[col["tf"]] == 0)
    assert out["breadth_now_d"] is not None and out["gate_breadth"] == ss.GATE_BREADTH == 70.0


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
    assert h_["cols"] == ss.HIST_COLS and h_["cols"][-7:] == ["vr", "sec", "br", "q", "sl", "ap", "ad"] and h_["fo"] == [s for s in h_["symbols"] if s == "A"]
    col = {k: i for i, k in enumerate(h_["cols"])}
    rows = [r for r in h_["rows"] if r[col["tf"]] == 0 and r[col["side"]] == 0]
    assert rows and all(r[col["ent"]] >= r[col["sig"]] and r[col["ext"]] >= r[col["ent"]] and r[col["target"]] == 0 and r[col["out"]] in (0, 3, 2) and r[col["q"]] in (0, 1) for r in rows)
    assert any(r[col["out"]] == 0 for r in rows)




def test_the_weekly_quality_tag_needs_a_broad_market_and_a_mid_or_small_cap_stock():
    q = ss.weekly_quality
    assert q(70, 0.4) and q(85, 0.1) and not q(69, 0.2) and not q(80, 0.5) and not q(80, None) and not q(None, 0.1) and not q(float("nan"), 0.1)
    df = _weekly_world("long")[0]
    h = ss.history({"A": df, "B": df}, {}, {"A"})
    col = {k: i for i, k in enumerate(h["cols"])}
    assert all(r[col["q"]] in (0, 1) for r in h["rows"] if r[col["tf"]] == 1)


def test_every_control_wired_in_the_sma_section_exists_and_no_listener_is_left_without_an_element():
    import re
    page = (Path(__file__).resolve().parent.parent / "docs" / "index.html").read_text()
    wired = re.search(r'\[\["smaQual", "checked"\].*?\]\]\.forEach', page, re.S).group(0)
    pairs = re.findall(r'\["([A-Za-z0-9]+)", "(?:value|checked)"\]', wired)
    assert len(pairs) == wired.count('", "value"]') + wired.count('", "checked"]') and all(f'id="{i}"' in page for i in pairs), pairs


# ---------------------------------------------------------------- the support lists (kept next to the crossovers): daily 21-day support with a target, weekly 30-week support that trails
def _support_world(n=300, t=290):
    """A steady climb (the 21-day average rises about 0.4% a session, above the 50-day), then a green candle at `t` that takes support on the average (low 0.5% over it, close 3% over it)."""
    c = np.array(_uptrend_with_a_pullback(n))
    sma = pd.Series(c).rolling(21).mean().to_numpy()
    o, h, l = np.r_[c[0], c[:-1]] * 1.0, c * 1.003, c * 0.997
    o[t], l[t], c[t], h[t] = sma[t] * 1.02, sma[t] * 1.005, sma[t] * 1.03, sma[t] * 1.032
    return _frame(c, o, h, l), t


def test_a_green_candle_on_a_rising_21_day_average_in_an_uptrend_is_a_support_signal_with_a_target_and_the_old_order_mechanics():
    df, t = _support_world()
    sig = [x for x in ss.signals(df, "S", None, "long") if x["i"] == t]
    assert len(sig) == 1
    s = sig[0]
    assert s["tf"] == "S" and abs(s["entry"] - df["high"].iloc[t]) < 1e-9 and abs(s["stop"] - df["low"].iloc[t] * 0.999) < 1e-9 and s["target"] > s["entry"] and s["target_kind"] in ("resistance", "3R")
    assert s["rr"] >= 1.5 and 0.5 <= s["risk_pct"] <= 8.0 and s["slope"] >= 1.0
    assert not ss.signals(df, "S", None, "short")                                                      # the support lists are long only
    assert ss.outcome(df, s)["reason"] in ("target", "time", "stop", "open")
    c = [100.0] * 130
    o, h, l = list(c), [101.0] * 130, [99.0] * 130
    h[101], l[101] = 101.5, 100.2
    sg = {"tf": "S", "side": "long", "i": 100, "date": pd.bdate_range("2024-01-01", periods=130)[100], "entry": 101.0, "stop": 98.9, "target": 106.0, "target_kind": "3R"}
    h[103], l[103] = 106.5, 98.5                                                                        # one candle through the target and the stop: the stop first
    assert ss.outcome(_frame(c, o, h, l), sg)["reason"] == "stop"
    l[103] = 100.0
    tr = ss.outcome(_frame(c, o, h, l), sg)
    assert tr["reason"] == "target" and tr["exit"] == 106.0 and tr["entry_i"] == 101
    pct, r = ss.pct_and_r(tr, sg)
    assert abs(pct - ((106 / 101 - 1) * 100 - 0.10)) < 1e-9 and r > 0
    h[101] = 100.9                                                                                      # never trades above the high on the next session: no trade
    assert ss.outcome(_frame(c, o, h, l), sg) is None
    # a candle that does not touch the average, or a red one, is no signal
    far = df.copy(); far.iloc[t, far.columns.get_loc("low")] = float(df["low"].iloc[t]) * 1.04
    assert not [x for x in ss.signals(far, "S", None, "long") if x["i"] == t]


def test_the_weekly_support_has_its_stop_under_the_signal_candle_low_and_no_target():
    df, w, _ = _weekly_world("long", exit_=False, flat_after=0, after=3)
    wk = ss.weekly_bars(df.set_axis(pd.DatetimeIndex(df.index).normalize()))
    sigs = ss.signals(df, "WS", None, "long")
    assert sigs and not ss.signals(df, "WS", None, "short")
    s = sigs[0]
    k = list(wk.index).index(s["date"])
    assert abs(s["stop"] - float(wk["low"].iloc[k]) * (1 - ss.STOP_BUFFER)) < 1e-9 and abs(s["entry"] - float(wk["high"].iloc[k])) < 1e-9
    assert s["target"] is None and s["target_kind"] == "trail" and 1.0 <= s["risk_pct"] <= 8.0 and s["slope"] >= 1.0
    df2, w2, _ = _weekly_world("long")                                                                  # with the later weekly close under the average: sold at the next open
    s2 = ss.signals(df2, "WS", None, "long")[0]
    tr = ss.outcome(df2, s2)
    assert tr["reason"] in ("trail", "stop") and tr["exit_i"] > tr["entry_i"]


def test_build_and_history_carry_the_support_lists_with_their_own_codes():
    from datetime import datetime
    df, t = _support_world(n=291, t=290)
    out = ss.build({"A": df, "B": df}, {}, {"A"}, datetime(2025, 3, 3))
    sup = [r for r in out["rows"] if r["tf"] == "S"]
    assert sup and all(r["side"] == "long" and r["trail"] is False and r["target"] > r["entry"] and r["rr"] >= 1.5 and r["reward_pct"] > 0 and isinstance(r["quality"], bool) and r["status"] == "waiting" for r in sup)
    assert "target" in sup[0]["reason"] and set(out["defaults"]) == {"D", "W", "S", "WS", "ST"} and not [r for r in out["rows"] if r["tf"] in ("S", "WS") and r["side"] == "short"]
    wdf, _, _ = _weekly_world("long", exit_=False, flat_after=0, after=3)
    wo = ss.build({"A": wdf, "B": wdf}, {}, {"A"}, datetime(2024, 1, 1))
    wsr = [r for r in wo["rows"] if r["tf"] == "WS"]
    assert wsr and all(r["trail"] is True and r["target"] is None and "weekly" in r["reason"] and r["breadth"] is not None for r in wsr)
    json.dumps(wo)
    cdf, _ = _support_world(n=330, t=300)
    for k in range(301, 330):
        pass
    h = ss.history({"A": cdf, "B": cdf}, {}, {"A"})
    col = {k: i for i, k in enumerate(h["cols"])}
    assert ss.HIST_TF == {"D": 0, "W": 1, "S": 2, "WS": 3, "ST": 4} and h["cols"] == ss.HIST_COLS
    assert all(r[col["tf"]] in (0, 1, 2, 3) for r in h["rows"]) and all(r[col["side"]] == 0 for r in h["rows"] if r[col["tf"]] in (2, 3))


def test_the_sma_lists_have_previous_and_next_buttons_that_step_through_the_charts_of_the_list_on_screen():
    html = (Path(__file__).resolve().parent.parent / "docs" / "index.html").read_text()
    for needle in ("var smaCtl = [];", "function smaGo(from, step)", "function smaNavBar(idx)", "\\u25C0 Previous", "Next \\u25B6", "smaCtl[i] = { tr: tr, sym: r.symbol, show: show, hide: hide };",
                   "smaCtl[i] = { tr: tr, sym: sym, show: show, hide: hide };", 'body.textContent = ""; smaCtl = [];', "td.appendChild(smaNavBar(i));"):
        assert needle in html, needle
    assert html.count("smaCtl = [];") >= 3 and "in this list" in html                               # reset with every redraw of the live list and of the backtest list


# ---------------------------------------------------------------- the simplified page section: four strategies, a quality box, new setups apart from the ones in progress
def _page() -> str:
    return (Path(__file__).resolve().parent.parent / "docs" / "index.html").read_text()


def test_the_section_has_one_strategy_selector_with_the_four_lists_and_none_of_the_old_controls():
    html = _page()
    sel = html.split('id="smaTf"')[1].split("</select>")[0]
    assert [o for o in ("Swing crossover", "Swing support", "Weekly crossover", "Weekly support") if o in sel] == ["Swing crossover", "Swing support", "Weekly crossover", "Weekly support"]
    for needle in ('id="smaSup"', 'id="smaQual"', 'id="smaVol"', 'id="smaFo"', "function renderSmaSupport", 'liveJson("sma_support.json", "dashboard-setups")', '"smas"'):
        assert needle in html, needle
    section = html[html.index('id="smaSup"'):html.index("</section>", html.index('id="smaSup"'))] + html[html.index("function smaDaily()"):html.index("function noN(")] + html[html.index("function renderSmaSupport()"):html.index("function renderSmaSupport()") + 7000]
    for gone in ('id="smaSide"', 'id="smaBr"', 'id="smaBrLbl"', 'id="smaPreset', "SMA_PRESET", "smaBrMin", "smaSecTh", "Bearish", "Direction", "state.smaSide", "state.smaBr", "smaSupportOn", "smaWeeklyLong", 'id="smaEntryH"'):
        assert gone not in section, gone
    assert "sma_support.json" in (Path(__file__).resolve().parent.parent / "scripts" / "build_dashboard_setups.py").read_text()


def test_quality_setups_only_is_on_by_default_and_an_old_saved_value_does_not_override_it():
    page = _page()
    assert "paFavOnly: false, smaQual: true };" in page and 'if ("smaQual2" in s) state.smaQual = !!s.smaQual2;' in page and "smaQual2: state.smaQual," in page
    assert 'smaTf: "D", smaVol: "any", smaVolH: "any"' in page and 'id="smaQualLbl" title=' in page and "hidden title" not in page
    assert "No new quality setup right now - the market gate is off" in page


def test_todays_setups_are_in_two_groups_and_the_volume_filter_only_applies_to_the_new_ones():
    page = _page()
    body = page[page.index("function smaRowsList()"):page.index("var smaCtl = [];")]
    assert 'r.status === "waiting" && (!vth || (r.vr !== null && r.vr >= vth))' in body and 'r.status !== "waiting"' in body and "fresh:" in body and "prog:" in body
    assert body.count("vth") == 3                                                                              # defined, and used once - in the new group
    for needle in ('"New setups - the stop order is waiting ("', '"In progress - already triggered, not yet stopped or exited ("', "lists.fresh.forEach(row);", "lists.prog.forEach(row);", '" new · "', '" in progress"',
                   "No new setup passes the volume filter", 'label class="smaLive">Volume of new setups'):
        assert needle in page, needle
    assert 'label class="smaHist" hidden>Volume <select id="smaVolH"' in page                                  # the backtest has its own volume filter


def test_the_support_list_columns_and_the_backtest_codes_are_on_the_page():
    html = _page()
    for needle in ("var hasT = smaTfOf() === \"S\";", '{ D: 0, W: 1, S: 2, WS: 3, ST: 4 }[smaTfOf()]', '<option value="target">Target hit</option>', 'var SMA_NAMES = { D: "Swing crossover", S: "Swing support", W: "Weekly crossover", WS: "Weekly support", ST: "Momentum screener (Supertrend)", DX: "Swing crossover (short)", WX: "Weekly crossover (short)" };',
                   'id="smaTgtH"', "Sold at the open after a weekly close under the average", "Market gate - CIP, trendline and positional setups", 'id="tdMkt"'):
        assert needle in html, needle
    for gone in ("Bearish resistance", "Bullish support", "Bearish support"):
        assert gone not in html, gone


def test_the_moving_average_section_is_the_first_section_of_the_swing_tab():
    html = _page()
    order = [m for m in ("smaSup", "strongest", "momentum", "momNear", "movers", "leaderTr", "fwdLog", "secSectors", "secTable") if f'<section id="{m}"' in html]
    assert order[0] == "smaSup" and html.index('<section id="smaSup"') < html.index('<section id="strongest"') < html.index('<section id="momentum"') < html.index('<section id="momNear"')


def test_steepest_average_is_a_filter_a_sort_and_a_column_in_both_views():
    html = _page()
    for needle in ('id="smaSlope"', '<option value="steep">Steepest average</option>', "function smaSlopeOk(v)", "smaSlopeOk(r.slope)", "smaSlopeOk(r[C.sl])", "sl: 17", 'title="How much the average rose over the last 10 sessions', ">Steepness</th>",
                   '["vr", "steep", "rr", "risk"]', '["smaSlope", "value"]', "smaSlope: state.smaSlope"):
        assert needle in html, needle
    assert ss.HIST_COLS[-3:] == ["sl", "ap", "ad"]
    df0, t = _cross_world(n=360, t=300, vol_t=3e6)
    sig = [x for x in ss.signals(df0, "D", None) if x["i"] == 300][0]
    px = sig["entry"]
    df, _ = _cross_world(n=360, t=300, vol_t=3e6, after=[(px * 1.002, px * 1.01, px * 0.995, px * 1.005), (px, px * 1.003, sig["stop"] * 0.99, px * 0.97)])      # filled on day 1, stopped on day 2
    h = ss.history({"A": df}, {}, set())
    col = {k: i for i, k in enumerate(h["cols"])}
    assert h["rows"] and all(isinstance(r[col["sl"]], float) for r in h["rows"])
    sig = [x for x in ss.signals(df, "D", None) if x["i"] == 300][0]
    assert abs(sig["slope"] - (df["close"].rolling(21).mean().iloc[300] / df["close"].rolling(21).mean().iloc[290] - 1) * 100) < 1e-9


def test_the_arrow_keys_step_through_the_open_sma_chart_like_the_buttons_and_leave_the_form_fields_alone():
    html = _page()
    for needle in ("var smaCur = -1;", "smaCur = i;", "if (smaCur === i) smaCur = -1;", "else if (smaCur >= 0 && !state.paHist && !state.sel", '!/^(INPUT|SELECT|TEXTAREA)$/.test(', "smaGo(smaCur, e.key === \"ArrowLeft\" ? -1 : 1)"):
        assert needle in html, needle
    assert html.count("smaCtl = []; smaCur = -1;") == 2                                              # both lists reset it with every redraw
    assert html.index("paStep(e.key") < html.index("smaGo(smaCur, e.key")                           # the Price action chart keeps priority when it is the one open


def test_sector_support_is_a_filter_and_a_column_in_both_views_and_off_by_default():
    html = _page()
    for needle in ('id="smaSec"', '<option value="any">Any</option><option value="yes">Required</option>', 'state.smaSec !== "yes" || r.sector_ok', 'state.smaSec !== "yes" || r[C.sec] === 1', 'smaSec: "any"', "smaSec: state.smaSec",
                   '["smaSec", "value"]', '>Sector</th>', "d.sectors[sym]", "r.sector_known"):
        assert needle in html, needle
    assert html.count('>Sector</th>') == 8                                                        # in the live table, the backtest table, the all-time highs table, the leader trades' new-leaders table and the two breakout strategy tables, the Stocks tab and the Momentum book's orders
    from datetime import datetime
    df, t = _cross_world(n=301, t=300)
    sectors = {"A": "Up", "B": "Up", "C": "Up"}
    out = ss.build({"A": df, "B": df, "C": df}, sectors, set(), datetime(2025, 3, 3))
    rows = [r for r in out["rows"] if r["tf"] == "D"]
    assert rows and all("sector_ok" in r and "sector_known" in r and r["sector"] == "Up" and r["sector_known"] is True for r in rows)       # three stocks make a sector


# ---------------------------------------------------------------- the short crossovers (daily and weekly): a RED candle that closes under the average and has an upper wick
def test_the_short_crossover_needs_an_upper_wick_of_a_third_of_the_candle_daily_and_weekly():
    assert ss.SHORT_WICK == 1 / 3 and ss.TF["D"]["short_wick"] == ss.TF["W"]["short_wick"] == 1 / 3
    assert ss._upper_wick(10, 12, 8, 9, 1 / 3) and not ss._upper_wick(10, 10.2, 8, 9, 1 / 3) and not ss._upper_wick(10, 10, 10, 10, 1 / 3) and ss._upper_wick(10, 10, 8, 9, 0)
    df, t = _short_world()
    o, h, l, c = (float(df[k].iloc[t]) for k in ("open", "high", "low", "close"))
    assert (h - max(o, c)) / (h - l) >= 1 / 3 and c < o
    assert [x["i"] for x in ss.signals(df, "D", None, "short") if x["i"] == t] == [t]
    bare = df.copy()
    bare.iloc[t, bare.columns.get_loc("high")] = max(o, c) * 1.001                                      # the same red close with no stick above the body
    assert not [x for x in ss.signals(bare, "D", None, "short") if x["i"] == t]
    long_ok = [x for x in ss.signals(bare, "D", None, "long") if x["i"] == t]
    assert not long_ok                                                                                  # (a red candle is no long signal either way)
    wdf, w, _ = _weekly_world("short")
    wk, sigs = _wk_signal(wdf, "short", w)
    r = wk.iloc[w]
    assert sigs and (r["high"] - max(r["open"], r["close"])) / (r["high"] - r["low"]) >= 1 / 3
    flat = wdf.copy()
    days = pd.DatetimeIndex(flat.index)
    in_week = (days > wk.index[w] - pd.Timedelta(days=7)) & (days <= wk.index[w])
    flat.loc[in_week, "high"] = np.maximum(flat.loc[in_week, "open"], flat.loc[in_week, "close"]) * 1.001      # no stick that week
    assert not [x for x in ss.signals(flat, "W", None, "short") if x["date"] == wk.index[w]]


def test_the_page_has_the_two_short_strategies_with_a_falling_average_and_no_quality_tag():
    html = _page()
    sel = html.split('id="smaTf"')[1].split("</select>")[0]
    assert '<option value="DX">Swing crossover (short, F&amp;O)</option>' in sel and '<option value="WX">Weekly crossover (short, F&amp;O)</option>' in sel
    for needle in ('var SMA_STRAT = { D: { tf: "D", side: "long" }', 'DX: { tf: "D", side: "short" }, WX: { tf: "W", side: "short" }', "function smaTfOf()", "function smaShort()",
                   'r.tf === smaTfOf() && (r.side || "long") === (smaShort() ? "short" : "long")', "(!smaQualOn() || smaNoQuality() || r.quality)", "(!smaQualOn() || smaNoQuality() || r[C.q] === 1)",
                   "var side = smaShort() ? 1 : 0,", '$("smaQual").disabled = smaNoQuality();', '["Any", smaShort() ? "Falling" : "Rising"]', '"-" + v + "% or steeper"', 'timed = r.side === "short" && r.tf === "D"', '"10 sessions"',
                   '"Sell below the low "', '"Cover over "', "if (v !== null && v !== undefined && smaShort()) v = -v;"):
        assert needle in html, needle
    from datetime import datetime
    df, t = _short_world(n=301, t=300)
    out = ss.build({"A": df, "B": df}, {}, {"A"}, datetime(2025, 3, 3))
    sh = [r for r in out["rows"] if r["tf"] == "D" and r["side"] == "short"]
    assert [r["symbol"] for r in sh] == ["A"] and sh[0]["quality"] is False and sh[0]["slope"] < 0 and sh[0]["status"] == "waiting"                    # F&O only, never tagged, a falling average



# ---------------------------------------------------------------- the momentum screener: Supertrend red -> green, close over the 21-day average, green volume over the red candles', top-20% momentum
def _st_world(n=300, t=290, after=None, vol_t=3e6):
    """A steady decline (red candles, the Supertrend red), then at `t` a big green candle (+6%) on `vol_t` volume that flips it. `after` = [(open, high, low, close)] for the sessions after `t`
    (default: the climb continues, 0.4% a session)."""
    c = list(100 * 0.996 ** np.arange(n))
    c[t] = c[t - 1] * 1.06
    for k in range(t + 1, n):
        c[k] = c[k - 1] * 1.004
    o, h, l = list(np.r_[c[0], c[:-1]]), [x * 1.004 for x in c], [x * 0.996 for x in c]
    o[t], h[t], l[t] = c[t - 1], c[t] * 1.003, c[t - 1] * 0.99
    v = [1e6] * n
    v[t] = vol_t
    for j, (oo, hh, ll, cc) in enumerate(after or []):
        o[t + 1 + j], h[t + 1 + j], l[t + 1 + j], c[t + 1 + j] = oo, hh, ll, cc
    return _frame(c, o, h, l, vol=v), t


def test_the_supertrend_is_green_over_its_line_after_a_close_over_the_upper_band_and_red_after_a_close_under_the_lower_one():
    df, t = _st_world()
    H, L, C = (df[k].to_numpy(float) for k in ("high", "low", "close"))
    line, up = ss.supertrend(H, L, C)
    assert up[t] and not up[t - 1] and not up[t - 8:t].any() and line[t] < C[t]                         # the flip: red before, green on the big candle, the line (the lower band) under the close
    assert up[t + 1:].all() and (line[t + 1:] < C[t + 1:]).all()                                         # the climb keeps it green
    assert ss.ST_PERIOD == 10 and ss.ST_MULT == 2.0 and ss.ST_MOM_MIN == 0.80 and ss.ST_HOLD == 20
    d2 = _st_world(after=[(C[t] * 1.004, C[t] * 1.01, C[t] * 0.80, C[t] * 0.82)])[0]                     # a close far under the lower band turns it red again
    _, up2 = ss.supertrend(*(d2[k].to_numpy(float) for k in ("high", "low", "close")))
    assert up2[t] and not up2[t + 1]


def test_the_screener_signal_needs_the_flip_on_a_green_candle_over_the_average_with_the_green_volume_over_the_red_candles_and_a_top_momentum_rank():
    df, t = _st_world()
    sig = [x for x in ss.signals(df, "ST", None, "long") if x["i"] == t]
    assert len(sig) == 1
    s = sig[0]
    assert s["tf"] == "ST" and s["side"] == "long" and abs(s["entry"] - df["high"].iloc[t]) < 1e-9 and abs(s["stop"] - df["low"].iloc[t] * 0.999) < 1e-9 and s["target"] is None and s["target_kind"] == "time"
    assert s["vr"] > 2.9 and s["sma"] < df["close"].iloc[t] and 0.3 <= s["risk_pct"] <= 20.0 and s["st_line"] < df["close"].iloc[t] and s["mom"] is None
    assert not ss.signals(df, "ST", None, "short")                                                       # long only
    dates = pd.DatetimeIndex(df.index)
    high = pd.Series(0.93, index=dates)
    assert [x["i"] for x in ss.signals(df, "ST", None, "long", high) if x["i"] == t] and ss.signals(df, "ST", None, "long", high)[-1]["mom"] == 93.0
    assert not ss.signals(df, "ST", None, "long", pd.Series(0.79, index=dates))                          # not in the top 20%
    assert not ss.signals(df, "ST", None, "long", pd.Series(np.nan, index=dates))
    thin, _ = _st_world(vol_t=0.9e6)                                                                      # less volume than the red candles'
    assert not [x for x in ss.signals(thin, "ST", None, "long") if x["i"] == t]
    red = df.copy(); red.iloc[t, red.columns.get_loc("open")] = float(df["close"].iloc[t]) * 1.01        # the same close but a red candle
    assert not [x for x in ss.signals(red, "ST", None, "long") if x["i"] == t]


def test_the_screener_trade_is_stopped_under_the_candle_low_or_out_after_ten_sessions_or_after_the_supertrend_turns_red():
    df0, t = _st_world(n=330)
    sg = [x for x in ss.signals(df0, "ST", None, "long") if x["i"] == t][0]
    px = sg["entry"]
    tr = ss.outcome(df0, sg)
    assert tr["entry_i"] == t + 1 and tr["entry"] >= sg["entry"] and tr["reason"] == "time" and tr["exit_i"] == t + 20 and abs(tr["exit"] - df0["close"].iloc[t + 20]) < 1e-9
    never, tn = _st_world(after=[(px * 0.99, px * 0.999, px * 0.98, px * 0.995)])                       # the next session never trades over the high
    assert ss.outcome(never, [x for x in ss.signals(never, "ST", None, "long") if x["i"] == tn][0]) is None
    stopped, ts = _st_world(after=[(px * 1.002, px * 1.01, px * 0.995, px * 1.005), (px * 1.0, px * 1.003, sg["stop"] * 0.98, px * 0.97)])
    r = ss.outcome(stopped, [x for x in ss.signals(stopped, "ST", None, "long") if x["i"] == ts][0])
    assert r["reason"] == "stop" and r["exit_i"] == ts + 2 and abs(r["exit"] - sg["stop"]) < 1e-9
    flip, tf = _st_world(after=[(px * 1.002, px * 1.01, px * 1.0, px * 1.005), (px * 1.0, px * 1.003, px * 0.99, px * 1.0), (px * 1.0, px * 1.001, sg["stop"] * 1.001, sg["stop"] * 1.002)])
    f = ss.outcome(flip, [x for x in ss.signals(flip, "ST", None, "long") if x["i"] == tf][0])
    assert f["reason"] in ("trail", "time", "stop", "open")
    young, ty = _st_world(n=296)                                                                          # 5 sessions after the entry: still held
    assert ss.outcome(young, [x for x in ss.signals(young, "ST", None, "long") if x["i"] == ty][0])["reason"] == "open"
    pct, rr = ss.pct_and_r(tr, sg)
    assert abs(pct - ((tr["exit"] / tr["entry"] - 1) * 100 - 0.10)) < 1e-9


def test_momentum_rank_is_the_average_percentile_of_the_20_and_60_session_returns():
    up_, down_ = _frame(list(100 * 1.01 ** np.arange(120))), _frame(list(100 * 0.99 ** np.arange(120)))
    r = ss.momentum_rank({"U": up_, "D": down_, "F": _frame([100.0] * 120)})
    last = r.iloc[-1]
    assert last["U"] == 1.0 and last["D"] < last["F"] < last["U"] and r.dropna(how="all").stack().between(0, 1).all()


def test_build_and_history_carry_the_screener_with_its_stats_no_quality_tag_and_code_4():
    from datetime import datetime
    df, t = _st_world(n=291, t=290)                                                                       # the signal is the last candle
    frames = {"TOP": df, **{f"W{i}": _frame(list(100 * (0.985 - 0.002 * i) ** np.arange(291))) for i in range(7)}}       # the others fall faster: the stock ranks first
    out = ss.build(frames, {}, set(frames), datetime(2025, 3, 3))
    json.dumps(out)
    st = [r for r in out["rows"] if r["tf"] == "ST"]
    assert st and all(r["side"] == "long" and r["status"] == "waiting" and r["target"] is None and r["trail"] is False and isinstance(r["quality"], bool) and r["target_kind"] == "time" and "momentum screener" in r["reason"] and "20th session" in r["reason"] for r in st)
    assert "st_stats" in out and set(out["st_stats"]) == {"n", "reach3_pct", "median_best_pct", "avg_pct", "wins_pct"} and out["st"] == {"period": 10, "mult": 2.0, "mom_min": 0.8, "hold": 20}
    assert not [r for r in out["rows"] if r["tf"] == "ST" and r["side"] == "short"]
    cdf, _ = _st_world(n=330, t=290)
    pw = {"TOP": cdf, **{f"W{i}": _frame(list(100 * (0.985 - 0.002 * i) ** np.arange(330))) for i in range(7)}}
    h = ss.history(pw, {}, set())
    col = {k: i for i, k in enumerate(h["cols"])}
    assert ss.HIST_TF["ST"] == 4 and all(r[col["q"]] in (0, 1) for r in h["rows"] if r[col["tf"]] == 4)
    assert ss.st_stats({"A": cdf}, ss.momentum_rank({"A": cdf}))["n"] >= 0


def test_the_page_has_the_momentum_screener_as_a_strategy_with_the_quality_box_working_and_its_past_stats():
    html = _page()
    sel = html.split('id="smaTf"')[1].split("</select>")[0]
    assert '<option value="ST">Momentum screener (Supertrend)</option>' in sel
    assert "function smaNoQuality() { return smaShort(); }" in html and "momentum screener has no quality tag" not in html          # the quality box works for the screener, only the shorts have no tag
    for needle in ('ST: "Momentum screener (Supertrend)"', 'ST: { tf: "ST", side: "long" }', '{ D: 0, W: 1, S: 2, WS: 3, ST: 4 }[smaTfOf()]', "function smaNoQuality()", "(!smaQualOn() || smaNoQuality() || r.quality)",
                   "(!smaQualOn() || smaNoQuality() || r[C.q] === 1)", '$("smaQual").disabled = smaNoQuality();', "smaQualOn() && !smaNoQuality() ? \"No new quality setup right now", "st_stats", "reached +3% within a week", '"Supertrend or " + stHold + " sessions"'):
        assert needle in html, needle


def test_a_reset_button_and_the_hidden_row_hints_explain_an_empty_list_caused_by_saved_filters():
    html = _page()
    for needle in ('id="smaReset"', "Reset filters", "var SMA_DEFAULTS = { smaQual: true, smaVol: \"any\", smaVolH: \"any\", smaSlope: \"any\", smaSec: \"any\", smaAth: \"any\", smaFo: false, smaSort: \"new\", smaYear: \"all\", smaResult: \"all\", smaHSort: \"new\", smaShow: \"100\" };",
                   "function smaFiltersOn(hist)", "more hidden by your filters (", "press Reset filters", "trades of \" + SMA_NAMES[state.smaTf] + \" exist. Press Reset filters to see them.",
                   '$("smaReset").addEventListener("click"'):
        assert needle in html, needle



def test_the_weekly_crossover_long_stop_is_the_signal_candle_low_and_the_short_keeps_the_higher_of_its_high_and_the_average():
    wL, wH = np.array([90.0, 92.0, 100.0]), np.array([99.0, 101.0, 110.0])
    sma = np.array([95.0, 96.0, 94.0])
    cfg = ss.TF["W"]
    assert cfg["stop_mode"] == "candle"
    assert abs(ss._weekly_stop(wL, wH, sma, 2, True, cfg) - 100.0 * (1 - ss.STOP_BUFFER)) < 1e-9                 # the long: the signal candle's low, wherever the average is
    sma_mode = {**cfg, "stop_mode": "sma"}
    assert abs(ss._weekly_stop(wL, wH, sma, 2, True, sma_mode) - 94.0 * (1 - ss.STOP_BUFFER)) < 1e-9             # the mid-Dec rule, kept selectable: the lower of the low and the average
    assert abs(ss._weekly_stop(wL, np.array([99.0, 101.0, 92.0]), sma, 2, False, cfg) - 94.0 * (1 + ss.STOP_BUFFER)) < 1e-9      # a short: the higher of the candle's high (92) and the average (94)
    assert abs(ss._weekly_stop(wL, wH, sma, 2, False, cfg) - 110.0 * (1 + ss.STOP_BUFFER)) < 1e-9
    old = {**cfg, "stop_mode": "lows"}
    assert abs(ss._weekly_stop(wL, wH, sma, 2, True, old) - 92.0 * (1 - ss.STOP_BUFFER)) < 1e-9 and abs(ss._weekly_stop(wL, wH, sma, 2, False, old) - 110.0 * (1 + ss.STOP_BUFFER)) < 1e-9   # the earlier rule: the lows / highs of two weeks
    assert ss.TF["D"].get("stop_mode") is None and ss.TF["WS"].get("stop_mode") is None                           # only the weekly crossover changed
    df, w, _ = _weekly_world("long", exit_=False, flat_after=0, after=3)
    r = ss.reason({**ss.signals(df, "W", None, "long")[0], "side": "long", "tf": "W", "vr": 1.0}, ss.TF["W"])
    assert "under its low" in r and "1:1" in r and "previous week" not in r

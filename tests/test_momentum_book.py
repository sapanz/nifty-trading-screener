"""The Momentum book (signals/momentum_book.py -> momentum_book.json -> the Swing tab's first section)."""
from pathlib import Path

import numpy as np
import pandas as pd

from signals import momentum_book as mb


def _frame(closes, start="2023-01-02", gap_at=None, gap=0.10):
    c = np.asarray(closes, float)
    o = c.copy()
    idx = pd.bdate_range(start, periods=len(c))
    h, l = c * 1.01, c * 0.99
    df = pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "volume": np.full(len(c), 1000.0)}, index=idx)
    if gap_at is not None:                                                                       # a power gap: open 10% over the previous close, close near the high
        prev = df["close"].iloc[gap_at - 1]
        df.iloc[gap_at, :4] = [prev * (1 + gap), prev * (1 + gap) * 1.03, prev * (1 + gap) * 0.995, prev * (1 + gap) * 1.025]
        df.iloc[gap_at + 1:, :4] = df.iloc[gap_at + 1:, :4].to_numpy() * (df["close"].iloc[gap_at] / df["close"].iloc[gap_at + 1]) * np.linspace(1.005, 1.3, len(df) - gap_at - 1)[:, None]
    return df


def _ctx(frames, up=True):
    ctx = mb.context(frames)
    ctx["market_up"] = pd.Series(up, index=ctx["market_up"].index)
    return ctx


def test_a_power_gap_is_bought_above_the_gap_day_high_with_the_stop_under_its_low_and_held_on_the_20_day_ema():
    df = _frame(np.linspace(100, 110, 200), gap_at=150)
    frames = {"GAP": df, "FLAT": _frame(np.full(200, 50.0))}
    a = mb._arrays(df, "GAP", _ctx(frames))
    st = mb.setup_at(a, 150, "EP")
    assert st and st["kind"] == "EP" and abs(st["trigger"] - df["high"].iloc[150] * 1.001) < 1e-9 and abs(st["stop_ref"] - df["low"].iloc[150] * 0.999) < 1e-9
    tr = [t for t in mb.trades(a, "EP") if t["sig"] == 150]
    assert tr and tr[0]["ent"] == 151 and tr[0]["entry"] >= st["trigger"] - 1e-9 and tr[0]["stop"] >= tr[0]["entry"] * 0.9 - 1e-9
    assert mb.setup_at(mb._arrays(df, "GAP", _ctx(frames, up=False)), 150, "EP") is None                 # the market gate off: nothing
    off = mb.setup_at(mb._arrays(df, "GAP", _ctx(frames, up=False)), 150, "EP", gate=False)                  # ...but the live orders can still show it (marked "Gate off")
    assert off and off["trigger"] == st["trigger"] and off["stop_ref"] == st["stop_ref"]
    assert not [t for t in mb.trades(mb._arrays(df, "GAP", _ctx(frames, up=False)), "EP") if t["sig"] == 150]   # the backtest still never takes it


def test_the_stop_is_capped_and_never_closer_than_1_percent():
    st = {"stop_ref": 50.0, "max_stop": 8.0}
    assert abs(mb._stop(100.0, st) - 92.0) < 1e-9
    assert abs(mb._stop(100.0, {"stop_ref": 99.8, "max_stop": 8.0}) - 99.0) < 1e-9


def test_the_account_sizes_from_the_stop_caps_the_position_and_reports_the_months():
    df = _frame(np.linspace(100, 160, 300))
    frames = {"A": df}
    day = lambda i: int((df.index[i] - mb.EPOCH).days)                                                  # noqa: E731
    rows = [[0, 0, day(9), day(10), float(df["close"].iloc[10]), float(df["close"].iloc[10]) * 0.95, day(60), float(df["close"].iloc[60]), 1, 0.0, 50, None]]
    p = mb.portfolio(rows, ["A"], frames, settings={"risk": 1.0, "slots": 5, "max_pos": 10.0, "lev": 1.0})
    assert p["cagr"] > 0 and p["max_dd"] <= 0 and p["yearly"] and p["monthly"] and p["settings"]["max_pos"] == 10.0
    gain = (df["close"].iloc[60] / df["close"].iloc[10] - 1)
    assert abs(p["equity"][-1][1] - 100 * (1 + 0.10 * gain)) < 1.0                                       # 1% risk on a 5% stop wants 20%: capped at 10% of the account


def test_build_has_the_four_strategies_with_their_own_sizing_and_the_robust_range():
    frames = {"GAP": _frame(np.linspace(100, 110, 320), gap_at=200), "B": _frame(np.linspace(80, 120, 320)), "C": _frame(np.linspace(60, 70, 320))}
    d = mb.build(frames, {"GAP": "X", "B": "X", "C": "X"}, {"GAP"}, pd.Timestamp("2026-12-20"))
    assert d["order"] == ["PG", "MB", "VCP", "BOOK", "WK", "ATH"] and d["cols"] == mb.COLS
    for k in d["order"]:
        v = d["strategies"][k]
        assert {"setups", "held", "rows", "portfolio", "settings", "name", "kinds"} <= set(v) and v["settings"]["rate"] == 15.0
    assert d["strategies"]["PG"]["settings"]["risk"] == 3.0 and d["strategies"]["PG"]["settings"]["lev"] == 2.0 and d["strategies"]["BOOK"]["settings"]["lev"] == 1.0
    assert all(r[1] == 0 for r in d["strategies"]["PG"]["rows"])                                         # the Power Gap view holds only episodic pivots
    p = d["strategies"]["PG"]["portfolio"]
    if p:
        assert p["robust"]["runs"] == mb.ROBUST_RUNS and p["robust"]["cagr_min"] <= p["robust"]["cagr_median"] <= p["robust"]["cagr_max"]


def test_the_combined_book_takes_the_leaders_and_the_swing_crossover_trades():
    lead = {"cols": ["s", "sig", "ent", "entry", "stop", "ext", "exit", "out", "pct"], "symbols": ["A"], "rows": [[0, 8400, 8401, 100.0, 80.0, 8430, 110.0, 1, 9.9]]}
    sma = {"cols": ["s", "tf", "side", "sig", "ent", "entry", "stop", "target", "ext", "exit", "out", "pct", "r", "vr", "sec", "br", "q", "sl"], "symbols": ["A"],
           "rows": [[0, 0, 0, 8500, 8501, 50.0, 45.0, 0, 8520, 55.0, 3, 9.9, 1.0, 1.2, 1, 80, 1, 1.0], [0, 0, 0, 8600, 8601, 50.0, 45.0, 0, 8620, 55.0, 3, 9.9, 1.0, 1.2, 1, 80, 0, 1.0]]}
    ex = mb.extra_trades(lead, sma)
    assert [x["kind"] for x in ex] == ["LD", "SX"] and ex[1]["ent"] == 8501                              # only the quality swing crossover


def test_the_page_has_the_book_first_in_the_swing_tab_with_the_four_strategies():
    p = (Path(__file__).resolve().parent.parent / "docs" / "index.html").read_text()
    assert p.index('id="bookSec"') < p.index('id="smaSup"')
    for needle in ('<option value="PG">Power Gap</option>', '<option value="MB">Momentum burst</option>', '<option value="VCP">Tight-base breakout</option>', '<option value="BOOK">Combined book</option>',
                   "function renderBook()", "function bkChart(", "function bkShares(", 'liveJson("momentum_book.json", "dashboard-setups")', 'name === "momentum_book.json" ? "book"',
                   'id="bkCopy"', 'id="bkMonthRows"', '$("bookSec").hidden = true', "renderBook(); renderSmaSupport();"):
        assert needle in p, needle
    b = (Path(__file__).resolve().parent.parent / "scripts" / "build_dashboard_setups.py").read_text()
    assert "momentum_book.build(frames, sectors, fo" in b and 'OUT_DIR / "momentum_book.json"' in b and "momentum_book.extra_trades(" in b


def test_the_charts_explain_the_setup_and_open_one_at_a_time_with_previous_next_and_the_arrow_keys():
    p = (Path(__file__).resolve().parent.parent / "docs" / "index.html").read_text()
    assert 'id="bkChartsBtn"' not in p and 'id="bkHeldAll"' not in p and "oc.show()" not in p                    # no charts open by default, no show / hide buttons
    for needle in ("function bkEquityChart(P0)", 'id="bkEquity"', "function bkGo(step)", "function bkNavBar(list, i)", "bkGo(e.key === \"ArrowLeft\" ? -1 : 1)", "return { svg: svg, why: why };",
                   '"Gap day +"', '"Flag "', '"Base "', '"Earlier range "', "60-day high", "position:sticky;left:0;width:"):
        assert needle in p, needle


def test_the_combined_book_takes_a_setup_only_with_volume_a_price_under_the_line_and_a_close_above_the_buy_level():
    c = np.array([100.0, 101.0, 106.0, 108.0, 110.0])
    a = {"c": c}
    base = {"kind": "MB", "sig": 1, "ent": 2, "entry": 102.0, "stop": 95.0, "ext": 4, "exit": 110.0, "out": 1, "pct": 0.0, "held": 2, "vr": 2.0}
    q = mb.quality_close(a, base)
    assert q and q["entry"] == 106.0 and abs(q["pct"] - ((110.0 / 106.0 - 1) * 100 - mb.COST_PCT)) < 1e-9          # bought at the breakout day's close
    assert mb.quality_close(a, {**base, "vr": 1.2}) is None                                                         # not enough volume
    assert mb.quality_close(a, {**base, "vr": None}) is None
    assert mb.quality_close({"c": c * 12}, {**base, "entry": 1224.0, "stop": 1140.0, "exit": 1320.0, "vr": 2.0})                 # no price line any more: a Rs 1,000+ stock counts
    assert mb.quality_close(a, {**base, "entry": 107.0}) is None                                                    # closed back under the buy level
    assert mb.quality_close(a, {**base, "ext": 2}) is None                                                          # out on the entry day
    assert mb.STRATS["BOOK"].get("quality") is False and not mb.STRATS["PG"].get("quality") and mb.QUALITY == {"vol_min": 1.5, "price_max": None}


def test_the_page_shows_the_combined_books_close_entry_and_the_volume_needed():
    p = (Path(__file__).resolve().parent.parent / "docs" / "index.html").read_text()
    for needle in ('id="bkNeedTh"', '"Buy at the close if above"', "r.min_volume.toLocaleString", "var qual = !!S.quality"):    # shown only when the data says the rule is on
        assert needle in p, needle
    assert "bought AT THAT CLOSE" not in p                                                                          # the Combined book's volume rule is off again


def test_the_weekly_setups_read_completed_weeks_and_trade_on_daily_bars():
    up = list(np.linspace(100, 300, 330)) + [300.0, 302.0, 301.0, 303.0, 302.0, 301.0, 303.0, 302.0, 304.0, 303.0] + list(np.linspace(305, 360, 40))
    df = _frame(up)
    frames = {"UP": df, **{f"F{i}": _frame(np.full(380, 50.0 + i)) for i in range(60)}}
    ctx = _ctx(frames)
    a = mb._arrays(df, "UP", ctx)
    W = mb._weekly(df, "UP", ctx)
    assert len(W["wC"]) >= 70 and W["wd"][0].weekday() == 4 and (W["wk_of"][1:] >= W["wk_of"][:-1]).all()
    for kind in ("WMB", "WVCP"):
        for t in mb.weekly_trades(a, W, kind):
            assert W["wk_of"][t["ent"]] == W["wk_of"][t["sig"]] + 1                                   # filled in the week after the signal week
            assert t["entry"] > t["stop"] and t["out"] in (0, 1, 2) and t["ext"] >= t["ent"]
    assert mb.WEEKLY_PRICE_MAX is None and mb.STRATS["WK"]["kind"] == "WEEKLY" and "WMB" in mb.KINDS and "WVCP" in mb.KINDS


def test_the_page_has_the_weekly_view_with_weekly_charts():
    p = (Path(__file__).resolve().parent.parent / "docs" / "index.html").read_text()
    for needle in ('<option value="WK">Weekly setups</option>', "function bkWeeklyChart(raw, tr)", '"Buy above (all week)"', 'id="bkExitTh"', '(athr ? "30-week average" : "10-week EMA") + " - a weekly close under it sells the trade"',
                   '(spec.kind === "WMB" || spec.kind === "WVCP" || spec.kind === "ATHR") ? bkWeeklyChart(raw, spec)'):
        assert needle in p, needle


def test_orders_show_even_when_the_market_gate_is_off_marked():
    import inspect
    assert inspect.signature(mb.setup_at).parameters["gate"].default is True
    assert "gate" in inspect.signature(mb.weekly_setup_at).parameters
    p = (Path(__file__).resolve().parent.parent / "docs" / "index.html").read_text()
    for needle in ('"Gate off"', "r.gate_off", "Market gate off: the orders marked"):
        assert needle in p, needle


def test_the_weekly_setups_need_an_average_daily_range_of_3_percent():
    up = list(np.linspace(100, 300, 330)) + list(np.linspace(300, 360, 50))
    df = _frame(up)                                                                                  # the helper's bars range 2% a day (high 1% over, low 1% under)
    frames = {"UP": df, **{f"F{i}": _frame(np.full(380, 50.0 + i)) for i in range(60)}}
    W = mb._weekly(df, "UP", _ctx(frames))
    assert mb.WEEKLY_ADR_MIN == 3.0 and abs(W["adr"][-1] - (1.01 / 0.99 - 1) * 100) < 0.01
    assert all(mb.weekly_setup_at(W, k, kind) is None for k in range(45, len(W["wC"])) for kind in ("WMB", "WVCP"))   # a 2% mover never qualifies


def test_the_weekly_setups_are_gated_on_the_stocks_sector_not_the_market():
    up = list(np.linspace(100, 300, 330)) + list(np.linspace(300, 360, 50))
    df = _frame(up)
    frames = {"UP": df, **{f"F{i}": _frame(np.full(380, 50.0 + i)) for i in range(60)}}
    ctx = _ctx(frames, up=False)                                                                     # the market gate off everywhere
    on = pd.Series(True, index=pd.DatetimeIndex(df.index).normalize()); off = on & False
    assert mb.WEEKLY_GATE == "sector"
    assert all(mb._weekly(df, "UP", ctx, on)["mk"][45:]) and not any(mb._weekly(df, "UP", ctx, off)["mk"])
    assert not any(mb._weekly(df, "UP", ctx)["mk"])                                                    # without a sector gate it falls back to the market gate
    p = (Path(__file__).resolve().parent.parent / "docs" / "index.html").read_text()
    for needle in ('"Sector off"', "traded only while the stock's SECTOR is in an uptrend", "var wkGate = state.bkStrat === \"WK\""):
        assert needle in p, needle


def _ath_weeks(retest_low=98.0, retest_vol=2000.0, red=False, breadth=70.0, fail=False):
    """Hand-made weekly candles: a high of 100 at week 40, a base under it, a weekly close of 106 above it at week 70, a pullback week, then the retest candle at week 72."""
    n = 73
    o = np.full(n, 90.0); h = np.full(n, 92.0); l = np.full(n, 88.0); c = np.full(n, 91.0); v = np.full(n, 1000.0)
    h[40] = 100.0
    o[70], h[70], l[70], c[70] = 92.0, 107.0, 91.0, 106.0
    o[71], h[71], l[71], c[71] = 106.0, 106.5, 99.0, 99.5 if not fail else 85.0
    o[72], h[72], l[72], c[72] = (101.0, 104.0, retest_low, 103.0) if not red else (104.0, 104.5, retest_low, 101.0)
    v[72] = retest_vol
    return {"wO": o, "wH": h, "wL": l, "wC": c, "wV": v, "ph": np.maximum.accumulate(np.r_[-np.inf, h[:-1]]), "br": np.full(n, breadth)}


def test_the_ath_retest_needs_a_green_higher_volume_candle_near_the_old_high_after_a_weekly_close_above_it():
    st = mb.ath_setup_at(_ath_weeks(), 72)
    assert st and st["kind"] == "ATHR" and st["level"] == 100.0 and st["brk"] == 70 and abs(st["trigger"] - 104.0 * 1.001) < 1e-9 and abs(st["stop"] - 98.0 * 0.999) < 1e-9
    assert mb.ath_setup_at(_ath_weeks(retest_vol=900.0), 72) is None                  # less volume than the week before
    assert mb.ath_setup_at(_ath_weeks(red=True), 72) is None                           # a red candle
    assert mb.ath_setup_at(_ath_weeks(retest_low=89.0), 72) is None                    # the low 11% under the old high: not near it
    assert mb.ath_setup_at(_ath_weeks(fail=True), 72) is None                          # the breakout failed (a close 15% under the old high)
    assert mb.ath_setup_at(_ath_weeks(breadth=40.0), 72) is None and mb.ath_setup_at(_ath_weeks(breadth=40.0), 72, gate=False)   # the market-breadth gate
    assert mb.ATH["near"] == 0.09 and mb.ATH["breadth"] == 60.0 and mb.STRATS["ATH"]["kind"] == "ATHR" and "ATHR" in mb.KINDS


def test_the_page_has_the_ath_retest_view():
    p = (Path(__file__).resolve().parent.parent / "docs" / "index.html").read_text()
    for needle in ('<option value="ATH">ATH retest (weekly)</option>', '["PG", "MB", "VCP", "BOOK", "WK", "ATH"]', "ATH: \"ATH retest (weekly chart)", 'spec.kind === "ATHR"',
                   'var athr = tr.kind === "ATHR";', "line(athr ? s30 : e10", "d.ath_breadth"):
        assert needle in p, needle

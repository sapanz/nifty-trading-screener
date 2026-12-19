"""The All-time highs breakout strategy (signals/ath_breakout.py -> ath_breakout.json -> the page's Breakout strategy view)."""
from pathlib import Path

import numpy as np
import pandas as pd

from signals import ath_breakout as ab


def _frame(closes, start="2020-01-06"):
    c = np.asarray(closes, float)
    idx = pd.bdate_range(start, periods=len(c))
    return pd.DataFrame({"open": c, "high": c * 1.005, "low": c * 0.995, "close": c, "volume": np.full(len(c), 1000.0)}, index=idx)


def _story():
    """A climb to a high at session 299, a 40-session flat base just under it, a breakout at 340, a run, then a slide that ends with weekly closes under the 30-week average."""
    up = list(np.linspace(100, 200, 300))
    base = [196.0] * 40
    run = list(np.linspace(203, 260, 60))
    slide = list(np.linspace(258, 150, 80))
    return _frame(up + base + run + slide)


def _ctx(df, sector=True, breadth=0.7):
    idx = pd.DatetimeIndex(df.index).normalize()
    return pd.Series(sector, index=idx), pd.Series(breadth, index=idx)


def test_weekly_line_uses_only_completed_weeks():
    df = _frame(np.arange(1, 400, dtype=float))
    dates = pd.DatetimeIndex(df.index).normalize()
    line = ab.weekly_line(dates, df["close"].to_numpy(), 30)
    assert np.isnan(line[:150]).all()                                                         # 30 weeks are needed first
    wk = np.asarray(dates.to_period("W").astype(str))
    t = 300
    done = [df["close"].to_numpy()[i] for i in range(len(df)) if i < len(df) - 1 and wk[i] != wk[i + 1] and wk[i] < wk[t]]
    assert abs(line[t] - np.mean(done[-30:])) < 1e-9                                         # the average of the 30 weekly closes before this bar's week


def test_a_breakout_of_a_based_high_with_both_gates_is_bought_above_the_old_high_and_sold_after_a_weekly_close_under_the_line():
    df = _story()
    sec, br = _ctx(df)
    a = ab._stock(df, sec, br)
    tr = ab.stock_trades(a)
    assert len(tr) == 1
    t = tr[0]
    high = df["high"].iloc[:340].max()
    assert t["ent"] == 340 and t["sig"] == 339 and abs(t["high"] - high) < 1e-9 and abs(t["entry"] - max(df["open"].iloc[340], high * ab.TRIGGER)) < 1e-9
    assert t["out"] == 0 and a["exit_flags"][t["ext"] - 1] and abs(t["exit"] - df["open"].iloc[t["ext"]]) < 1e-9      # out at the open after the flagged week
    assert not a["exit_flags"][t["ent"]:t["ext"] - 1].any()                                                         # ... the FIRST weekly close under the line
    assert abs(t["pct"] - ((t["exit"] / t["entry"] - 1) * 100 - ab.COST_PCT)) < 1e-9 and t["line"] < t["entry"]


def test_no_trade_without_sector_support_without_a_broad_market_or_when_the_high_is_too_fresh():
    df = _story()
    for sector, breadth in ((False, 0.7), (True, 0.5)):
        sec, br = _ctx(df, sector, breadth)
        assert ab.stock_trades(ab._stock(df, sec, br)) == []
    fresh = _frame(list(np.linspace(100, 200, 300)) + [196.0] * 10 + list(np.linspace(203, 260, 60)))          # the high is only 10 sessions old at the breakout
    sec, br = _ctx(fresh)
    assert all(t["ent"] != 310 for t in ab.stock_trades(ab._stock(fresh, sec, br)))


def test_build_lists_setups_held_trades_and_the_compact_history():
    base = _frame(list(np.linspace(100, 200, 300)) + [196.0] * 40)                             # a stock sitting under a 40-session old high: a setup for tomorrow
    held = _frame(list(np.linspace(100, 200, 300)) + [196.0] * 40 + list(np.linspace(203, 240, 30)))   # broke out and still running
    done = _story()
    frames = {"BASE": base, "HELD": held, "DONE": done}
    sectors = {k: "Sec" for k in frames}
    import signals.sma_support as ss
    orig_f, orig_b = ss.sector_flags, ss.breadth_daily
    try:
        ss.sector_flags = lambda fr, se: {"Sec": {"d": pd.Series(True, index=pd.bdate_range("2019-01-01", periods=2000))}}
        ss.breadth_daily = lambda fr: pd.Series(0.7, index=pd.bdate_range("2019-01-01", periods=2000))
        d = ab.build(frames, sectors, {"HELD"}, pd.Timestamp("2026-12-19"))
    finally:
        ss.sector_flags, ss.breadth_daily = orig_f, orig_b
    assert d["cols"] == ab.COLS and d["market_ok"] is True and d["rules"]["base_min"] == ab.BASE_MIN and d["rules"]["weeks"] == 30
    assert [s["symbol"] for s in d["setups"]] == ["BASE"] and d["setups"][0]["trigger"] == round(base["high"].max() * ab.TRIGGER, 2) and d["setups"][0]["sector_ok"] is True
    assert [h["symbol"] for h in d["held"]] == ["HELD"] and d["held"][0]["fo"] is True and d["held"][0]["pnl_pct"] > 0
    c = {k: i for i, k in enumerate(d["cols"])}
    outs = {d["symbols"][r[c["s"]]]: r[c["out"]] for r in d["rows"]}
    assert outs == {"HELD": 1, "DONE": 0}


def test_the_page_has_the_breakout_strategy_view_and_the_build_publishes_it():
    p = (Path(__file__).resolve().parent.parent / "docs" / "index.html").read_text()
    for needle in ('id="athViewStrat"', 'id="athStrat"', 'id="athbSetRows"', 'id="athbHeldRows"', 'id="athbHistRows"', 'id="athbSecOnly"', "function renderAthb()", "function athbChart(", "function athbLine(",
                   'liveJson("ath_breakout.json", "dashboard-setups")', 'name === "ath_breakout.json" ? "athb"', "athbSecOnly: state.athbSecOnly", "Weekly close under the line"):
        assert needle in p, needle
    b = (Path(__file__).resolve().parent.parent / "scripts" / "build_dashboard_setups.py").read_text()
    assert "ath_breakout.build(frames, sectors, fo" in b and 'OUT_DIR / "ath_breakout.json"' in b

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location("research_intraday", Path(__file__).resolve().parent.parent / "scripts" / "research_intraday.py")
ri = importlib.util.module_from_spec(spec)
sys.modules["research_intraday"] = ri
spec.loader.exec_module(ri)


def _day(date, o, h, l, c, v=1000.0):
    idx = pd.date_range(f"{date} 09:15", periods=ri.BARS, freq="5min")
    return pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "volume": v}, index=idx)


def _flat(date, px):
    a = np.full(ri.BARS, px)
    return _day(date, a, a, a, a)


def _breakout_day(date):
    o, h, l, c = (np.full(ri.BARS, 100.5) for _ in range(4))
    h[:3], l[:3] = 101.0, 100.0                                              # the first 15 minutes: 100 - 101
    o[3], h[3], l[3], c[3] = 100.6, 101.7, 100.6, 101.6                      # the first close above the range
    for k in range(4, ri.BARS):                                              # a steady climb from the next open (101.6)
        o[k] = 101.6 + 0.2 * (k - 4)
        c[k] = o[k] + 0.2
        h[k], l[k] = c[k] + 0.05, o[k] - 0.02
    return _day(date, o, h, l, c)


def _frame():
    days = pd.bdate_range("2026-01-01", periods=24)
    parts = [_flat(d.strftime("%Y-%m-%d"), 100.0 if i % 2 else 100.5) for i, d in enumerate(days[:-1])]
    parts.append(_breakout_day(days[-1].strftime("%Y-%m-%d")))
    return pd.concat(parts)


def test_sessions_are_split_into_full_days_of_75_bars():
    s = ri.sessions(_frame())
    assert len(s) == 24 and all(len(d["c"]) == ri.BARS for d in s)


def test_an_opening_range_breakout_is_entered_at_the_next_open_and_exits_at_the_target():
    ev = ri.analyse("TEST", _frame())
    orb = [e for e in ev if e["setup"] == "orb15"]
    assert len(orb) == 1 and orb[0]["side"] == 1 and orb[0]["why"] == "target"
    assert abs(orb[0]["entry"] - 101.6) < 1e-9 and abs(orb[0]["R"] - ri.R_TARGET) < 1e-6          # stop 100.0, risk 1.6, target 1.5R


def test_option_return_rises_with_the_stock_and_decays_with_time():
    ev = pd.DataFrame([{"side": 1, "entry": 100.0, "exit": 102.0, "bars": 10, "vol": 0.3, "R": 1.0}, {"side": 1, "entry": 100.0, "exit": 100.0, "bars": 70, "vol": 0.3, "R": 0.0},
                       {"side": -1, "entry": 100.0, "exit": 98.0, "bars": 10, "vol": 0.3, "R": 1.0}])
    o = ri.option_returns(ev)
    assert o.opt1[0] > 0 > o.opt1[1] and o.opt1[2] > 0                         # a gain on a move, a loss from the spread and decay on no move
    assert o.opt3[0] < o.opt1[0]                                              # a wider spread costs more

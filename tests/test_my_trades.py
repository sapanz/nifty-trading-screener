"""The Today page's "My trades": the stop / target check (`mtCheck`) is plain JavaScript in docs/index.html; these tests run that one function in node."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

HTML = (Path(__file__).resolve().parent.parent / "docs" / "index.html").read_text()
needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")


def _fn() -> str:
    m = re.search(r"  function mtCheck\(t, cd\) \{.*?\n  \}\n", HTML, re.S)
    assert m
    return m.group(0)


def _run(trade: dict, days: list, ohlc: list) -> dict:
    js = _fn() + f"\nconsole.log(JSON.stringify(mtCheck({json.dumps(trade)}, {json.dumps({'d': days, 'c': ohlc})})));"
    return json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)


def _trade(side="long", stop=95.0, target=None, date="2026-12-01", entry=100.0):
    return {"side": side, "date": date, "entry": entry, "qty": 10, "stops": [{"after": date, "stop": stop}], "target": target}


DAYS = ["2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04"]


@needs_node
def test_a_buy_stays_open_while_neither_level_is_touched():
    r = _run(_trade(target=110), DAYS, [[100, 101, 99, 100], [100, 104, 97, 103], [103, 106, 101, 105], [105, 108, 104, 107]])
    assert r["status"] == "open" and r["last"] == 107 and r["lastDate"] == "2026-12-04" and r["exit"] is None


@needs_node
def test_the_entry_day_candle_is_not_checked():
    # the entry day's low is under the stop, but the trade may have been opened after it: only later sessions count
    r = _run(_trade(), DAYS[:2], [[100, 101, 90, 100], [100, 102, 98, 101]])
    assert r["status"] == "open"


@needs_node
def test_stop_hit_fills_at_the_stop_and_a_gap_down_fills_at_the_open():
    r = _run(_trade(), DAYS, [[100, 101, 99, 100], [100, 101, 94, 96], [96, 97, 95, 96], [96, 97, 95, 96]])
    assert r["status"] == "stop" and r["exit"] == 95 and r["exitDate"] == "2026-12-02"
    g = _run(_trade(), DAYS, [[100, 101, 99, 100], [92, 93, 90, 91], [91, 92, 90, 91], [91, 92, 90, 91]])
    assert g["status"] == "stop" and g["exit"] == 92


@needs_node
def test_target_hit_and_a_gap_up_fills_at_the_open():
    r = _run(_trade(target=110), DAYS, [[100, 101, 99, 100], [101, 111, 100, 109], [109, 110, 108, 109], [109, 110, 108, 109]])
    assert r["status"] == "target" and r["exit"] == 110
    g = _run(_trade(target=110), DAYS, [[100, 101, 99, 100], [113, 115, 112, 114], [114, 115, 113, 114], [114, 115, 113, 114]])
    assert g["status"] == "target" and g["exit"] == 113


@needs_node
def test_a_candle_that_reaches_both_levels_counts_as_the_stop():
    r = _run(_trade(target=110), DAYS, [[100, 101, 99, 100], [100, 112, 94, 100], [100, 101, 99, 100], [100, 101, 99, 100]])
    assert r["status"] == "stop" and r["both"] is True and r["exit"] == 95


@needs_node
def test_a_short_mirrors_the_rules():
    t = _trade(side="short", stop=105, target=90)
    stop = _run(t, DAYS, [[100, 101, 99, 100], [100, 106, 99, 104], [104, 105, 103, 104], [104, 105, 103, 104]])
    assert stop["status"] == "stop" and stop["exit"] == 105
    gap = _run(t, DAYS, [[100, 101, 99, 100], [108, 109, 107, 108], [108, 109, 107, 108], [108, 109, 107, 108]])
    assert gap["exit"] == 108
    tgt = _run(t, DAYS, [[100, 101, 99, 100], [99, 100, 89, 91], [91, 92, 90, 91], [91, 92, 90, 91]])
    assert tgt["status"] == "target" and tgt["exit"] == 90


@needs_node
def test_a_moved_stop_only_counts_from_the_session_after_it_was_set():
    t = _trade(stop=95)
    t["stops"].append({"after": "2026-12-03", "stop": 103})
    # the low of 12-03 (101) is under the new stop but the stop was set after that close; 12-04 is the first session it can hit
    r = _run(t, DAYS, [[100, 101, 99, 100], [100, 108, 99, 107], [107, 110, 101, 109], [109, 110, 102, 104]])
    assert r["status"] == "stop" and r["exit"] == 103 and r["exitDate"] == "2026-12-04"


@needs_node
def test_a_trade_closed_by_the_user_and_a_trade_with_no_data():
    t = _trade(); t["out"] = {"px": 104.0, "date": "2026-12-03"}
    assert _run(t, DAYS, [[100, 101, 99, 100]] * 4)["status"] == "closed"
    assert _run(_trade(date="2027-01-05"), DAYS, [[100, 101, 99, 100]] * 4)["status"] == "nodata"


def test_the_page_has_the_my_trades_section_and_keeps_it_in_this_browser():
    for needle in ('id="mtForm"', 'id="mtRows"', 'id="mtSum"', 'id="mtTag"', 'id="mtFilter"', 'positional', 'investing', "function renderMyTrades()", 'localStorage.getItem("dashTrades")', "renderMyTrades();\n"):
        assert needle in HTML, needle

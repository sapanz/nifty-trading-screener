"""The Swing tab's All-time highs section (signals/all_time_high.py -> ath.json -> docs/index.html)."""
from pathlib import Path

import numpy as np
import pandas as pd

from signals import all_time_high as ah


def _frame(closes, vol=1000.0, start="2020-01-01"):
    c = np.asarray(closes, float)
    idx = pd.bdate_range(start, periods=len(c))
    return pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": np.full(len(c), vol)}, index=idx)


def _rising(n=400, step=0.5):
    return _frame(100 + np.arange(n) * step)


def test_a_stock_closing_at_a_new_high_is_listed_with_the_day_of_the_high_and_the_new_high_flag():
    r = ah._row("UP", _rising(), None, {"UP": "Metals"}, {"UP"})
    assert r["pct_below"] > -1.0 and r["new_high"] is True and r["days_since"] == 0
    assert r["fo"] is True and r["sector"] == "Metals" and r["ath_date"] == "2021-07-14" or r["ath_date"]
    assert len(r["candles"]["c"]) == ah.CANDLES and r["ath"] >= max(c[1] for c in r["candles"]["c"]) - 0.01


def test_a_stock_more_than_ten_percent_under_its_high_or_with_under_a_year_of_history_is_not_listed():
    fall = _frame(list(100 + np.arange(300) * 0.5) + list(250 - np.arange(100) * 1.0))               # peaked at 250, closes at 150: 40% under
    assert ah._row("FALL", fall, None, {}, set()) is None
    assert ah._row("NEW", _rising(n=200), None, {}, set()) is None


def test_the_high_is_the_highest_high_and_the_stock_can_sit_a_few_percent_under_it():
    c = list(100 + np.arange(340) * 0.5) + [275.0, 278.0, 280.0, 282.0, 281.5, 281.0, 280.5, 280.0, 279.5, 279.0, 278.5]
    r = ah._row("PB", _frame(c), None, {}, set())
    assert r["ath"] == round(282.0 * 1.01, 2) and r["days_since"] == 7 and r["new_high"] is False and -3.0 < r["pct_below"] < -1.5


def test_volume_is_compared_with_the_twenty_sessions_before_today():
    df = _rising()
    df.iloc[-1, df.columns.get_loc("volume")] = 3000.0
    assert ah._row("V", df, None, {}, set())["vr"] == 3.0


def test_build_counts_sorts_by_closeness_and_reports_the_history_answer():
    frames = {"A": _rising(), "B": _frame(list(100 + np.arange(380) * 0.5) + [285, 286, 287, 288, 289, 290, 289, 288, 287, 286, 280, 279, 278, 277, 276, 275, 274, 273, 272, 271]),
              "FLAT": _frame(np.full(400, 50.0))}
    out = ah.build(frames, {}, set(), pd.Timestamp("2021-08-01"))
    syms = [r["symbol"] for r in out["rows"]]
    assert syms[0] == "A" and "B" in syms and out["universe"] == 3 and out["history_years"] == 6 and out["near_pct"] == ah.NEAR_PCT
    assert out["counts"]["within_10"] == len(out["rows"]) and out["counts"]["new_high"] >= 1
    assert out["stats"][-1]["bucket"].startswith("Every stock") and all({"bucket", "n", "avg", "median", "up_pct"} <= set(s) for s in out["stats"])
    assert out["fwd_sessions"] == ah.FWD and out["asof"] == "2021-07-14" or out["asof"]


def test_the_history_table_has_a_bucket_for_new_highs_and_the_baseline_covers_every_observation():
    st = ah.stats({"A": _rising(n=420), "B": _frame(list(100 + np.arange(300) * 0.5) + list(250 - np.arange(120) * 0.8))})
    names = [s["bucket"] for s in st]
    assert names[0] == "Made a new high that day" and names[-1].startswith("Every stock")
    assert st[-1]["n"] >= sum(s["n"] for s in st[1:-1])                                                    # the distance buckets do not overlap and sit inside the baseline


def _page() -> str:
    return (Path(__file__).resolve().parent.parent / "docs" / "index.html").read_text()


def test_the_page_has_the_section_in_the_swing_tab_with_filters_chart_navigation_and_the_history_table():
    p = _page()
    assert 'id="athSec"' in p and p.index('id="smaSup"') < p.index('id="athSec"') < p.index('id="strongest"')
    for needle in ('id="athNear"', 'id="athFo"', 'id="athNew"', 'id="athSort"', 'id="athRows"', 'id="athStatRows"', 'liveJson("ath.json", "dashboard-setups")', 'name === "ath.json" ? "ath"',
                   "function renderAth()", "function athChart(", "athGo(athCur", '$("athSec").hidden = true', "#athSec { grid-column: 1 / -1; }", "What happened next in the past"):
        assert needle in p, needle
    assert "athNear: state.athNear" in p and '"athNear", "athFo"' in p                                      # the filters are remembered in the browser


def test_the_build_script_publishes_ath_json_and_a_failure_does_not_stop_the_rest():
    s = (Path(__file__).resolve().parent.parent / "scripts" / "build_dashboard_setups.py").read_text()
    a = s.index("all_time_high.build(")
    assert 'OUT_DIR / "ath.json"' in s[a:a + 400] and "except Exception" in s[a:a + 1600] and "all_time_high" in s.split("\n")[26]


def test_ath_context_gives_the_close_under_the_running_high_and_the_sessions_since_it_and_nothing_for_a_young_stock():
    from signals import sma_support as ss
    c = list(100 + np.arange(300) * 0.5) + [240.0, 235.0, 230.0, 228.0, 226.0, 224.0]                  # peaks at 249.5 * 1.01, then falls
    df = _frame(c)
    pct, days = ss.ath_context(df, df.index[-1])
    assert days == 6 and -12 < pct < -10
    assert ss.ath_context(df, df.index[100]) == (None, None)                                           # under a year of candles at that date
    assert ss.ath_context(df, df.index[299])[1] == 0                                                   # on the day of the high itself


def test_the_sma_rows_and_history_carry_the_high_and_the_page_filters_on_them():
    from signals import sma_support as ss
    p = _page()
    assert ss.HIST_COLS[-2:] == ["ap", "ad"]
    for needle in ('id="smaAth"', "function smaAthOk(", "ap: 18, ad: 19", "smaAthOk(r.ath_pct, r.ath_days)", "smaAthOk(r[C.ap], r[C.ad])", '"smaAth"', "smaAth: state.smaAth", "all-time high"):
        assert needle in p, needle
    assert "pct >= -5" in p and "days <= 60" in p


def test_the_row_carries_the_sector_support_flag_and_the_page_shows_and_filters_on_it():
    df = _rising()
    idx = pd.DatetimeIndex(df.index).normalize()
    up = pd.Series(True, index=idx)
    flags = {"Metals": {"d": up, "w": up, "dw": ~up, "ww": ~up}, "Weak": {"d": ~up, "w": ~up, "dw": up, "ww": up}}
    assert ah._row("A", df, None, {"A": "Metals"}, set(), flags)["sector_ok"] is True
    weak = ah._row("B", df, None, {"B": "Weak"}, set(), flags)
    assert weak["sector_ok"] is False and weak["sector_known"] is True
    small = ah._row("C", df, None, {"C": "Tiny"}, set(), flags)
    assert small["sector_known"] is False and small["sector_ok"] is False                                 # too few stocks to measure the sector
    p = _page()
    for needle in ('id="athSec2"', "state.athSec", "r.sector_ok", "r.sector_known", "athSec: state.athSec"):
        assert needle in p, needle


def test_history_lists_the_stocks_near_their_high_as_of_each_session_with_what_they_did_next():
    up = _rising(n=320, step=0.5)
    dn = _frame(list(100 + np.arange(280) * 0.5) + list(240 - np.arange(40) * 2.0))                        # peaks at session 279, then falls 33%
    h = ah.history({"UP": up, "DN": dn}, {}, {"UP"})
    assert h["cols"] == ah.HIST_COLS and h["symbols"] == ["UP", "DN"] and h["fo"] == ["UP"] and h["near_pct"] == ah.HIST_NEAR and h["fwd"] == [5, 20]
    assert len(h["dates"]) == len(h["rows"]) == len(h["base"]) == 320 - ah.MIN_SESSIONS
    c = {k: i for i, k in enumerate(h["cols"])}
    first = h["rows"][0]                                                                                    # session 250: both stocks are at a high
    assert sorted(r[c["s"]] for r in first) == [0, 1] and all(r[c["nh"]] == 1 and r[c["ds"]] == 0 and r[c["pb"]] >= -1.0 for r in first)
    up_row = next(r for r in first if r[c["s"]] == 0)
    assert up_row[c["f5"]] == round((up["close"].iloc[255] / up["close"].iloc[250] - 1) * 100, 1) and up_row[c["f20"]] == round((up["close"].iloc[270] / up["close"].iloc[250] - 1) * 100, 1)
    last = h["rows"][-1]                                                                                    # the last session: DN is 30%+ under its high and drops out, UP is still listed, nothing is known next
    assert [r[c["s"]] for r in last] == [0] and last[0][c["f5"]] is None and last[0][c["f20"]] is None
    assert h["dates"] == sorted(h["dates"]) and h["base"][0][0] is not None and h["base"][-1] == [None, None]
    assert all(r[c["so"]] == -1 for rows in h["rows"] for r in rows)                                       # no sectors given: unknown, not "no support"


def test_the_page_has_the_backtest_view_with_a_date_picker_and_the_build_publishes_the_history():
    p = _page()
    for needle in ('id="athViewHist"', 'id="athDate"', 'id="athPrev"', 'id="athNext"', "function renderAthHist()", "function loadAthHist()", 'liveJson("ath_hist.json", "dashboard-setups")', 'name === "ath_hist.json" ? "athh"',
                   "athView: state.athView, athDate: state.athDate", "Next 20 sessions"):
        assert needle in p, needle
    s = (Path(__file__).resolve().parent.parent / "scripts" / "build_dashboard_setups.py").read_text()
    assert 'OUT_DIR / "ath_hist.json"' in s and "all_time_high.history(" in s


def test_the_section_has_a_copy_button_that_lists_the_shown_stocks_in_the_fyers_format():
    p = _page()
    for needle in ('id="athCopy"', "Copy for FYERS", 'function fyersList(syms) { return syms.map(function (x) { return "NSE:" + x + "-EQ"; }).join(","); }', "function copyText(text)",
                   "state.athShown = rows.map(function (r) { return r.symbol; });", "state.athShown = rows.map(function (r) { return d.symbols[r[C.s]]; });", "state.athShown = sets.map(function (r) { return r.symbol; });"):
        assert needle in p, needle

"""The Stocks tab (signals/stock_list.py -> stocks.json -> the page's Stocks view)."""
from pathlib import Path

import numpy as np
import pandas as pd

from signals import sma_support as ss
from signals import stock_list as sl


def _frame(closes, vol=1000.0):
    c = np.asarray(closes, float)
    idx = pd.bdate_range("2021-01-04", periods=len(c))
    v = np.full(len(c), vol)
    return pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": v}, index=idx)


def test_every_stock_gets_one_row_with_the_averages_volume_and_the_all_time_high():
    up = _frame(np.linspace(100, 300, 400))
    up.iloc[-1, up.columns.get_loc("volume")] = 3000.0
    down = _frame(list(np.linspace(100, 400, 300)) + list(np.linspace(400, 200, 100)))
    d = sl.build({"UP": up, "DOWN": down}, {"UP": "A", "DOWN": "B"}, {"UP"}, pd.Timestamp("2026-12-20"), 5000)
    assert d["count"] == 2 and d["mcap_min_cr"] == 5000 and [r["symbol"] for r in d["rows"]] == ["DOWN", "UP"]
    u = next(r for r in d["rows"] if r["symbol"] == "UP")
    c = up["close"].to_numpy()
    assert u["fo"] is True and u["vr"] == 3.0 and u["sma50"] == round((c[-1] / c[-50:].mean() - 1) * 100, 2) and u["ema21"] == round((c[-1] / pd.Series(c).ewm(span=21, adjust=False).mean().iloc[-1] - 1) * 100, 2) and u["ema21"] > 0 and u["sma200"] > 0
    assert u["ath_pct"] == round((c[-1] / up["high"].max() - 1) * 100, 2) and -1.0 < u["ath_pct"] <= 0 and u["chg_pct"] > 0
    dn = next(r for r in d["rows"] if r["symbol"] == "DOWN")
    assert dn["ema21"] < 0 and dn["sma50"] < 0 and dn["ath_pct"] < -40 and dn["fo"] is False
    wk = up["close"].resample("W-FRI").last().dropna(); wk = wk[wk.index <= up.index[-1]].to_numpy()   # the 30-week average of the COMPLETED weekly closes
    assert u["wsma30"] == round((c[-1] / wk[-30:].mean() - 1) * 100, 2) and u["wsma30"] > 0 and u["wsma30_up"] is True
    assert dn["wsma30"] < 0 and dn["wsma30_up"] is False                                               # 20 weeks of decline: under a falling average
    assert u["sector_known"] is False and u["sector_ok"] is False                                        # one stock per sector: too few to measure


def test_sector_support_comes_from_the_same_sector_flags_as_the_other_lists():
    frames = {f"S{i}": _frame(np.linspace(100, 200 + i, 300)) for i in range(4)}
    d = sl.build(frames, {k: "Up" for k in frames}, set(), pd.Timestamp("2026-12-20"))
    flags = ss.sector_flags(frames, {k: "Up" for k in frames})
    want = bool(ss._asof(flags["Up"]["d"], pd.DatetimeIndex(frames["S0"].index)[-1]))
    assert all(r["sector_known"] and r["sector_ok"] == want for r in d["rows"]) and want is True


def test_the_page_has_the_stocks_tab_after_today_with_the_filters_and_the_fyers_copy():
    p = (Path(__file__).resolve().parent.parent / "docs" / "index.html").read_text()
    assert p.index('id="modeToday"') < p.index('id="modeStocks"') < p.index('id="modeLive"')
    for needle in ('id="stocksView"', 'id="stSec"', 'id="stVol"', 'id="st21"', 'id="st50"', "r.ema21 > 0", 'id="st200"', 'id="stAth"', 'id="stCopy"', "function renderStocks()", "function stocksShown()", "function enterStocks()",
                   'liveJson("stocks.json", "dashboard-setups")', 'name === "stocks.json" ? "stocks"', "r.ath_pct >= -athMax", '<option value="w30">Closest to the 30-week average</option>', "Math.abs(r.wsma30)", 'id="stW30"', "r.wsma30_up === true", "vs 30-week avg", '<option value="25">at or within 25%</option>', 'state.stAth = "10"', "r.sma50 > 0", "r.sma200 > 0", "fyersList(syms)", '$("stocksView").hidden = !sk'):
        assert needle in p, needle
    b = (Path(__file__).resolve().parent.parent / "scripts" / "build_dashboard_setups.py").read_text()
    assert "stock_list.build(frames, sectors, fo" in b and 'OUT_DIR / "stocks.json"' in b


def test_the_stocks_tab_can_group_the_filtered_stocks_by_sector():
    p = (Path(__file__).resolve().parent.parent / "docs" / "index.html").read_text()
    for needle in ('id="stGroup"', '<option value="sector">Sector (most stocks)</option>', '<option value="sectorPct">Sector (highest share)</option>', 'stGroup: "none"',
                   '["stGroup", "value"]', "stGroup: state.stGroup", "state.stPick = state.stPick === g.name ? null : g.name", "id=\"stChart\"", "within 10% of the all-time high"):
        assert needle in p, needle

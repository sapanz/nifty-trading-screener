"""All-time-high breakout with the weekly 30 SMA exit - the Swing tab's All-time highs > "Breakout strategy" view (published as ath_breakout.json).

The rules (researched Dec 2026 on 748 stocks, Dec 2021 - Nov 2026; see the README):
  setup    at the close: the stock is within 10% of its all-time high (the highest high of the candles held), that high is at least BASE_MIN (20) sessions old - a base,
           not a stock already running - the stock's sector is supported (its equal-weight index above its own rising 21-day average, sma_support.sector_flags) and the
           market is broad (BREADTH_MIN: at least 60% of the universe above its own 50-day average, sma_support.breadth_daily). Everything is known at that close.
  entry    the next session, a buy-stop TRIGGER (0.1%) above the old high: filled at that price, or at the open when the stock opens above it.
  exit     the next open after a WEEKLY close under the 30-week average (price_action_model.trend_exit_flags). No other stop: the 30-week average IS the stop, so the
           distance from the entry to it is the risk (median about 18% - size the position from it).
  one position per stock: no new entry while the last one is held.
The backtest is every such trade in the history held, with the trades still open marked at the last close (status "open").
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from signals import price_action_model as pam
from signals import sma_support

BASE_MIN = 20            # the all-time high must be at least this many sessions old on the setup day
NEAR = 0.90              # ... and the close within 10% of it
TRIGGER = 1.001          # the buy-stop sits 0.1% above the old high
BREADTH_MIN = 0.60       # the market gate: share of the universe above its own 50-day average
WEEKS = 30               # the exit line: the 30-week average of the weekly closes
MIN_SESSIONS = 252       # a year of candles before a high means anything
COST_PCT = 0.10          # round trip, as in the other strategies
EPOCH = pd.Timestamp("2000-01-01")
COLS = ["s", "sig", "ent", "entry", "high", "line", "ext", "exit", "out", "pct", "held"]          # out: 0 sold after a weekly close under the line, 1 still held
OUT = ["weekly close", "open"]


def weekly_line(dates: pd.DatetimeIndex, close: np.ndarray, weeks: int = WEEKS) -> np.ndarray:
    """Per daily bar: the `weeks`-week average of the weekly closes of the last COMPLETED week before that bar's week (what is known that day; NaN before)."""
    n = len(close)
    out = np.full(n, np.nan)
    if n < 2:
        return out
    wk = np.asarray(dates.to_period("W").astype(str))
    ends = np.flatnonzero(np.r_[wk[1:] != wk[:-1], True])
    sma = pd.Series(close[ends]).rolling(weeks).mean().to_numpy()
    for j, b in enumerate(ends[:-1]):
        out[b + 1:ends[j + 1] + 1] = sma[j]
    return out


def _context(frames: dict[str, pd.DataFrame], sectors: dict[str, str]) -> tuple[dict, pd.Series]:
    return sma_support.sector_flags(frames, sectors), sma_support.breadth_daily(frames)


def _stock(df: pd.DataFrame, sector_flag: pd.Series | None, breadth: pd.Series) -> dict:
    dates = pd.DatetimeIndex(df.index).normalize()
    o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    n = len(c)
    run = np.maximum.accumulate(h)
    rec = np.r_[True, h[1:] >= run[:-1] * 0.99999]
    last_rec = np.maximum.accumulate(np.where(rec, np.arange(n), 0))
    sec = sector_flag.reindex(dates).fillna(False).to_numpy(bool) if sector_flag is not None else np.zeros(n, bool)
    br = breadth.reindex(dates).to_numpy(float)
    return {"dates": dates, "o": o, "h": h, "l": l, "c": c, "n": n, "run": run, "last_rec": last_rec, "sec": sec, "known": sector_flag is not None, "br": br,
            "exit_flags": pam.trend_exit_flags(dates, c, WEEKS), "line": weekly_line(dates, c, WEEKS)}


def setup_ok(a: dict, t: int) -> bool:
    """The setup at the close of bar t: a 20+ session old all-time high, the close within 10% of it, sector support and a broad market."""
    if t < MIN_SESSIONS or a["c"][t] < a["run"][t] * NEAR or t - a["last_rec"][t] < BASE_MIN:
        return False
    b = a["br"][t]
    return bool(a["sec"][t]) and b == b and b >= BREADTH_MIN


def stock_trades(a: dict) -> list[dict]:
    """Every trade of one stock: a setup at the close of t-1, the breakout above the old high on t, out at the open after the first weekly close under the line."""
    o, h, c, n = a["o"], a["h"], a["c"], a["n"]
    out, busy = [], -1
    for t in range(MIN_SESSIONS + 1, n):
        if t <= busy or not setup_ok(a, t - 1):
            continue
        high = a["run"][t - 1]
        if not h[t] > high * TRIGGER:
            continue
        entry = max(o[t], high * TRIGGER)
        line0 = a["line"][t]
        if not (line0 == line0 and line0 < entry):
            continue
        k, ext, exit_px, status = t, n - 1, c[n - 1], 1
        while k < n - 1:
            if a["exit_flags"][k]:
                ext, exit_px, status = k + 1, o[k + 1], 0
                break
            k += 1
        out.append({"sig": t - 1, "ent": t, "entry": float(entry), "high": float(high), "line": float(line0), "ext": ext, "exit": float(exit_px), "out": status,
                    "pct": float((exit_px / entry - 1) * 100 - COST_PCT), "held": int(ext - t)})
        busy = ext if status == 0 else n
    return out


def build(frames: dict[str, pd.DataFrame], sectors: dict[str, str], fo: set[str], now) -> dict:
    """ath_breakout.json: today's setups (the buy-stop for the next session), the trades still held, and every past trade (compact rows, `COLS`)."""
    flags, breadth = _context(frames, sectors)
    mrank = sma_support.momentum_rank(frames)
    day = lambda d: int((pd.Timestamp(d) - EPOCH).days)                       # noqa: E731
    symbols, rows, setups, held = [], [], [], []
    asof = max(pd.DatetimeIndex(df.index).normalize()[-1] for df in frames.values()) if frames else None
    for symbol, df in frames.items():
        if df is None or len(df) < MIN_SESSIONS + 2:
            continue
        sec = sectors.get(symbol)
        a = _stock(df, flags[sec]["d"] if sec in flags else None, breadth)
        dates, T = a["dates"], a["n"] - 1
        tr = stock_trades(a)
        live_line = float(a["line"][T]) if a["line"][T] == a["line"][T] else None
        mom = mrank[symbol].reindex(dates[-1:]).iloc[0] if symbol in mrank else np.nan
        mom = None if mom != mom else int(round(float(mom) * 100))
        if tr:
            idx = len(symbols)
            symbols.append(symbol)
            for x in tr:
                rows.append([idx, day(dates[x["sig"]]), day(dates[x["ent"]]), round(x["entry"], 2), round(x["high"], 2), round(x["line"], 2), day(dates[x["ext"]]), round(x["exit"], 2),
                             x["out"], round(x["pct"], 2), x["held"]])
            if tr[-1]["out"] == 1:
                x = tr[-1]
                wk = np.asarray(dates.to_period("W").astype(str))
                this_week = np.flatnonzero(wk == wk[-1])
                weekly = pd.Series(np.r_[a["c"][np.flatnonzero(np.r_[wk[1:] != wk[:-1], False])], a["c"][-1]])
                line_if = float(weekly.tail(WEEKS).mean()) if len(weekly) >= WEEKS else None             # the 30-week average if this week closed at today's close
                held.append({"symbol": symbol, "fo": symbol in fo, "sector": sec, "sector_known": sec in flags, "sector_ok": bool(a["sec"][T]), "mom": mom,
                             "entry_date": dates[x["ent"]].strftime("%Y-%m-%d"), "entry": round(x["entry"], 2), "high": round(x["high"], 2), "last": round(float(a["c"][T]), 2),
                             "pnl_pct": round(float((a["c"][T] / x["entry"] - 1) * 100), 2), "line": None if live_line is None else round(live_line, 2), "line_if": None if line_if is None else round(line_if, 2),
                             "below_now": bool(line_if is not None and a["c"][T] < line_if), "sessions": int(T - x["ent"]), "week_sessions": int(len(this_week))})
        stock_ok = T >= MIN_SESSIONS and a["c"][T] >= a["run"][T] * NEAR and T - a["last_rec"][T] >= BASE_MIN
        if stock_ok and not (tr and tr[-1]["out"] == 1):
            trigger = float(a["run"][T] * TRIGGER)
            k = int(a["last_rec"][T])
            setups.append({"symbol": symbol, "fo": symbol in fo, "sector": sec, "sector_known": sec in flags, "sector_ok": bool(a["sec"][T]), "mom": mom,
                           "close": round(float(a["c"][T]), 2), "high": round(float(a["run"][T]), 2), "high_date": dates[k].strftime("%Y-%m-%d"), "high_age": int(T - k),
                           "trigger": round(trigger, 2), "to_trigger_pct": round(float((trigger / a["c"][T] - 1) * 100), 2), "line": None if live_line is None else round(live_line, 2),
                           "risk_pct": None if live_line is None or live_line >= trigger else round((trigger - live_line) / trigger * 100, 1)})
    setups.sort(key=lambda r: (r["to_trigger_pct"], r["symbol"]))
    held.sort(key=lambda r: r["entry_date"])
    rows.sort(key=lambda r: (r[2], r[0]))
    b_now = breadth.iloc[-1] if len(breadth) else np.nan
    return {"asof": None if asof is None else asof.strftime("%Y-%m-%d"), "updated_at": now.isoformat(), "universe": len(frames),
            "breadth": None if b_now != b_now else round(float(b_now) * 100, 1), "market_ok": bool(b_now == b_now and b_now >= BREADTH_MIN),
            "rules": {"base_min": BASE_MIN, "near_pct": round((1 - NEAR) * 100), "trigger_pct": round((TRIGGER - 1) * 100, 2), "breadth_min": round(BREADTH_MIN * 100), "weeks": WEEKS, "cost_pct": COST_PCT},
            "setups": setups, "held": held, "cols": COLS, "symbols": symbols, "fo": [s for s in symbols if s in fo], "sectors": {s: sectors.get(s) for s in symbols}, "rows": rows}

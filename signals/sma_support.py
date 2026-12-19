"""Moving-average crossovers (the Swing tab's "SMA" section): the daily 21-day average and the weekly 30-week average, both sides.

LONG  - a GREEN candle that closes ABOVE the average after a close at or under it (a crossover). Buy above its high on the next session (the next week for the weekly one); the stop is the
        candle's low (weekly: the lower of its low and the 30-week average); NO target. Held until a RED candle closes under the average and the NEXT session (week) trades under that red
        candle's low - sold at that low (at the open when it gaps under it). A red close that the next session does not break is forgotten.
SHORT - the mirror, F&O stocks only (a cash short cannot be carried overnight): a RED candle closes under the average after a close at or over it; sell below its low; the stop is its high
        (weekly: the higher of its high and the 30-week average); covered when a GREEN candle closes over the average and the next session (week) trades over that green candle's high.

No sector, trend or volume test is part of the rule (volume is recorded and the page can filter on it). Each long setup carries a quality tag (`crossover_quality` daily, `weekly_quality` weekly:
a strong or restless market and a mid / small-cap stock - README "Edge research"); the shorts never do (they lose in every market condition tested).

Costs are 0.10% a round trip. The risk (entry to stop) must be 0.3%-15% (daily) / 0.5%-25% (weekly). Nothing looks ahead.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from signals import price_action as pa
from signals.weekly_zone_backtest import weekly_bars

COST_PCT = 0.10
STOP_BUFFER = 0.001
ARM_R = 1.0                         # the weekly long lists: the weekly-close exit starts once the trade has reached this multiple of its risk (1:1)
SHORT_HOLD = 10                      # the daily short is covered at the close of its 10th session (the research: a fast exit loses far less than waiting for a green close over the average)
SHORT_WICK = 1 / 3                   # the short crossover needs an upper wick (a stick above the body) of at least this share of the candle's whole range
GATE_BREADTH = 70.0                 # the market gate of the weekly list (and of CIP / the trendline setup): they earn their edge when at least this % of stocks are above their own average
CROSS_GATE_BREADTH = 80.0           # the daily crossover's gate: breadth at least this % ...
CROSS_GATE_VOL = 19.4               # ... OR the equal-weight market's 20-day realised volatility above this % a year (its 2021-23 top quartile) ...
CROSS_LIQ = 0.40                    # ... AND the stock is in the LESS traded 40% of the universe (its mid- and small-cap side: 60-session median turnover rank 0.4 or lower, 1 = the most traded)
SECTOR_MIN_STOCKS = 3
TF = {
    "D": dict(n=21, min_risk=0.3, max_risk=15.0, stop_atr=0.0, vol_default=0.0, hold=250, short_wick=SHORT_WICK, short_hold=SHORT_HOLD, name="moving average"),     # stop_atr: extra ATRs under a long's stop (0 = the candle's low; 1.0 was better in the research)
    "W": dict(n=30, min_risk=0.5, max_risk=25.0, vol_default=1.2, hold=500, short_wick=SHORT_WICK, stop_mode="candle", name="moving average"),
}
SIDES = ("long", "short")
# The daily SUPPORT (pullback) list, kept next to the crossover at your request: a green candle that takes support on a clearly rising 21-day average in an up-trend, with a target.
TF["S"] = dict(n=21, slope_bars=10, slope_pct=1.0, short_up=3, near_pct=1.5, below_pct=3.0, min_risk=0.5, max_risk=8.0, max_hold=20, vol_default=0.0, name="moving average")
# ... and the weekly SUPPORT list (the 30-week strategy): a green weekly candle on a rising 30-week average, no target, trailing exit.
TF["WS"] = dict(n=30, slope_bars=8, slope_pct=1.0, short_up=4, near_pct=3.0, below_pct=5.0, min_risk=1.0, max_risk=8.0, vol_default=0.0, close_under_pct=1.0, name="moving average")
# ... and the MOMENTUM SCREENER (Supertrend, added Dec 2026): a Supertrend that turns from red to green on a green candle that closes over the 21-day average, with the green candle's volume at
# least that of the recent red candles, in a MOMENTUM stock (the top 20% of the dashboard's momentum rank). Buy above the candle's high, stop under its low, out after 20 sessions or at the next open
# after the Supertrend turns red again. Settings and exits from the backtest (README, "Momentum screener").
ST_PERIOD, ST_MULT = 10, 2.0         # the Supertrend: ATR period and multiplier (the faster setting; 10 and 3 had no edge on short holds)
ST_MOM_MIN = 0.80                    # momentum rank (0-1, the average percentile of the 20- and 60-session returns among the stocks of the build) of at least this: the top 20%
ST_VOL_BACK = 10                     # the red candles of the last 10 sessions: the flip candle's volume must be at least their average
ST_HOLD = 20                         # out at the close of the 20th session (the backtest: a 10-session cap held the result at +1.0% a trade, 20 sessions gave +1.9%, no cap +2.4%)
TF["ST"] = dict(n=21, min_risk=0.3, max_risk=20.0, vol_default=0.0, hold=ST_HOLD, name="moving average")
SUPPORT = ("S", "WS")                # the two support lists (long only); "D" / "W" are the crossovers
MIN_RR, DEFAULT_RR, MAX_RR = 1.5, 3.0, 4.0
P = pa.Params()


# ---------------------------------------------------------------- sector support
def sector_flags(frames: dict[str, pd.DataFrame], sectors: dict[str, str]) -> dict[str, dict]:
    """{sector: flags} where flags hold bool Series by date ("d", "dw") and by week-ending Friday ("w", "ww"): the sector's equal-weight index is above its average
    (21 days / 30 weeks) and that average is rising (5 days / 4 weeks) - "d" / "w" - or below a falling one - "dw" / "ww". Sectors with fewer than
    SECTOR_MIN_STOCKS stocks are left out."""
    close = pd.DataFrame({s: df["close"].set_axis(pd.DatetimeIndex(df.index).normalize()) for s, df in frames.items()}).sort_index()
    ret = close.pct_change(fill_method=None)
    out = {}
    for name in sorted({sectors[s] for s in frames if sectors.get(s)}):
        cols = [s for s in frames if sectors.get(s) == name]
        if len(cols) < SECTOR_MIN_STOCKS:
            continue
        idx = (1 + ret[cols].mean(axis=1).fillna(0)).cumprod()
        wk = idx.resample("W-FRI").last().dropna()
        sd, sw = idx.rolling(21).mean(), wk.rolling(30).mean()
        out[name] = {"d": (idx > sd) & (sd > sd.shift(5)), "w": (wk > sw) & (sw > sw.shift(4)), "dw": (idx < sd) & (sd < sd.shift(5)), "ww": (wk < sw) & (sw < sw.shift(4))}
    return out


def flag_for(flags: dict | None, tf: str, side: str) -> pd.Series | None:
    """The sector flag a trade needs: strong for a long, weak for a short."""
    if not flags:
        return None
    return flags.get(("d" if tf in ("D", "S", "ST") else "w") + ("w" if side == "short" else ""))


def _asof(flag: pd.Series | None, date: pd.Timestamp) -> bool:
    if flag is None or not len(flag):
        return False
    i = flag.index.searchsorted(date, side="right") - 1
    return bool(flag.iloc[i]) if i >= 0 else False


# ---------------------------------------------------------------- weekly helpers
_WK: dict = {}


def _weekly(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """The stock's weekly bars and their 30-week average (cached: the trailing exit asks for it once per signal)."""
    key = (id(df), len(df), str(df.index[-1]))
    if key not in _WK:
        if len(_WK) > 8:
            _WK.clear()
        wk = weekly_bars(df.set_axis(pd.DatetimeIndex(df.index).normalize()))
        _WK[key] = (wk, pd.Series(wk["close"].to_numpy(float)).rolling(TF["W"]["n"]).mean().to_numpy())
    return _WK[key]


def breadth_weekly(frames: dict[str, pd.DataFrame]) -> pd.Series:
    """Market breadth by week-ending Friday: the share (0-1) of the stocks in `frames` whose weekly close is above their own 30-week average."""
    wc = pd.DataFrame({s: weekly_bars(df.set_axis(pd.DatetimeIndex(df.index).normalize()))["close"] for s, df in frames.items()}).sort_index()
    avg = wc.rolling(TF["W"]["n"]).mean()
    return ((wc > avg).where(wc.notna() & avg.notna())).mean(axis=1)


def breadth_daily(frames: dict[str, pd.DataFrame]) -> pd.Series:
    """Market breadth by session: the share (0-1) of the stocks in `frames` whose close is above their own 50-session average (the daily list's market gauge)."""
    close = pd.DataFrame({s: df["close"].set_axis(pd.DatetimeIndex(df.index).normalize()) for s, df in frames.items()}).sort_index()
    avg = close.rolling(50).mean()
    return ((close > avg).where(close.notna() & avg.notna())).mean(axis=1)


def _val(series: pd.Series | None, date: pd.Timestamp) -> float | None:
    """The last known value of a date-indexed series at or before `date`, None when unknown."""
    if series is None or not len(series):
        return None
    v = series.asof(pd.Timestamp(date).normalize())
    return None if pd.isna(v) else float(v)


def breadth_at(breadth: pd.Series | None, date: pd.Timestamp) -> float | None:
    """The breadth of the week ending `date` (the last known one at or before it) as a percentage, None when unknown."""
    if breadth is None or not len(breadth):
        return None
    v = breadth.asof(pd.Timestamp(date).normalize())
    return None if pd.isna(v) else float(round(v * 100, 1))


# ---------------------------------------------------------------- the signals
def _atr14(H: np.ndarray, L: np.ndarray, C: np.ndarray) -> np.ndarray:
    tr = np.r_[np.nan, np.maximum.reduce([H[1:] - L[1:], np.abs(H[1:] - C[:-1]), np.abs(L[1:] - C[:-1])])]
    return pd.Series(tr).rolling(14).mean().to_numpy()


def _weekly_stop(wL: np.ndarray, wH: np.ndarray, wsma: np.ndarray, w: int, long: bool, cfg: dict) -> float:
    """The weekly crossover's stop. `stop_mode` "candle" (the long, from late Dec 2026): 0.1% under the signal candle's low. "sma" (the short; the long's rule from mid Dec 2026): the LOWER of the breakout candle's low and the 30-week average (the higher of the candle's high and the
    average for a short), 0.1% beyond it. "lows" is the earlier rule (the lower of this week's and the previous week's low, the higher of the highs for a short)."""
    if cfg.get("stop_mode") == "lows":
        return min(wL[w], wL[w - 1]) * (1 - STOP_BUFFER) if long else max(wH[w], wH[w - 1]) * (1 + STOP_BUFFER)
    if cfg.get("stop_mode") == "candle" and long:                                  # Dec 2026, your rule: just under the signal candle's low (the short keeps "sma")
        return wL[w] * (1 - STOP_BUFFER)
    return min(wL[w], wsma[w]) * (1 - STOP_BUFFER) if long else max(wH[w], wsma[w]) * (1 + STOP_BUFFER)


def _upper_wick(o: float, h: float, l: float, c: float, frac: float) -> bool:
    """The candle has an upper wick - a stick above its body, the high well over the open and the close - of at least `frac` of its whole range (high - low)."""
    rng = h - l
    return frac <= 0 or (rng > 0 and (h - max(o, c)) >= frac * rng)


def signals(df: pd.DataFrame, tf: str, sector_flag: pd.Series | None, side: str = "long", mom: pd.Series | None = None) -> list[dict]:
    """Every crossover in the stock's history (see the module docstring): the signal candle's index `i` in daily bars, its `date`, the trigger price `entry` (above its high for a long, below
    its low for a short), the `stop`, no target, the volume ratio `vr` (the candle's volume against the 20 sessions / weeks before it), the average's slope `slope` (% over 10 sessions / 8 weeks)
    and whether the sector supported the side (information only). Nothing looks ahead."""
    cfg = TF[tf]
    long = side == "long"
    if df is None or len(df) < 260:
        return []
    if tf == "S":
        return support_signals(df, sector_flag) if long else []                                   # the support lists are long only
    if tf == "WS":
        return weekly_support_signals(df, sector_flag) if long else []
    if tf == "ST":
        return st_signals(df, sector_flag, mom) if long else []                                   # the momentum screener is long only
    dates = pd.DatetimeIndex(df.index).normalize()
    O, H, L, C = (df[c].to_numpy(float) for c in ("open", "high", "low", "close"))
    V = df["volume"].to_numpy(float) if "volume" in df else np.full(len(df), np.nan)
    out = []
    if tf == "D":
        sma, atr = pd.Series(C).rolling(cfg["n"]).mean().to_numpy(), _atr14(H, L, C)
        sma50, sma200 = pd.Series(C).rolling(50).mean().to_numpy(), pd.Series(C).rolling(200).mean().to_numpy()
        for t in range(60, len(C)):
            if np.isnan(sma[t - 1]) or np.isnan(sma[t - 10]) or np.isnan(atr[t]):
                continue
            if long:
                if not (C[t] > O[t] and C[t] > sma[t] and C[t - 1] <= sma[t - 1]):
                    continue
                entry, stop = float(H[t]), float(L[t] * (1 - STOP_BUFFER) - cfg["stop_atr"] * atr[t])
            else:
                if not (C[t] < O[t] and C[t] < sma[t] and C[t - 1] >= sma[t - 1] and _upper_wick(O[t], H[t], L[t], C[t], cfg["short_wick"])
                        and sma[t] < sma50[t] and C[t] < sma50[t] and C[t] < sma200[t] and sma50[t] < sma50[t - 10]):                  # only a stock already in a down-trend
                    continue
                entry, stop = float(L[t]), float(H[t] * (1 + STOP_BUFFER))
            if not cfg["min_risk"] <= abs(entry - stop) / entry * 100 <= cfg["max_risk"]:
                continue
            base = V[t - 20:t].mean() if t >= 20 else np.nan
            out.append({"tf": "D", "side": side, "i": t, "date": dates[t], "sma": float(sma[t]), "slope": float((sma[t] / sma[t - 10] - 1) * 100), "entry": entry, "stop": stop, "target": None,
                        "target_kind": "trail" if long else "time", "risk_pct": abs(entry - stop) / entry * 100, "reward_pct": None, "rr": None, "vr": float(V[t] / base) if base and base > 0 else None,
                        "sector_ok": _asof(sector_flag, dates[t])})
        return out
    wk = weekly_bars(df.set_axis(dates))
    wO, wH, wL, wC = (wk[c].to_numpy(float) for c in ("open", "high", "low", "close"))
    wV = wk["volume"].to_numpy(float) if "volume" in wk else np.full(len(wk), np.nan)
    wd = wk.index
    wsma = pd.Series(wC).rolling(cfg["n"]).mean().to_numpy()
    for w in range(40, len(wC)):
        if np.isnan(wsma[w - 1]) or np.isnan(wsma[w - 8]) or np.isnan(wsma[w - 4]):
            continue
        if long:
            if not (wC[w] > wO[w] and wC[w] > wsma[w] and wC[w - 1] <= wsma[w - 1] and wsma[w] > wsma[w - 4]):          # the average must be rising: above where it was 4 weeks ago
                continue
            entry, stop = float(wH[w]), float(_weekly_stop(wL, wH, wsma, w, True, cfg))
        else:
            if not (wC[w] < wO[w] and wC[w] < wsma[w] and wC[w - 1] >= wsma[w - 1] and wsma[w] < wsma[w - 4] and _upper_wick(wO[w], wH[w], wL[w], wC[w], cfg["short_wick"])):          # the mirror: the average must be falling
                continue
            entry, stop = float(wL[w]), float(_weekly_stop(wL, wH, wsma, w, False, cfg))
        if not cfg["min_risk"] <= abs(entry - stop) / entry * 100 <= cfg["max_risk"]:
            continue
        base = np.nanmean(wV[w - 20:w]) if w >= 20 else np.nan
        out.append({"tf": "W", "side": side, "i": int(np.searchsorted(dates.values, wd.values[w], side="right")) - 1, "date": wd[w], "sma": float(wsma[w]), "slope": float((wsma[w] / wsma[w - 8] - 1) * 100),
                    "entry": entry, "stop": stop, "target": None, "target_kind": "trail", "risk_pct": abs(entry - stop) / entry * 100, "reward_pct": None, "rr": None,
                    "vr": float(wV[w] / base) if base and base > 0 else None, "sector_ok": _asof(sector_flag, wd[w])})
    return out


def supertrend(H: np.ndarray, L: np.ndarray, C: np.ndarray, period: int = ST_PERIOD, mult: float = ST_MULT) -> tuple[np.ndarray, np.ndarray]:
    """The Supertrend (the usual TradingView form): the ATR by Wilder's smoothing of the true range, bands = (high + low) / 2 -/+ `mult` x ATR carried forward. Returns (line, up): the
    line is the lower band in a green phase and the upper band in a red one, `up[t]` is True while it is green. A close over the upper band turns it green, a close under the lower band red."""
    n = len(C)
    tr = np.r_[H[0] - L[0], np.maximum.reduce([H[1:] - L[1:], np.abs(H[1:] - C[:-1]), np.abs(L[1:] - C[:-1])])] if n else np.array([])
    atr = np.full(n, np.nan)
    if n > period:
        atr[period - 1] = tr[:period].mean()
        for i in range(period, n):
            atr[i] = (atr[i - 1] * (period - 1) + tr[i]) / period
    hl2 = (H + L) / 2
    ub, lb = hl2 + mult * atr, hl2 - mult * atr
    fu, fl = ub.copy(), lb.copy()
    up = np.zeros(n, bool)
    line = np.full(n, np.nan)
    for i in range(period, n):
        if i > period:
            fu[i] = ub[i] if (ub[i] < fu[i - 1] or C[i - 1] > fu[i - 1]) else fu[i - 1]
            fl[i] = lb[i] if (lb[i] > fl[i - 1] or C[i - 1] < fl[i - 1]) else fl[i - 1]
            up[i] = (not C[i] < fl[i]) if up[i - 1] else bool(C[i] > fu[i])
        else:
            up[i] = bool(C[i] > fu[i])
        line[i] = fl[i] if up[i] else fu[i]
    return line, up


def momentum_rank(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Each stock's momentum rank by session, 0-1 (1 = the strongest of `frames`): the average of its percentile ranks of the 20- and 60-session returns - the dashboard's momentum rank."""
    close = pd.DataFrame({s: df["close"].set_axis(pd.DatetimeIndex(df.index).normalize()) for s, df in frames.items()}).sort_index()
    return (close.pct_change(20, fill_method=None).rank(axis=1, pct=True) + close.pct_change(60, fill_method=None).rank(axis=1, pct=True)) / 2


def st_signals(df: pd.DataFrame, sector_flag: pd.Series | None = None, mom: pd.Series | None = None) -> list[dict]:
    """The momentum screener's signal candles (see the constants): the Supertrend turns green on a GREEN candle that closes over the 21-day average, its volume at least the average volume of the
    red candles of the last 10 sessions, and - when `mom` (this stock's momentum rank by date) is given - a rank in the top 20%. Entry above the candle's high next session only, stop 0.1% under
    its low (risk 0.3-20%), no target. `vr` = the candle's volume over the red candles' average volume. Nothing looks ahead."""
    cfg = TF["ST"]
    dates = pd.DatetimeIndex(df.index).normalize()
    O, H, L, C = (df[c].to_numpy(float) for c in ("open", "high", "low", "close"))
    V = df["volume"].to_numpy(float) if "volume" in df else np.full(len(df), np.nan)
    line, up = supertrend(H, L, C)
    sma = pd.Series(C).rolling(cfg["n"]).mean().to_numpy()
    out = []
    for t in range(max(60, ST_PERIOD + 2), len(C)):
        if not (up[t] and not up[t - 1] and C[t] > O[t] and C[t] > sma[t] and not np.isnan(sma[t - 10])):
            continue
        reds = [k for k in range(t - ST_VOL_BACK, t) if C[k] < O[k]]
        base = np.nanmean(V[reds]) if reds else np.nan
        if not base > 0 or not V[t] >= base:
            continue
        rank = _val(mom, dates[t]) if mom is not None else None
        if mom is not None and not (rank is not None and rank >= ST_MOM_MIN):
            continue
        entry, stop = float(H[t]), float(L[t] * (1 - STOP_BUFFER))
        if not cfg["min_risk"] <= (entry - stop) / entry * 100 <= cfg["max_risk"]:
            continue
        out.append({"tf": "ST", "side": "long", "i": t, "date": dates[t], "sma": float(sma[t]), "slope": float((sma[t] / sma[t - 10] - 1) * 100), "entry": entry, "stop": stop, "target": None,
                    "target_kind": "time", "risk_pct": (entry - stop) / entry * 100, "reward_pct": None, "rr": None, "vr": float(V[t] / base), "sector_ok": _asof(sector_flag, dates[t]),
                    "mom": None if rank is None else float(rank * 100), "st_line": float(line[t])})
    return out


def _outcome_st(df: pd.DataFrame, sig: dict) -> dict | None:
    """The screener's trade as taken: a stop order above the candle's high on the NEXT session only (filled at the trigger, or at the open on a gap); stop first (a gap through it fills at the open);
    out at the close of the 20th session (`ST_HOLD`), or at the next open after the first close under the Supertrend line (a red phase). `exit_due` marks a trade whose latest close is under the line: it is sold
    at the next open. Still held at the end of the data: reason "open"."""
    O, H, L, C = (df[c].to_numpy(float) for c in ("open", "high", "low", "close"))
    n = len(C)
    e = sig["i"] + 1
    if e >= n or not H[e] > sig["entry"]:
        return None
    entry, stop = max(O[e], sig["entry"]), sig["stop"]
    _, up = supertrend(H, L, C)
    last = min(n, e + ST_HOLD) - 1
    for k in range(e, last + 1):
        if k > e and O[k] <= stop:
            return {"entry_i": e, "entry": float(entry), "exit_i": k, "exit": float(O[k]), "reason": "stop"}
        if L[k] <= stop:
            return {"entry_i": e, "entry": float(entry), "exit_i": k, "exit": float(stop), "reason": "stop"}
        if not up[k] and k < e + ST_HOLD - 1:
            if k + 1 < n:
                return {"entry_i": e, "entry": float(entry), "exit_i": k + 1, "exit": float(O[k + 1]), "reason": "trail"}
            return {"entry_i": e, "entry": float(entry), "exit_i": k, "exit": float(C[k]), "reason": "open", "exit_due": True}
    return {"entry_i": e, "entry": float(entry), "exit_i": last, "exit": float(C[last]), "reason": "time" if e + ST_HOLD <= n else "open"}


def live_st(df: pd.DataFrame, sector_flag: pd.Series | None, mom: pd.Series | None) -> list[dict]:
    """The screener's setups that can still be traded as of the last close: the signal candle is up to 12 sessions old - 'waiting' while it is the last candle (the stop order is for the next
    session), 'triggered' while the trade is held (not stopped, not past its 20th session, the Supertrend not red at the last close)."""
    n = len(df)
    out = []
    for sig in st_signals(df, sector_flag, mom):
        age = n - 1 - sig["i"]
        if age > ST_HOLD + 2:
            continue
        tr = outcome(df, sig)
        if tr is None:
            if age:
                continue
            status, entry = "waiting", sig["entry"]
        else:
            if tr["reason"] in ("stop", "trail", "time") or tr.get("exit_due"):
                continue
            status, entry = "triggered", tr["entry"]
        out.append({**sig, "status": status, "exit_watch": None, "entry": float(entry), "price": float(df["close"].iloc[-1]), "risk_pct": (entry - sig["stop"]) / entry * 100, "age": age})
    return out


def st_stats(frames: dict[str, pd.DataFrame], rank: pd.DataFrame) -> dict:
    """What the screener did in the past (the page shows it): the closed trades of every setup in `frames`, the share whose best price in the week of the entry (5 sessions) reached +3% over the
    entry, the median best gain of that week and the average result of the trade as taken (after costs)."""
    n, reach, best, res = 0, 0, [], []
    for symbol, df in frames.items():
        if len(df) < 260 or symbol not in rank:
            continue
        H = df["high"].to_numpy(float)
        for sig in st_signals(df, None, rank[symbol]):
            tr = outcome(df, sig)
            if tr is None or tr["reason"] == "open" or tr["entry_i"] + 4 >= len(df):
                continue
            e = tr["entry_i"]
            mfe = (H[e:e + 5].max() / tr["entry"] - 1) * 100
            n += 1
            reach += mfe >= 3.0
            best.append(mfe)
            res.append(pct_and_r(tr, sig)[0])
    return {"n": n, "reach3_pct": round(100 * reach / n, 1) if n else None, "median_best_pct": round(float(np.median(best)), 1) if n else None, "avg_pct": round(float(np.mean(res)), 2) if n else None,
            "wins_pct": round(100 * float(np.mean([x > 0 for x in res])), 1) if n else None}


def _plan(entry: float, stop: float, wH: np.ndarray, w: int) -> dict | None:
    """Target and reward:risk of the support trade: the next weekly resistance when it pays at least MIN_RR (capped at MAX_RR), else DEFAULT_RR."""
    risk = entry - stop
    if not risk > 0:
        return None
    res = pa.next_resistance(wH, w, entry + 0.5 * risk, P) if w >= 20 else None
    ok = res is not None and (res - entry) / risk >= MIN_RR
    target, kind = (min(res, entry + MAX_RR * risk), "resistance") if ok else (entry + DEFAULT_RR * risk, "3R")
    return {"target": float(target), "target_kind": kind, "risk_pct": risk / entry * 100, "reward_pct": (target / entry - 1) * 100, "rr": (target - entry) / risk}


def support_signals(df: pd.DataFrame, sector_flag: pd.Series | None = None) -> list[dict]:
    """The daily 21-day SUPPORT setup (long): the average is clearly rising (higher than 3 sessions ago and up 1% or more over 10 sessions), the stock is in an up-trend (the 21-day average
    above the 50-day average and the close above it) and a GREEN candle closes at or above the average with its low within 1.5% above it (and no more than 3% under it). Buy above its high on
    the next session, stop 0.1% under its low (risk 0.5-8%), target the next weekly resistance (capped at 4R, at least 1.5R) or 3R. Nothing looks ahead."""
    cfg = TF["S"]
    dates = pd.DatetimeIndex(df.index).normalize()
    O, H, L, C = (df[c].to_numpy(float) for c in ("open", "high", "low", "close"))
    V = df["volume"].to_numpy(float) if "volume" in df else np.full(len(df), np.nan)
    wk = weekly_bars(df.set_axis(dates))
    wH = wk["high"].to_numpy(float)
    wk_of = np.searchsorted(wk.index.values, dates.values, side="left") - 1                  # the last week that closed before each session's own week
    sma, sma50 = pd.Series(C).rolling(cfg["n"]).mean().to_numpy(), pd.Series(C).rolling(50).mean().to_numpy()
    sb, up_n = cfg["slope_bars"], cfg["short_up"]
    out = []
    for t in range(60, len(C)):
        a = sma[t]
        if np.isnan(sma[t - sb]) or np.isnan(sma50[t]):
            continue
        if not (a > sma[t - up_n] and a / sma[t - sb] - 1 >= cfg["slope_pct"] / 100 and a > sma50[t] and C[t] > sma50[t]):
            continue
        if not (C[t] > O[t] and C[t] >= a and L[t] <= a * (1 + cfg["near_pct"] / 100) and L[t] >= a * (1 - cfg["below_pct"] / 100)):
            continue
        entry, stop = float(H[t]), float(L[t] * (1 - STOP_BUFFER))
        if not cfg["min_risk"] <= (entry - stop) / entry * 100 <= cfg["max_risk"]:
            continue
        pl = _plan(entry, stop, wH, int(wk_of[t]))
        if pl is None:
            continue
        base = V[t - 20:t].mean() if t >= 20 else np.nan
        out.append({"tf": "S", "side": "long", "i": t, "w": int(wk_of[t]), "date": dates[t], "sma": float(a), "slope": float((a / sma[t - sb] - 1) * 100), "entry": entry, "stop": stop, **pl,
                    "vr": float(V[t] / base) if base and base > 0 else None, "sector_ok": _asof(sector_flag, dates[t])})
    return out


def weekly_support_signals(df: pd.DataFrame, sector_flag: pd.Series | None = None) -> list[dict]:
    """The weekly 30-week SUPPORT setup (long): the average is higher than 4 weeks ago and up 1% or more over 8 weeks, the close is above it (up to 1% under is still support) and the
    average is above where it was 20 weeks ago, and a GREEN weekly candle closes there with its low within 3% above the average (no more than 5% under it). Buy above its high during the next
    week; the stop is 0.1% under the signal candle's low (risk 1-8%); no target - the weekly-close exit starts once the trade has reached 1:1 (`_outcome_weekly_trail`). Nothing looks ahead."""
    cfg = TF["WS"]
    dates = pd.DatetimeIndex(df.index).normalize()
    wk = weekly_bars(df.set_axis(dates))
    wO, wH, wL, wC = (wk[c].to_numpy(float) for c in ("open", "high", "low", "close"))
    wV = wk["volume"].to_numpy(float) if "volume" in wk else np.full(len(wk), np.nan)
    wsma = pd.Series(wC).rolling(cfg["n"]).mean().to_numpy()
    sb, up_n, under = cfg["slope_bars"], cfg["short_up"], cfg["close_under_pct"] / 100
    out = []
    for w in range(40, len(wC)):
        a = wsma[w]
        if np.isnan(wsma[w - sb]):
            continue
        if not (a > wsma[w - up_n] and a / wsma[w - sb] - 1 >= cfg["slope_pct"] / 100 and wC[w] > a * (1 - under) and (w < 50 or a > wsma[w - 20])):
            continue
        if not (wC[w] > wO[w] and wC[w] >= a * (1 - under) and wL[w] <= a * (1 + cfg["near_pct"] / 100) and wL[w] >= a * (1 - cfg["below_pct"] / 100)):
            continue
        entry, stop = float(wH[w]), float(wL[w] * (1 - STOP_BUFFER))                    # Dec 2026: under the signal candle's low (was the lower of it and the previous week's low)
        if not cfg["min_risk"] <= (entry - stop) / entry * 100 <= cfg["max_risk"]:
            continue
        base = np.nanmean(wV[w - 20:w]) if w >= 20 else np.nan
        out.append({"tf": "WS", "side": "long", "i": int(np.searchsorted(dates.values, wk.index.values[w], side="right")) - 1, "w": w, "date": wk.index[w], "sma": float(a),
                    "slope": float((a / wsma[w - sb] - 1) * 100), "entry": entry, "stop": stop, "target": None, "target_kind": "trail", "risk_pct": (entry - stop) / entry * 100, "reward_pct": None, "rr": None,
                    "vr": float(wV[w] / base) if base and base > 0 else None, "close_pct": float((wC[w] / a - 1) * 100), "sector_ok": _asof(sector_flag, wk.index[w])})
    return out


def _outcome_weekly_trail(df: pd.DataFrame, sig: dict, arm_r: float | None = ARM_R) -> dict | None:
    """The weekly support and weekly crossover (long) trade as taken: the buy-stop fills in the week after the signal; stop first (a gap through it fills at the open). Until the price has
    reached `arm_r` times the risk above the entry (1:1) only that stop counts; from then on the trade is also sold after a WEEKLY CLOSE below the 30-week average (read at the week's last
    session), at the next session's open - the Monday. `armed` says whether 1:1 has been reached. `exit_due` marks a trade whose latest completed week closed under the average: it is
    sold at the next open. Still held at the end of the data = reason "open"."""
    dates = pd.DatetimeIndex(df.index).normalize()
    O, H, L, C = (df[c].to_numpy(float) for c in ("open", "high", "low", "close"))
    n = len(C)
    wk, wsma = _weekly(df)
    wd, wC = wk.index, wk["close"].to_numpy(float)
    a = sig["i"] + 1
    b = int(np.searchsorted(dates.values, np.datetime64(sig["date"] + pd.Timedelta(days=7)), side="right"))
    e = next((k for k in range(a, min(n, b)) if H[k] > sig["entry"]), None)
    if e is None:
        return None
    entry, stop = max(O[e], sig["entry"]), sig["stop"]
    armed = arm_r is None
    wk_of = np.searchsorted(wd.values, dates.values, side="left")
    for k in range(e, n):
        if k > e and O[k] <= stop:
            return {"entry_i": e, "entry": float(entry), "exit_i": k, "exit": float(O[k]), "reason": "stop", "armed": armed}
        if L[k] <= stop:
            return {"entry_i": e, "entry": float(entry), "exit_i": k, "exit": float(stop), "reason": "stop", "armed": armed}
        if not armed and H[k] >= entry + arm_r * (entry - stop):
            armed = True                                                             # 1:1 reached: from now on a weekly close under the average sells it
        w = int(wk_of[k])
        if not armed or w >= len(wC) or np.isnan(wsma[w]):
            continue
        week_over = (k + 1 < n and wk_of[k + 1] != w) or (k + 1 >= n and dates[k] >= wd[w].normalize())
        if week_over and wC[w] < wsma[w]:
            if k + 1 < n:
                return {"entry_i": e, "entry": float(entry), "exit_i": k + 1, "exit": float(O[k + 1]), "reason": "trail", "armed": True}
            return {"entry_i": e, "entry": float(entry), "exit_i": k, "exit": float(C[k]), "reason": "open", "exit_due": True, "armed": True}
    return {"entry_i": e, "entry": float(entry), "exit_i": n - 1, "exit": float(C[-1]), "reason": "open", "armed": armed}


def _outcome_target(df: pd.DataFrame, sig: dict) -> dict | None:
    """The support trade as taken: a stop order above the signal candle's high on the NEXT session only, filled at the trigger (or the open on a gap); stop first (a gap through it fills at the
    open), the target a limit, a time exit at the close after `max_hold` sessions. None when the order never fills."""
    O, H, L, C = (df[c].to_numpy(float) for c in ("open", "high", "low", "close"))
    n, cfg = len(C), TF["S"]
    e = sig["i"] + 1
    if e >= n or not H[e] > sig["entry"]:
        return None
    entry = max(O[e], sig["entry"])
    stop, target = sig["stop"], sig["target"]
    for k in range(e, min(n, e + cfg["max_hold"])):
        if k > e and O[k] <= stop:
            return {"entry_i": e, "entry": float(entry), "exit_i": k, "exit": float(O[k]), "reason": "stop"}
        if L[k] <= stop:
            return {"entry_i": e, "entry": float(entry), "exit_i": k, "exit": float(stop), "reason": "stop"}
        if H[k] >= target:
            return {"entry_i": e, "entry": float(entry), "exit_i": k, "exit": float(max(target, O[k]) if k > e and O[k] > target else target), "reason": "target"}
    k = min(n, e + cfg["max_hold"]) - 1
    return {"entry_i": e, "entry": float(entry), "exit_i": k, "exit": float(C[k]), "reason": "time" if e + cfg["max_hold"] <= n else "open"}


def outcome(df: pd.DataFrame, sig: dict) -> dict | None:
    """The trade as taken. Entry: a stop order at the signal candle's extreme on the NEXT session only (daily) / during the next week (weekly), filled at the trigger or at the open when it gaps
    through. The stop is `sig["stop"]` (a gap through it fills at the open). No target: after the candle of the period that closed on the wrong side of the average (a red close under it for a long,
    a green close over it for a short) the trade is closed in the NEXT period as soon as it trades through that candle's low (high for a short) - at that level, at the open when it gaps through.
    A period that does not break it forgets the signal. Still held at the end of the data: reason "open" (`watch` = the level the next session must not break, when the last period armed one);
    held for `hold` sessions: "time"."""
    if sig["tf"] == "S":
        return _outcome_target(df, sig)
    if sig["tf"] == "WS" or (sig["tf"] == "W" and sig.get("side", "long") == "long"):
        return _outcome_weekly_trail(df, sig)                                      # Dec 2026: the weekly long lists share one exit (stop at the candle's low, weekly-close exit after 1:1)
    if sig["tf"] == "ST":
        return _outcome_st(df, sig)
    long = sig.get("side", "long") == "long"
    dates = pd.DatetimeIndex(df.index).normalize()
    O, H, L, C = (df[c].to_numpy(float) for c in ("open", "high", "low", "close"))
    n, cfg = len(C), TF[sig["tf"]]
    if sig["tf"] == "D":
        per, pO, pH, pL, pC, psma = np.arange(n), O, H, L, C, pd.Series(C).rolling(cfg["n"]).mean().to_numpy()
        window = range(sig["i"] + 1, min(n, sig["i"] + 2))
        complete = lambda k: True                                                                           # noqa: E731
    else:
        wk, psma = _weekly(df)
        wd = wk.index
        pO, pH, pL, pC = (wk[c].to_numpy(float) for c in ("open", "high", "low", "close"))
        per = np.searchsorted(wd.values, dates.values, side="left")
        b = int(np.searchsorted(dates.values, np.datetime64(sig["date"] + pd.Timedelta(days=7)), side="right"))
        window = range(sig["i"] + 1, min(n, b))
        complete = lambda k: (k + 1 < n and per[k + 1] != per[k]) or (k + 1 >= n and dates[k] >= wd[per[k]].normalize())      # noqa: E731
    e = next((k for k in window if (H[k] > sig["entry"] if long else L[k] < sig["entry"])), None)
    if e is None:
        return None
    entry = max(O[e], sig["entry"]) if long else min(O[e], sig["entry"])
    stop = sig["stop"]
    level, armed = None, -1
    time_exit = not long and sig["tf"] == "D"                                                               # the daily short has no exit signal: covered at the close of its 10th session
    hold = cfg["short_hold"] if time_exit else cfg["hold"]
    last = min(n, e + hold) - 1
    for k in range(e, last + 1):
        p = per[k]
        if level is not None and p > armed:
            if p == armed + 1:
                if (L[k] <= level) if long else (H[k] >= level):                                            # the next period broke the red (green) candle's low (high)
                    px = min(O[k], level) if long else max(O[k], level)
                    return {"entry_i": e, "entry": float(entry), "exit_i": k, "exit": float(px), "reason": "trail"}
            else:
                level = None
        if k > e and (O[k] <= stop if long else O[k] >= stop):
            return {"entry_i": e, "entry": float(entry), "exit_i": k, "exit": float(O[k]), "reason": "stop"}
        if (L[k] <= stop) if long else (H[k] >= stop):
            return {"entry_i": e, "entry": float(entry), "exit_i": k, "exit": float(stop), "reason": "stop"}
        if not time_exit and p < len(pC) and complete(k) and not np.isnan(psma[p]):
            wrong = (pC[p] < pO[p] and pC[p] < psma[p]) if long else (pC[p] > pO[p] and pC[p] > psma[p])
            if wrong:
                level, armed = float(pL[p] if long else pH[p]), p
    return {"entry_i": e, "entry": float(entry), "exit_i": last, "exit": float(C[last]), "reason": "time" if e + hold <= n else "open",
            "watch": level if level is not None and last == n - 1 and armed == per[n - 1] else None}


def pct_and_r(trade: dict, sig: dict) -> tuple[float, float]:
    sg = 1 if sig.get("side", "long") == "long" else -1
    pct = sg * (trade["exit"] / trade["entry"] - 1) * 100 - COST_PCT
    risk_pct = sg * (trade["entry"] - sig["stop"]) / trade["entry"] * 100
    return pct, pct / risk_pct if risk_pct > 0 else float("nan")


# ---------------------------------------------------------------- the live list
CANDLES = {"D": 90, "W": 80, "S": 90, "WS": 80, "ST": 90}
WEEKLY = ("W", "WS")                # the weekly lists (30-week average): crossover and support
HIST_TF = {"D": 0, "W": 1, "S": 2, "WS": 3, "ST": 4}


def live(df: pd.DataFrame, tf: str, sector_flag: pd.Series | None, asof: pd.Timestamp, side: str = "long", mom: pd.Series | None = None) -> list[dict]:
    """The setups that can still be traded as of the last close. Daily: the signal candle is up to CROSS_LIVE_DAYS sessions old - 'waiting' while it is the last candle (the stop order is for the
    next session), 'triggered' while the trade is held (the next session went through it and neither the stop nor the exit signal has fired). Weekly: the same over the last CROSS_LIVE_WEEKS weeks.
    `exit_watch` is the level the next session (week) must not break when the last period armed the exit."""
    if tf in SUPPORT:
        return live_support(df, tf, sector_flag, asof) if side == "long" else []
    if tf == "ST":
        return live_st(df, sector_flag, mom) if side == "long" else []
    n = len(df)
    sg = 1 if side == "long" else -1
    out = []
    for sig in signals(df, tf, sector_flag, side):
        if sig["tf"] == "W" and sig["date"] > asof:
            continue                                                                # a weekly candle stamped with its Friday counts once that day has closed
        age = (n - 1 - sig["i"]) if sig["tf"] == "D" else None
        if sig["tf"] == "D" and age > CROSS_LIVE_DAYS:
            continue
        if sig["tf"] == "W" and (asof - sig["date"]).days > CROSS_LIVE_WEEKS * 7:
            continue
        tr = outcome(df, sig)
        if tr is None:
            fresh = (sig["tf"] == "D" and age == 0) or (sig["tf"] == "W" and (asof - sig["date"]).days < 7)
            if not fresh:
                continue
            status, entry = "waiting", sig["entry"]
        else:
            if tr["reason"] in ("stop", "trail", "time") or tr.get("exit_due"):
                continue                                                           # already stopped, or the exit signal has fired (or is due at the next open)
            status, entry = "triggered", tr["entry"]
        out.append({**sig, "status": status, "exit_watch": tr.get("watch") if tr else None, "entry": float(entry), "price": float(df["close"].iloc[-1]),
                    "risk_pct": sg * (entry - sig["stop"]) / entry * 100, "age": age})
    return out


def live_support(df: pd.DataFrame, tf: str, sector_flag: pd.Series | None, asof: pd.Timestamp) -> list[dict]:
    """The support setups that can still be traded as of the last close. Daily: the signal candle is one of the last 3 sessions - 'waiting' while it is the last candle (the stop order is for the
    next session), 'triggered' when the next session went through it and neither the stop nor the target has been reached. Weekly: one of the last 5 weeks - waiting while the next week has not
    gone through the high, triggered afterwards until the stop or the weekly close under the average has called the exit (`exit_due`)."""
    n = len(df)
    out = []
    for sig in signals(df, tf, sector_flag, "long"):
        if tf == "WS":
            if sig["date"] > asof or (asof - sig["date"]).days > 35:
                continue
            age = None
            fresh = (asof - sig["date"]).days < 7
        else:
            age = n - 1 - sig["i"]
            if age > 3:
                continue
            fresh = age == 0
        tr = outcome(df, sig)
        if tr is None:
            if not fresh:
                continue
            status, entry = "waiting", sig["entry"]
        else:
            if tr["reason"] in ("stop", "target", "trail") or tr["exit_i"] < n - 1 or tr.get("exit_due"):
                continue
            status, entry = "triggered", tr["entry"]
            risk = (entry - sig["stop"]) / entry * 100
            if not 0 < risk <= TF[tf]["max_risk"] * 1.5 or (sig["target"] is not None and sig["target"] / entry - 1 <= 0):
                continue
        trail = sig["target"] is None
        out.append({**sig, "status": status, "exit_watch": None, "entry": float(entry), "price": float(df["close"].iloc[-1]), "risk_pct": (entry - sig["stop"]) / entry * 100,
                    "reward_pct": None if trail else (sig["target"] / entry - 1) * 100, "rr": None if trail else (sig["target"] - entry) / (entry - sig["stop"]), "age": age})
    return out


def build(frames: dict[str, pd.DataFrame], sectors: dict[str, str], fo: set[str], now) -> dict:
    """The sma_support.json payload: every tradable setup of both timeframes and both sides (shorts for F&O stocks only), with the sector flag and the volume ratio
    (the page filters on them), the reason in words and a small candle series per setup for the chart."""
    flags = sector_flags(frames, sectors)
    asof = max(pd.DatetimeIndex(df.index).normalize()[-1] for df in frames.values())
    breadth, breadth_d = breadth_weekly(frames), breadth_daily(frames)
    mvol, liq = market_vol(frames), turnover_rank(frames)
    mrank = momentum_rank(frames)
    rows = []
    for symbol, df in frames.items():
        sec = sectors.get(symbol)
        wk = weekly_bars(df.set_axis(pd.DatetimeIndex(df.index).normalize()))
        for tf in ("D", "W", "S", "WS", "ST"):
            cfg = TF[tf]
            bars, closes = (wk, wk["close"].to_numpy(float)) if tf in WEEKLY else (df, df["close"].to_numpy(float))
            bars = bars.tail(CANDLES[tf])
            avg = pd.Series(closes).rolling(cfg["n"]).mean().to_numpy()[-len(bars):]
            for side in SIDES:
                if side == "short" and (symbol not in fo or tf in SUPPORT or tf == "ST"):
                    continue
                found = live(df, tf, flag_for(flags.get(sec), tf, side), asof, side, mrank[symbol] if tf == "ST" and symbol in mrank else None)
                for r in sorted(found, key=lambda x: x["date"])[-1:]:                      # the latest signal per stock, timeframe and side
                    rows.append({
                        "symbol": symbol, "fo": symbol in fo, "sector": sec, "tf": tf, "side": side, "status": r["status"], "age": r["age"], "signal_date": r["date"].strftime("%Y-%m-%d"),
                        "price": round(r["price"], 2), "sma": round(r["sma"], 2), "slope": round(r["slope"], 1), "entry": round(r["entry"], 2), "stop": round(r["stop"], 2),
                        "target": None if r["target"] is None else round(r["target"], 2), "target_kind": r["target_kind"], "trail": r["target_kind"] == "trail", "risk_pct": round(r["risk_pct"], 2),
                        "reward_pct": None if r["reward_pct"] is None else round(r["reward_pct"], 2), "rr": None if r["rr"] is None else round(r["rr"], 2),
                        "breadth": breadth_at(breadth if tf in WEEKLY else breadth_d, r["date"]), "exit_watch": None if r.get("exit_watch") is None else round(r["exit_watch"], 2),
                        "mom": None if r.get("mom") is None else round(r["mom"]), "ath_pct": ath_context(df, r["date"])[0], "ath_days": ath_context(df, r["date"])[1],
                        "quality": bool(side == "long" and (crossover_quality(breadth_at(breadth_d, r["date"]), _val(mvol, r["date"]), _val(liq[symbol] if symbol in liq else None, r["date"])) if tf in ("D", "S", "ST")
                                                            else weekly_quality(breadth_at(breadth, r["date"]), _val(liq[symbol] if symbol in liq else None, r["date"])))),
                        "vr": None if r["vr"] is None else round(r["vr"], 2), "sector_ok": bool(r["sector_ok"]), "sector_known": sec in flags,
                        "reason": reason(r, cfg),
                        "candles": {"d": [d.strftime("%Y-%m-%d") for d in pd.DatetimeIndex(bars.index).normalize()], "c": [[round(float(x), 2) for x in row] for row in bars[["open", "high", "low", "close"]].to_numpy()],
                                    "sma": [None if np.isnan(v) else round(float(v), 2) for v in avg]}})
    rows.sort(key=lambda r: (r["tf"], r["side"], -(r["vr"] or 0)))
    return {"asof": asof.strftime("%Y-%m-%d"), "updated_at": now.isoformat(), "rows": rows, "universe": len(frames), "sectors": len(flags),
            "breadth_now": breadth_at(breadth, breadth.index[-1]) if len(breadth) else None, "breadth_now_d": breadth_at(breadth_d, breadth_d.index[-1]) if len(breadth_d) else None, "gate_breadth": GATE_BREADTH,
            "market_vol_now": None if not len(mvol) or np.isnan(mvol.iloc[-1]) else round(float(mvol.iloc[-1]), 1),
            "cross_gate": {"breadth": CROSS_GATE_BREADTH, "vol": CROSS_GATE_VOL, "liq": CROSS_LIQ},
            "defaults": {k: TF[k]["vol_default"] for k in TF}, "st_stats": st_stats(frames, mrank),
            "st": {"period": ST_PERIOD, "mult": ST_MULT, "mom_min": ST_MOM_MIN, "hold": ST_HOLD}}


CROSS_LIVE_DAYS = 60                # a daily crossover stays on the live list while it is still held, up to this many sessions after the signal
CROSS_LIVE_WEEKS = 13               # ... a weekly one up to this many weeks


def market_vol(frames: dict[str, pd.DataFrame]) -> pd.Series:
    """The equal-weight market's 20-day realised volatility by session, in % a year (the crossover gate's volatility reading)."""
    close = pd.DataFrame({s: df["close"].set_axis(pd.DatetimeIndex(df.index).normalize()) for s, df in frames.items()}).sort_index()
    return close.pct_change(fill_method=None).mean(axis=1).rolling(20).std() * np.sqrt(252) * 100


def turnover_rank(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Each stock's turnover rank by session: 0-1, 1 = the most traded of `frames` (60-session median of price x volume), 0 = the least traded - the size proxy (the cap data is not in the price files)."""
    t = pd.DataFrame({s: (df["close"] * df["volume"]).set_axis(pd.DatetimeIndex(df.index).normalize()).rolling(60).median() for s, df in frames.items() if "volume" in df}).sort_index()
    return t.rank(axis=1, pct=True)


def weekly_quality(breadth_pct: float | None, liq: float | None) -> bool:
    """The weekly list's quality tag: the weekly market breadth is at least GATE_BREADTH % AND the stock is from the less traded CROSS_LIQ of the universe (mid / small caps).
    Research (Dec 2026): 347 such setups, +6.9% a trade, 2024-26 +2.5% (PF 1.69), against about 0% for the untagged ones in 2024-26."""
    ok = lambda x: x is not None and not (isinstance(x, float) and np.isnan(x))                       # noqa: E731
    return bool(ok(breadth_pct) and breadth_pct >= GATE_BREADTH and ok(liq) and liq <= CROSS_LIQ)


def crossover_quality(breadth_pct: float | None, vol: float | None, liq: float | None) -> bool:
    """The daily crossover's quality tag: a strong or restless market (breadth at least CROSS_GATE_BREADTH % or realised volatility above CROSS_GATE_VOL) in a stock from the less traded CROSS_LIQ of the universe (mid / small caps)."""
    ok = lambda x: x is not None and not (isinstance(x, float) and np.isnan(x))                       # noqa: E731
    market = (ok(breadth_pct) and breadth_pct >= CROSS_GATE_BREADTH) or (ok(vol) and vol > CROSS_GATE_VOL)
    return bool(market and ok(liq) and liq <= CROSS_LIQ)


EPOCH = pd.Timestamp("2000-01-01")
HIST_MIN_VOLUME = 1.0                       # the backtest list keeps the trades whose volume was at least this multiple of the 20-day (20-week) average
HIST_COLS = ["s", "tf", "side", "sig", "ent", "entry", "stop", "target", "ext", "exit", "out", "pct", "r", "vr", "sec", "br", "q", "sl", "ap", "ad"]
HIST_OUT = ["stop", "target", "time", "trail"]


def history(frames: dict[str, pd.DataFrame], sectors: dict[str, str], fo: set[str]) -> dict:
    """The backtest list for the page: every closed trade of the rules (both sides and timeframes, shorts for F&O stocks only) whose volume was at least
    HIST_MIN_VOLUME x its average, as compact rows - the symbol's index in `symbols`, tf (0 daily / 1 weekly), side (0 long / 1 short), the signal / entry /
    exit dates as days since 2000-01-01, the entry, stop, target and exit prices, the exit reason (0 stop / 1 target / 2 time), the net % (costs in), the R, the volume
    ratio, the sector flag, `br` (the market breadth of the signal's week/session, in %, -1 for a daily trade). The weekly long has no target (target 0, exit code 3 = sold after a weekly close under the average). The sector, volume, trend and breadth filters of the page then work on it."""
    flags = sector_flags(frames, sectors)
    breadth, breadth_d = breadth_weekly(frames), breadth_daily(frames)
    mvol, liq = market_vol(frames), turnover_rank(frames)
    mrank = momentum_rank(frames)
    symbols, rows = [], []
    day = lambda d: int((pd.Timestamp(d).normalize() - EPOCH).days)             # noqa: E731
    for symbol, df in frames.items():
        sec = sectors.get(symbol)
        dates = pd.DatetimeIndex(df.index).normalize()
        mine = []
        for tf in ("D", "W", "S", "WS", "ST"):
            for side in SIDES:
                if side == "short" and (symbol not in fo or tf in SUPPORT or tf == "ST"):
                    continue
                for sig in signals(df, tf, flag_for(flags.get(sec), tf, side), side, mrank[symbol] if tf == "ST" and symbol in mrank else None):
                    if sig["vr"] is None or sig["vr"] < HIST_MIN_VOLUME:
                        continue
                    tr = outcome(df, sig)
                    if tr is None or tr["reason"] == "open":
                        continue
                    pct, r = pct_and_r(tr, sig)
                    mine.append([0, HIST_TF[tf], 0 if side == "long" else 1, day(sig["date"]), day(dates[tr["entry_i"]]), round(tr["entry"], 2), round(sig["stop"], 2),
                                 0 if sig["target"] is None else round(sig["target"], 2), day(dates[tr["exit_i"]]), round(tr["exit"], 2), HIST_OUT.index(tr["reason"]), round(pct, 2), round(r, 2),
                                 round(sig["vr"], 2), int(bool(sig["sector_ok"])),
                                 -1 if breadth_at(breadth if tf in WEEKLY else breadth_d, sig["date"]) is None else int(round(breadth_at(breadth if tf in WEEKLY else breadth_d, sig["date"]))),
                                 int(side == "long" and (crossover_quality(breadth_at(breadth_d, sig["date"]), _val(mvol, sig["date"]), _val(liq[symbol] if symbol in liq else None, sig["date"])) if tf in ("D", "S", "ST")
                                                         else weekly_quality(breadth_at(breadth, sig["date"]), _val(liq[symbol] if symbol in liq else None, sig["date"])))), round(sig["slope"], 1), *ath_context(df, sig["date"])])
        if mine:
            symbols.append(symbol)
            rows += [[len(symbols) - 1] + m[1:] for m in mine]
    rows.sort(key=lambda x: (x[4], x[0]))
    return {"cols": HIST_COLS, "symbols": symbols, "sectors": {s: sectors.get(s) for s in symbols}, "fo": [s for s in symbols if s in fo], "rows": rows, "min_volume": HIST_MIN_VOLUME}


ATH_MIN_SESSIONS = 250                # a stock needs a year of candles before its high means anything (the build holds 6 years, so the history's first year carries no high)


def ath_context(df: pd.DataFrame, date) -> tuple[float | None, int | None]:
    """Where the stock stood against its all-time high (the highest high of the candles held, up to and including the session of `date`): the close's % under it (0 = a close at it) and the sessions since
    the high was made. None, None while the stock has less than a year of candles."""
    dates = pd.DatetimeIndex(df.index).normalize()
    j = int(dates.searchsorted(pd.Timestamp(date).normalize(), side="right")) - 1
    if j < ATH_MIN_SESSIONS:
        return None, None
    H = df["high"].to_numpy(float)[:j + 1]
    top = H.max()
    k = int(np.flatnonzero(H >= top * 0.99999)[0])
    return round(float((df["close"].to_numpy(float)[j] / top - 1) * 100), 1), int(j - k)


def reason(r: dict, cfg: dict) -> str:
    vol_ = "" if r["vr"] is None else f"; volume {r['vr']:.1f}x its {'20-week' if r['tf'] == 'WS' else '20-day'} average"
    if r["tf"] == "ST":
        rank = "" if r.get("mom") is None else f" (rank {r['mom']:.0f} of 100)"
        return (f"momentum screener: the Supertrend turned from red to green on a green candle that closed above the {cfg['name']} ({r['sma']:,.1f}), its volume {r['vr']:.1f}x the recent red candles', "
                f"in a momentum stock{rank}; buy above its high {r['entry']:,.1f}, stop {r['stop']:,.1f} under its low, no target - out at the close of the {ST_HOLD}th session or at the next "
                f"open after the Supertrend turns red again")
    if r["tf"] == "S":
        return (f"green daily candle on the rising {cfg['name']} ({r['sma']:,.1f}, up {r['slope']:.1f}% over {cfg['slope_bars']} sessions, stock in an up-trend); buy above its high {r['entry']:,.1f}, "
                f"stop {r['stop']:,.1f} under its low, target {r['target']:,.1f} ({'the next weekly resistance' if r['target_kind'] == 'resistance' else '3 times the risk'}); out after {cfg['max_hold']} sessions at the latest{vol_}")
    if r["tf"] == "WS":
        under = f", closed {abs(r['close_pct']):.1f}% under it" if r.get("close_pct", 0) < 0 else ""
        return (f"green weekly candle on the rising {cfg['name']} ({r['sma']:,.1f}, up {r['slope']:.1f}% over {cfg['slope_bars']} weeks{under}); buy above its high {r['entry']:,.1f}, stop {r['stop']:,.1f} under "
                f"its low; no target - once the trade has reached 1:1 it is sold at the next Monday's open after the first weekly close under the average{vol_}")
    long = r["side"] == "long"
    weekly = r["tf"] == "W"
    tf, unit, cand = ("weekly", "week", "weekly candle") if weekly else ("daily", "session", "candle")
    vol = "" if r["vr"] is None else f"; volume {r['vr']:.1f}x its {'20-week' if weekly else '20-day'} average"
    if long:
        if weekly:
            return (f"green weekly candle closed above the rising {cfg['name']} ({r['sma']:,.1f}) after a close under it; buy above its high {r['entry']:,.1f}, stop {r['stop']:,.1f} under its low; "
                    f"no target - once the trade has reached 1:1 it is sold at the next Monday's open after the first weekly close under the average{vol}")
        stop = f"stop {r['stop']:,.1f} at its low"
        return (f"green {tf} candle closed above the {cfg['name']} ({r['sma']:,.1f}) after a close under it; buy above its high {r['entry']:,.1f}, {stop}; no target - hold until a red {cand} "
                f"closes under the average and the next {unit} trades under that candle's low{vol}")
    stop = f"stop {r['stop']:,.1f} over the higher of its high and the average" if weekly else f"stop {r['stop']:,.1f} at its high"
    if not weekly:
        return (f"red daily candle with an upper wick closed under the {cfg['name']} ({r['sma']:,.1f}) after a close over it, in a down-trend (the average under its 50-day average, the close under the 50-day and the 200-day, "
                f"the 50-day falling); sell below its low {r['entry']:,.1f}, {stop}; no target - cover at the close of the {cfg['short_hold']}th session (or at the stop){vol}")
    return (f"red {tf} candle closed under the {'falling ' if weekly else ''}{cfg['name']} ({r['sma']:,.1f}) after a close over it; sell below its low {r['entry']:,.1f}, {stop}; no target - hold until a green {cand} "
            f"closes over the average and the next {unit} trades over that candle's high{vol}")

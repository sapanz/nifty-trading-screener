"""Moving-average support and resistance (the Swing tab's "SMA support" section).

LONG - bullish support: a green candle sits on a clearly rising 21-day (daily) or 30-week (weekly) average, in a stock whose sector is also in an up-trend.
SHORT - the bear-market mirror (F&O stocks only: a cash short cannot be carried overnight): a red candle sits under a clearly falling average, in a weak sector.

Long rules (the numbers come from the backtest in scripts/backtest_sma_support.py, README "Bullish SMA support"):

  daily   the 21-session average is clearly rising (higher than 3 sessions ago and up 1% or more over 10 sessions) and the stock is in an up-trend
          (21-day average above the 50-day average and the close above the 50-day average); a GREEN candle closes at or above the 21-day average with its low
          within 1.5% above it (and no more than 3% below it).
  weekly  the same on weekly candles with the 30-week average: higher than 4 weeks ago and up 1% or more over 8 weeks, an up-trend (close above it and the
          average above where it was 20 weeks ago), a green weekly candle closing at or above it with its low within 3% above it (no more than 5% below).
  sector  the stock's sector (an equal-weight index of its stocks in the universe, three stocks at least) is above its own average of the same length
          (21 days / 30 weeks) and that average is rising (5 days / 4 weeks). It is recorded and the page can filter on it, but the WEEKLY LONG strategy does not need it.
  volume  the signal candle's volume against the average of the 20 sessions (20 weeks) before it - the page filters on it.

Short rules are everything flipped: the average clearly FALLING (lower than 3 sessions / 4 weeks ago and down 1% or more over 10 sessions / 8 weeks), a down-trend
(average below the 50-day average and the close below it / close below the average and the average below where it was 20 weeks ago), a RED candle closing at or
below the average with its HIGH within 1.5% (3%) below it (and no more than 3% (5%) above it), the sector below its own falling average.

WEEKLY LONG (the 30-week strategy, since Dec 2026): no sector test; a green weekly candle takes support on the rising 30-week average (rules above, volume ratio recorded; the
candle may close up to `close_under_pct` = 1% UNDER the average - a green candle that is very near it is still support: 2,922 instead of 2,680 trades in the backtest, the same
quality, and 2024-26 with breadth >= 70% and volume +1.6% instead of +1.3% a trade);
buy above its high the next week; the STOP is the lower of the signal candle's low and the previous week's low (0.1% under it); NO target - the trade is held while price
stays above the average and is sold at the next session's (Monday's) open after the first WEEKLY CLOSE below the 30-week average (or at the stop, a gap through it fills at
the open). Each setup carries the market breadth of its week - the share of the stocks in the list's universe whose weekly close is above their own 30-week average - and the
page can filter on it (the backtest: at 70% or more, 2024-26 went from -0.4% to +1.0% a trade); nothing is gated on it here.

Trade (daily, and the weekly short): LONG - buy ABOVE the green candle's high on the next session (next week for the weekly one), a buy-stop order filled at the high or at the open when the
price gaps over it; stop just below the candle's low (0.1%). SHORT - sell BELOW the red candle's low, stop just above its high. Target = the next weekly
resistance (support for a short) capped at 4 R when it pays at least 1.5 R, otherwise 3 R, so the reward:risk is never under 1.5. The risk (entry to stop) must
be 0.5%-8% (daily) / 1%-8% (weekly).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from signals import price_action as pa
from signals.weekly_zone_backtest import weekly_bars

COST_PCT = 0.10
STOP_BUFFER = 0.001
GATE_BREADTH = 70.0                 # the market gate of the weekly list (and of CIP / the trendline setup): they earn their edge when at least this % of stocks are above their own average
CROSS_GATE_BREADTH = 80.0           # the daily crossover's gate: breadth at least this % ...
CROSS_GATE_VOL = 19.4               # ... OR the equal-weight market's 20-day realised volatility above this % a year (its 2021-23 top quartile) ...
CROSS_LIQ = 0.40                    # ... AND the stock is in the LESS traded 40% of the universe (its mid- and small-cap side: 60-session median turnover rank 0.4 or lower, 1 = the most traded)
MIN_RR, DEFAULT_RR, MAX_RR = 1.5, 3.0, 4.0
SECTOR_MIN_STOCKS = 3
TF = {
    "D": dict(n=21, slope_bars=10, slope_pct=1.0, short_up=3, near_pct=1.5, below_pct=3.0, min_risk=0.5, max_risk=8.0, max_hold=20, vol_default=0.0, name="moving average",
              stop_atr=0.0, max_risk_long=15.0, cross_hold=250),    # the daily LONG is the CROSSOVER strategy (see `signals`): stop = the green candle's low (`stop_atr` ATRs lower when set), held up to `cross_hold` sessions
    "W": dict(n=30, slope_bars=8, slope_pct=1.0, short_up=4, near_pct=3.0, below_pct=5.0, min_risk=1.0, max_risk=8.0, max_hold=130, vol_default=1.2, name="moving average",
              close_under_pct=1.0),            # the weekly LONG also takes a green candle that closes up to this % UNDER the average (it is still support); 0 = at or above only
}
SIDES = ("long", "short")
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
    return flags.get(("d" if tf == "D" else "w") + ("w" if side == "short" else ""))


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
def _plan(entry: float, stop: float, wH: np.ndarray, wL: np.ndarray, w: int, side: str = "long") -> dict | None:
    """Target and reward:risk for an order at `entry` with the stop at `stop`: the next weekly resistance (support for a short) when it pays at least MIN_RR
    (capped at MAX_RR), else DEFAULT_RR."""
    if side == "long":
        risk = entry - stop
        if not risk > 0:
            return None
        res = pa.next_resistance(wH, w, entry + 0.5 * risk, P) if w >= 20 else None
        ok = res is not None and (res - entry) / risk >= MIN_RR
        target, kind = (min(res, entry + MAX_RR * risk), "resistance") if ok else (entry + DEFAULT_RR * risk, "3R")
        return {"target": float(target), "target_kind": kind, "risk_pct": risk / entry * 100, "reward_pct": (target / entry - 1) * 100, "rr": (target - entry) / risk}
    risk = stop - entry
    if not risk > 0:
        return None
    sup = pa.next_support(wL, w, entry - 0.5 * risk, P) if w >= 20 else None
    ok = sup is not None and (entry - sup) / risk >= MIN_RR
    target, kind = (max(sup, entry - MAX_RR * risk), "support") if ok else (entry - DEFAULT_RR * risk, "3R")
    if not target > 0:
        return None
    return {"target": float(target), "target_kind": kind, "risk_pct": risk / entry * 100, "reward_pct": (1 - target / entry) * 100, "rr": (entry - target) / risk}


W_SMA_UP_WEEKS = 4                  # "the weekly average is rising": higher than this many weeks earlier, as of the last completed week


def signals(df: pd.DataFrame, tf: str, sector_flag: pd.Series | None, side: str = "long", weekly_up: int = 0) -> list[dict]:
    """Every candle on the rising (falling) average in the stock's history: the signal candle's index `i` in daily bars (`w` the weekly bar before it, for the
    resistance / support lookup), its `date`, the planned trigger price `entry` (above its high / below its low), `stop`, target, the volume ratio `vr`, and whether the sector supported it. Nothing looks ahead.
    A daily signal carries `w30up` (the weekly 30 SMA is rising, 1 / 0, None when it cannot be told); `weekly_up` > 0 drops the daily bullish signals where it is not (the page filters on the flag instead)."""
    cfg = TF[tf]
    long = side == "long"
    if df is None or len(df) < 260:
        return []
    dates = pd.DatetimeIndex(df.index).normalize()
    O, H, L, C = (df[c].to_numpy(float) for c in ("open", "high", "low", "close"))
    V = df["volume"].to_numpy(float) if "volume" in df else np.full(len(df), np.nan)
    wk = weekly_bars(df.set_axis(dates))
    wO, wH, wL, wC = (wk[c].to_numpy(float) for c in ("open", "high", "low", "close"))
    wV = wk["volume"].to_numpy(float) if "volume" in wk else np.full(len(wk), np.nan)
    wdates = wk.index
    out = []
    n, sb, up_n = cfg["n"], cfg["slope_bars"], cfg["short_up"]
    if long:
        rising = lambda a, b, c: a > b and a / c - 1 >= cfg["slope_pct"] / 100            # noqa: E731
    else:
        rising = lambda a, b, c: a < b and a / c - 1 <= -cfg["slope_pct"] / 100           # noqa: E731

    under = cfg.get("close_under_pct", 0.0) / 100 if (long and tf == "W") else 0.0       # the weekly long: a close slightly under the average still counts

    def candle_ok(o, h, l, c, s):
        if long:
            return c > o and c >= s * (1 - under) and l <= s * (1 + cfg["near_pct"] / 100) and l >= s * (1 - cfg["below_pct"] / 100)
        return c < o and c <= s and h >= s * (1 - cfg["near_pct"] / 100) and h <= s * (1 + cfg["below_pct"] / 100)

    def trigger(h, l):
        return (float(h), float(l * (1 - STOP_BUFFER))) if long else (float(l), float(h * (1 + STOP_BUFFER)))


    if tf == "D" and long:                                                                 # the crossover: a green candle that closes above the 21-day average after a close at or under it
        sma, sma50 = pd.Series(C).rolling(n).mean().to_numpy(), pd.Series(C).rolling(50).mean().to_numpy()
        wk_of = np.searchsorted(wdates.values, dates.values, side="left") - 1
        w30 = pd.Series(wC).rolling(30).mean().to_numpy()
        tr_ = np.r_[np.nan, np.maximum.reduce([H[1:] - L[1:], np.abs(H[1:] - C[:-1]), np.abs(L[1:] - C[:-1])])]
        atr14 = pd.Series(tr_).rolling(14).mean().to_numpy()
        for t in range(60, len(C)):
            s = sma[t]
            if np.isnan(sma[t - 1]) or np.isnan(sma50[t]) or np.isnan(sma[t - 10]) or np.isnan(atr14[t]):
                continue
            if not (C[t] > O[t] and C[t] > s and C[t - 1] <= sma[t - 1]):
                continue
            entry = float(H[t])
            stop = float(L[t] * (1 - STOP_BUFFER) - cfg["stop_atr"] * atr14[t])
            if not 0.3 <= (entry - stop) / entry * 100 <= cfg["max_risk_long"]:
                continue
            w = int(wk_of[t])
            up = None if w - W_SMA_UP_WEEKS < 0 or np.isnan(w30[w - W_SMA_UP_WEEKS]) or np.isnan(w30[w]) else int(w30[w] > w30[w - W_SMA_UP_WEEKS])
            base = V[t - 20:t].mean() if t >= 20 else np.nan
            out.append({"tf": "D", "side": side, "i": t, "w": w, "date": dates[t], "sma": float(s), "slope": float((s / sma[t - 10] - 1) * 100), "gap50": float((s / sma50[t] - 1) * 100),
                        "ret60": float((C[t] / C[t - 60] - 1) * 100), "w30up": up, "entry": entry, "stop": stop, "target": None, "target_kind": "trail", "risk_pct": (entry - stop) / entry * 100,
                        "reward_pct": None, "rr": None, "vr": float(V[t] / base) if base and base > 0 else None, "sector_ok": _asof(sector_flag, dates[t])})
    elif tf == "D":
        sma, sma50 = pd.Series(C).rolling(n).mean().to_numpy(), pd.Series(C).rolling(50).mean().to_numpy()
        wk_of = np.searchsorted(wdates.values, dates.values, side="left") - 1             # the last week that closed before each session's own week
        w30 = pd.Series(wC).rolling(30).mean().to_numpy()
        for t in range(60, len(C)):
            s = sma[t]
            if np.isnan(sma[t - sb]) or np.isnan(sma50[t]):
                continue
            trend = (s > sma50[t] and C[t] > sma50[t]) if long else (s < sma50[t] and C[t] < sma50[t])
            if not (rising(s, sma[t - up_n], sma[t - sb]) and trend and candle_ok(O[t], H[t], L[t], C[t], s)):
                continue
            w = int(wk_of[t])
            up = None if w - W_SMA_UP_WEEKS < 0 or np.isnan(w30[w - W_SMA_UP_WEEKS]) or np.isnan(w30[w]) else int(w30[w] > w30[w - W_SMA_UP_WEEKS])
            if long and weekly_up and not (w - weekly_up >= 0 and not np.isnan(w30[w - weekly_up]) and w30[w] > w30[w - weekly_up]):
                continue                                                                      # (optional hard filter)
            entry, stop = trigger(H[t], L[t])
            if not cfg["min_risk"] <= abs(entry - stop) / entry * 100 <= cfg["max_risk"]:
                continue
            pl = _plan(entry, stop, wH, wL, int(wk_of[t]), side)
            if pl is None:
                continue
            base = V[t - 20:t].mean() if t >= 20 else np.nan
            out.append({"tf": "D", "side": side, "i": t, "w": int(wk_of[t]), "date": dates[t], "sma": float(s), "slope": float((s / sma[t - sb] - 1) * 100), "gap50": float((s / sma50[t] - 1) * 100),
                        "ret60": float((C[t] / C[t - 60] - 1) * 100), "w30up": up, "entry": entry,
                        "stop": stop, **pl, "vr": float(V[t] / base) if base and base > 0 else None,
                        "sector_ok": _asof(sector_flag, dates[t])})
    else:
        wsma = pd.Series(wC).rolling(n).mean().to_numpy()
        for w in range(40, len(wC)):
            s = wsma[w]
            if np.isnan(wsma[w - sb]):
                continue
            trend = (wC[w] > s * (1 - under) and (w < 50 or s > wsma[w - 20])) if long else (wC[w] < s and (w < 50 or s < wsma[w - 20]))
            if not (rising(s, wsma[w - up_n], wsma[w - sb]) and trend and candle_ok(wO[w], wH[w], wL[w], wC[w], s)):
                continue
            entry, stop = trigger(wH[w], wL[w])
            if long:
                stop = float(min(wL[w], wL[w - 1]) * (1 - STOP_BUFFER))                    # the lower of this candle's low and the previous week's low
            if not cfg["min_risk"] <= abs(entry - stop) / entry * 100 <= cfg["max_risk"]:
                continue
            if long:                                                                        # no target: the trade trails the average (see `outcome`)
                pl = {"target": None, "target_kind": "trail", "risk_pct": (entry - stop) / entry * 100, "reward_pct": None, "rr": None}
            else:
                pl = _plan(entry, stop, wH, wL, w, side)
                if pl is None:
                    continue
            base = np.nanmean(wV[w - 20:w]) if w >= 20 else np.nan
            out.append({"tf": "W", "side": side, "i": int(np.searchsorted(dates.values, wdates.values[w], side="right")) - 1, "w": w, "date": wdates[w], "sma": float(s),
                        "slope": float((s / wsma[w - sb] - 1) * 100), "entry": entry, "stop": stop, **pl, "vr": float(wV[w] / base) if base and base > 0 else None,
                        "close_pct": float((wC[w] / s - 1) * 100), "sector_ok": _asof(sector_flag, wdates[w])})
    return out


def _outcome_trail(df: pd.DataFrame, sig: dict) -> dict | None:
    """The weekly long as taken: the buy-stop fills in the week after the signal; stop first (a gap through it fills at the open); otherwise held until a WEEKLY CLOSE below
    the 30-week average (read at the week's last session) and sold at the next session's open - the Monday. `exit_due` marks a trade whose latest completed week closed under
    the average: it is sold at the next open. Still held at the end of the data = reason "open"."""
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
    wk_of = np.searchsorted(wd.values, dates.values, side="left")
    for k in range(e, n):
        if k > e and O[k] <= stop:
            return {"entry_i": e, "entry": float(entry), "exit_i": k, "exit": float(O[k]), "reason": "stop"}
        if L[k] <= stop:
            return {"entry_i": e, "entry": float(entry), "exit_i": k, "exit": float(stop), "reason": "stop"}
        w = int(wk_of[k])
        if w >= len(wC) or np.isnan(wsma[w]):
            continue
        week_over = (k + 1 < n and wk_of[k + 1] != w) or (k + 1 >= n and dates[k] >= wd[w].normalize())
        if week_over and wC[w] < wsma[w]:
            if k + 1 < n:
                return {"entry_i": e, "entry": float(entry), "exit_i": k + 1, "exit": float(O[k + 1]), "reason": "trail"}
            return {"entry_i": e, "entry": float(entry), "exit_i": k, "exit": float(C[k]), "reason": "open", "exit_due": True}
    return {"entry_i": e, "entry": float(entry), "exit_i": n - 1, "exit": float(C[-1]), "reason": "open"}


def _outcome_cross(df: pd.DataFrame, sig: dict) -> dict | None:
    """The daily crossover as taken: a buy-stop above the green candle's high on the NEXT session (filled at the trigger, or at the open when it gaps over); the stop is the candle's low
    (a gap under it fills at the open). Held until a RED candle closes under the 21-day average and the NEXT session trades under that red candle's low - sold at that low (at the open
    when it gaps under it). A red close that the next session does not break is forgotten. Still held after `cross_hold` sessions or at the end of the data: reason "open"/"time"."""
    O, H, L, C = (df[c].to_numpy(float) for c in ("open", "high", "low", "close"))
    n, cfg = len(C), TF["D"]
    sma = pd.Series(C).rolling(cfg["n"]).mean().to_numpy()
    e = sig["i"] + 1
    if e >= n or not H[e] > sig["entry"]:
        return None
    entry, stop = max(O[e], sig["entry"]), sig["stop"]
    level, armed_k = None, -1
    for k in range(e, min(n, e + cfg["cross_hold"])):
        if level is not None and k > armed_k:                                              # the session after a red close under the average
            if L[k] <= level:
                return {"entry_i": e, "entry": float(entry), "exit_i": k, "exit": float(min(O[k], level)), "reason": "trail"}
            level = None
        if k > e and O[k] <= stop:
            return {"entry_i": e, "entry": float(entry), "exit_i": k, "exit": float(O[k]), "reason": "stop"}
        if L[k] <= stop:
            return {"entry_i": e, "entry": float(entry), "exit_i": k, "exit": float(stop), "reason": "stop"}
        if C[k] < O[k] and not np.isnan(sma[k]) and C[k] < sma[k]:
            level, armed_k = float(L[k]), k
    k = min(n, e + cfg["cross_hold"]) - 1
    return {"entry_i": e, "entry": float(entry), "exit_i": k, "exit": float(C[k]), "reason": "time" if e + cfg["cross_hold"] <= n else "open",
            "watch": level if level is not None and armed_k == n - 1 else None}


def outcome(df: pd.DataFrame, sig: dict) -> dict | None:
    """The trade as taken: daily - a stop order beyond the signal candle's extreme (above the high for a long, below the low for a short) on the NEXT session only;
    weekly - the first session of the next week that trades through it. Fill at the trigger (or the open when it gaps through). Stop first (a gap through the stop
    fills at the open), target as a limit, a time exit at the close after `max_hold` sessions. None when the order never fills."""
    if sig.get("target_kind") == "trail":
        return _outcome_trail(df, sig) if sig["tf"] == "W" else _outcome_cross(df, sig)
    dates = pd.DatetimeIndex(df.index).normalize()
    O, H, L, C = (df[c].to_numpy(float) for c in ("open", "high", "low", "close"))
    n, cfg, long = len(C), TF[sig["tf"]], sig.get("side", "long") == "long"
    if sig["tf"] == "D":
        window = range(sig["i"] + 1, min(n, sig["i"] + 2))
    else:
        a = sig["i"] + 1
        b = int(np.searchsorted(dates.values, np.datetime64(sig["date"] + pd.Timedelta(days=7)), side="right"))
        window = range(a, min(n, b))
    e = next((k for k in window if (H[k] > sig["entry"] if long else L[k] < sig["entry"])), None)
    if e is None:
        return None
    entry = max(O[e], sig["entry"]) if long else min(O[e], sig["entry"])
    stop, target = sig["stop"], sig["target"]
    for k in range(e, min(n, e + cfg["max_hold"])):
        if k > e and (O[k] <= stop if long else O[k] >= stop):                       # gapped through the stop: filled at the open
            return {"entry_i": e, "entry": float(entry), "exit_i": k, "exit": float(O[k]), "reason": "stop"}
        if (L[k] <= stop) if long else (H[k] >= stop):
            return {"entry_i": e, "entry": float(entry), "exit_i": k, "exit": float(stop), "reason": "stop"}
        if (H[k] >= target) if long else (L[k] <= target):
            gapped = k > e and (O[k] > target if long else O[k] < target)
            return {"entry_i": e, "entry": float(entry), "exit_i": k, "exit": float((max if long else min)(target, O[k]) if gapped else target), "reason": "target"}
    k = min(n, e + cfg["max_hold"]) - 1
    return {"entry_i": e, "entry": float(entry), "exit_i": k, "exit": float(C[k]), "reason": "time" if e + cfg["max_hold"] <= n else "open"}


def pct_and_r(trade: dict, sig: dict) -> tuple[float, float]:
    sg = 1 if sig.get("side", "long") == "long" else -1
    pct = sg * (trade["exit"] / trade["entry"] - 1) * 100 - COST_PCT
    risk_pct = sg * (trade["entry"] - sig["stop"]) / trade["entry"] * 100
    return pct, pct / risk_pct if risk_pct > 0 else float("nan")


# ---------------------------------------------------------------- clear uptrend (daily, long)
CLEAR_PERCENTILE = 80                  # "clear uptrend" = the top fifth of the trend score
TREND_MEASURES = ("slope", "gap50", "ret60")


def trend_tables(daily_long: list[dict]) -> dict:
    """The distributions the trend score is ranked against: for each of the three measures (how fast the 21-day average rose over 10 sessions, how far it sits above the
    50-day average, the stock's 60-session return) the sorted values over every daily long signal, and the sorted trend scores themselves (the average percentile of the
    three). Built from the whole history of signals, so a stock today is ranked against every signal the rules ever gave."""
    cols = {m: np.sort(np.array([x[m] for x in daily_long], float)) for m in TREND_MEASURES}
    raw = np.mean([np.searchsorted(cols[m], np.array([x[m] for x in daily_long], float), side="right") / len(daily_long) for m in TREND_MEASURES], axis=0)
    return {**cols, "scores": np.sort(raw)}


def trend_rank(sig: dict, tables: dict) -> int:
    """0-100: where this signal's trend score sits among every daily long signal (100 = the clearest uptrend). A rank of CLEAR_PERCENTILE or more is a clear uptrend."""
    pcts = [np.searchsorted(tables[m], sig[m], side="right") / len(tables[m]) for m in TREND_MEASURES]
    return int(round(float(np.searchsorted(tables["scores"], float(np.mean(pcts)), side="right") / len(tables["scores"])) * 100))


def collect_trend_tables(frames: dict[str, pd.DataFrame], sectors: dict[str, str]) -> dict:
    """The trend tables from the daily long signals of every stock in `frames` (the sector flag does not matter for the distribution)."""
    sigs = []
    for df in frames.values():
        sigs += signals(df, "D", None, "long")
    return trend_tables(sigs) if sigs else {}


# ---------------------------------------------------------------- the live list
CANDLES = {"D": 90, "W": 80}


def live(df: pd.DataFrame, tf: str, sector_flag: pd.Series | None, asof: pd.Timestamp, side: str = "long") -> list[dict]:
    """The setups that can still be traded as of the last close. Daily: the signal candle is one of the last 3 sessions - 'waiting' while it is the last candle
    (the stop order is for the next session), 'triggered' when the next session went through it and neither the stop nor the target has been reached since.
    Weekly: the last completed weeks (waiting while the next week has not gone through the extreme; triggered afterwards, until the stop or the target)."""
    n = len(df)
    sg = 1 if side == "long" else -1
    out = []
    for sig in signals(df, tf, sector_flag, side):
        if sig["tf"] == "W" and sig["date"] > asof:
            continue                                                                # a weekly candle stamped with its Friday counts once that day has closed
        age = (n - 1 - sig["i"]) if sig["tf"] == "D" else None
        if sig["tf"] == "D" and age > (CROSS_LIVE_DAYS if sig.get("target_kind") == "trail" else 3):
            continue
        if sig["tf"] == "W" and (asof - sig["date"]).days > 35:
            continue
        tr = outcome(df, sig)
        if tr is None:
            fresh = (sig["tf"] == "D" and age == 0) or (sig["tf"] == "W" and (asof - sig["date"]).days < 7)
            if not fresh:
                continue
            status, entry = "waiting", sig["entry"]
        else:
            if tr["reason"] in ("stop", "target", "trail") or tr["exit_i"] < n - 1 or tr.get("exit_due"):
                continue                                                           # already stopped, at the target, or the weekly close under the average has called the exit
            status, entry = "triggered", tr["entry"]
            risk = sg * (entry - sig["stop"]) / entry * 100
            if sig.get("target_kind") != "trail" and (not 0 < risk <= TF[tf]["max_risk"] * 1.5 or (sig["target"] is not None and sg * (sig["target"] / entry - 1) <= 0)):
                continue
        trail = sig.get("target_kind") == "trail"
        watch = tr.get("watch") if tr else None                                          # a red close under the average on the last session: out if the next one trades under this level
        out.append({**sig, "status": status, "exit_watch": watch, "entry": float(entry), "price": float(df["close"].iloc[-1]), "risk_pct": sg * (entry - sig["stop"]) / entry * 100,
                    "reward_pct": None if trail else sg * (sig["target"] / entry - 1) * 100, "rr": None if trail else abs(sig["target"] - entry) / abs(entry - sig["stop"]), "age": age})
    return out


def build(frames: dict[str, pd.DataFrame], sectors: dict[str, str], fo: set[str], now, tables: dict | None = None) -> dict:
    """The sma_support.json payload: every tradable setup of both timeframes and both sides (shorts for F&O stocks only), with the sector flag and the volume ratio
    (the page filters on them), the reason in words and a small candle series per setup for the chart."""
    flags = sector_flags(frames, sectors)
    tables = tables if tables is not None else collect_trend_tables(frames, sectors)
    asof = max(pd.DatetimeIndex(df.index).normalize()[-1] for df in frames.values())
    breadth, breadth_d = breadth_weekly(frames), breadth_daily(frames)
    mvol, liq = market_vol(frames), turnover_rank(frames)
    rows = []
    for symbol, df in frames.items():
        sec = sectors.get(symbol)
        wk = weekly_bars(df.set_axis(pd.DatetimeIndex(df.index).normalize()))
        for tf in ("D", "W"):
            cfg = TF[tf]
            bars, closes = (df, df["close"].to_numpy(float)) if tf == "D" else (wk, wk["close"].to_numpy(float))
            bars = bars.tail(CANDLES[tf])
            avg = pd.Series(closes).rolling(cfg["n"]).mean().to_numpy()[-len(bars):]
            for side in SIDES:
                if side == "short" and symbol not in fo:
                    continue
                found = live(df, tf, flag_for(flags.get(sec), tf, side), asof, side)
                for r in sorted(found, key=lambda x: x["date"])[-1:]:                      # the latest signal per stock, timeframe and side
                    rows.append({
                        "symbol": symbol, "fo": symbol in fo, "sector": sec, "tf": tf, "side": side, "status": r["status"], "age": r["age"], "signal_date": r["date"].strftime("%Y-%m-%d"),
                        "price": round(r["price"], 2), "sma": round(r["sma"], 2), "slope": round(r["slope"], 1), "entry": round(r["entry"], 2), "stop": round(r["stop"], 2),
                        "target": None if r["target"] is None else round(r["target"], 2), "target_kind": r["target_kind"], "trail": r["target_kind"] == "trail", "risk_pct": round(r["risk_pct"], 2),
                        "reward_pct": None if r["reward_pct"] is None else round(r["reward_pct"], 2), "rr": None if r["rr"] is None else round(r["rr"], 2),
                        "breadth": breadth_at(breadth if tf == "W" else breadth_d, r["date"]), "exit_watch": None if r.get("exit_watch") is None else round(r["exit_watch"], 2),
                        "quality": bool(side == "long" and (crossover_quality(breadth_at(breadth_d, r["date"]), _val(mvol, r["date"]), _val(liq[symbol] if symbol in liq else None, r["date"])) if tf == "D"
                                                            else weekly_quality(breadth_at(breadth, r["date"]), _val(liq[symbol] if symbol in liq else None, r["date"])))),
                        "vr": None if r["vr"] is None else round(r["vr"], 2), "sector_ok": bool(r["sector_ok"]), "sector_known": sec in flags, "trend": trend_rank(r, tables) if tf == "D" and side == "long" and tables else None, "w30up": r.get("w30up") if tf == "D" else None,
                        "reason": reason(r, cfg),
                        "candles": {"d": [d.strftime("%Y-%m-%d") for d in pd.DatetimeIndex(bars.index).normalize()], "c": [[round(float(x), 2) for x in row] for row in bars[["open", "high", "low", "close"]].to_numpy()],
                                    "sma": [None if np.isnan(v) else round(float(v), 2) for v in avg]}})
    rows.sort(key=lambda r: (r["tf"], r["side"], -(r["vr"] or 0)))
    return {"asof": asof.strftime("%Y-%m-%d"), "updated_at": now.isoformat(), "rows": rows, "universe": len(frames), "sectors": len(flags), "clear_percentile": CLEAR_PERCENTILE,
            "breadth_now": breadth_at(breadth, breadth.index[-1]) if len(breadth) else None, "breadth_now_d": breadth_at(breadth_d, breadth_d.index[-1]) if len(breadth_d) else None, "gate_breadth": GATE_BREADTH,
            "market_vol_now": None if not len(mvol) or np.isnan(mvol.iloc[-1]) else round(float(mvol.iloc[-1]), 1),
            "cross_gate": {"breadth": CROSS_GATE_BREADTH, "vol": CROSS_GATE_VOL, "liq": CROSS_LIQ},
            "defaults": {"D": TF["D"]["vol_default"], "W": TF["W"]["vol_default"]}}


CROSS_LIVE_DAYS = 60                # a daily crossover stays on the live list while it is still held, up to this many sessions after the signal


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
HIST_COLS = ["s", "tf", "side", "sig", "ent", "entry", "stop", "target", "ext", "exit", "out", "pct", "r", "vr", "sec", "tr", "sl", "wu", "br", "q"]
HIST_OUT = ["stop", "target", "time", "trail"]


def history(frames: dict[str, pd.DataFrame], sectors: dict[str, str], fo: set[str], tables: dict | None = None) -> dict:
    """The backtest list for the page: every closed trade of the rules (both sides and timeframes, shorts for F&O stocks only) whose volume was at least
    HIST_MIN_VOLUME x its average, as compact rows - the symbol's index in `symbols`, tf (0 daily / 1 weekly), side (0 long / 1 short), the signal / entry /
    exit dates as days since 2000-01-01, the entry, stop, target and exit prices, the exit reason (0 stop / 1 target / 2 time), the net % (costs in), the R, the volume
    ratio, the sector flag, `tr` (the trend rank 0-100 of a daily long trade, -1 for the others) `sl` (how far the average moved over its slope window, in %, negative for a bearish signal) and `wu` (1 when the weekly 30 SMA was rising at a daily signal, 0 when not, -1 for the weekly timeframe / unknown) and `br` (the market breadth of the signal's week, in %, -1 for a daily trade). The weekly long has no target (target 0, exit code 3 = sold after a weekly close under the average). The sector, volume, trend and breadth filters of the page then work on it."""
    flags = sector_flags(frames, sectors)
    tables = tables if tables is not None else collect_trend_tables(frames, sectors)
    breadth, breadth_d = breadth_weekly(frames), breadth_daily(frames)
    mvol, liq = market_vol(frames), turnover_rank(frames)
    symbols, rows = [], []
    day = lambda d: int((pd.Timestamp(d).normalize() - EPOCH).days)             # noqa: E731
    for symbol, df in frames.items():
        sec = sectors.get(symbol)
        dates = pd.DatetimeIndex(df.index).normalize()
        mine = []
        for tf in ("D", "W"):
            for side in SIDES:
                if side == "short" and symbol not in fo:
                    continue
                for sig in signals(df, tf, flag_for(flags.get(sec), tf, side), side):
                    if sig["vr"] is None or sig["vr"] < HIST_MIN_VOLUME:
                        continue
                    tr = outcome(df, sig)
                    if tr is None or tr["reason"] == "open":
                        continue
                    pct, r = pct_and_r(tr, sig)
                    mine.append([0, 0 if tf == "D" else 1, 0 if side == "long" else 1, day(sig["date"]), day(dates[tr["entry_i"]]), round(tr["entry"], 2), round(sig["stop"], 2),
                                 0 if sig["target"] is None else round(sig["target"], 2), day(dates[tr["exit_i"]]), round(tr["exit"], 2), HIST_OUT.index(tr["reason"]), round(pct, 2), round(r, 2),
                                 round(sig["vr"], 2), int(bool(sig["sector_ok"])), trend_rank(sig, tables) if tf == "D" and side == "long" and tables else -1, round(sig["slope"], 2),
                                 -1 if sig.get("w30up") is None else sig["w30up"], -1 if breadth_at(breadth if tf == "W" else breadth_d, sig["date"]) is None else int(round(breadth_at(breadth if tf == "W" else breadth_d, sig["date"]))),
                                 int(side == "long" and (crossover_quality(breadth_at(breadth_d, sig["date"]), _val(mvol, sig["date"]), _val(liq[symbol] if symbol in liq else None, sig["date"])) if tf == "D"
                                                         else weekly_quality(breadth_at(breadth, sig["date"]), _val(liq[symbol] if symbol in liq else None, sig["date"]))))])
        if mine:
            symbols.append(symbol)
            rows += [[len(symbols) - 1] + m[1:] for m in mine]
    rows.sort(key=lambda x: (x[4], x[0]))
    return {"cols": HIST_COLS, "symbols": symbols, "sectors": {s: sectors.get(s) for s in symbols}, "fo": [s for s in symbols if s in fo], "rows": rows, "min_volume": HIST_MIN_VOLUME}


def reason(r: dict, cfg: dict) -> str:
    unit = "sessions" if r["tf"] == "D" else "weeks"
    long = r["side"] == "long"
    vol = "" if r["vr"] is None else f"; volume {r['vr']:.1f}x its {'20-day' if r['tf'] == 'D' else '20-week'} average"
    tf = "daily" if r["tf"] == "D" else "weekly"
    if long and r["tf"] == "W":
        under = f", closed {abs(r['close_pct']):.1f}% under it" if r.get("close_pct", 0) < 0 else ""
        return (f"green weekly candle on the {cfg['name']} ({r['sma']:,.1f}, up {r['slope']:.1f}% over {cfg['slope_bars']} {unit}{under}); buy above its high {r['entry']:,.1f}, "
                f"stop {r['stop']:,.1f} under the lower of its low and the previous week's low; no target - sell at the next Monday's open after the first weekly close under the average{vol}")
    if long:
        return (f"green daily candle closed above the {cfg['name']} ({r['sma']:,.1f}) after a close under it; buy above its high {r['entry']:,.1f}, stop {r['stop']:,.1f} at its low; no target - "
                f"hold until a red candle closes under the average and the next session trades under that candle's low{vol}")
    return (f"red {tf} candle under the {cfg['name']} ({r['sma']:,.1f}, down {abs(r['slope']):.1f}% over {cfg['slope_bars']} {unit}); "
            f"sell below its low {r['entry']:,.1f}, stop {r['stop']:,.1f} above its high{vol}")

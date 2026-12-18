"""Stocks at or near their ALL-TIME HIGH (the Swing tab's "All-time highs" section; published as ath.json by the Price action build).

"All-time" means the highest high in the history the dashboard holds (the build downloads 6 years of daily candles, so a stock whose real peak is older than that can show here although it is
still below it - the page says so). For every stock with at least a year of history:
  * `ath` / `ath_date`  the highest high in the history (today's candle included), `pct_below` how far the last close is under it (0 = a close at the high),
  * `new_high`          today's high is a new high (it is at or above every earlier high),
  * `days_since`        sessions since the high was made (0 = today),
  * `sector_ok`         the stock's sector supports it: the sector's equal-weight index (three stocks at least) is above its own 21-day average and that average is rising (`sector_known` False: too few stocks),
  * the volume against its 20-day average, the momentum rank (the dashboard's: the average percentile of the 20- and 60-session returns), the 3-month and 1-year returns and a small candle series
    for the chart.
Stocks within `NEAR_PCT` of the high are listed. `stats` is what the history says about buying such stocks: the next 20 sessions' return (close to close) by how far below the high the stock closed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from signals import sma_support

NEAR_PCT = 10.0                  # listed: a last close at most this % under the high
MIN_SESSIONS = 250               # a stock needs a year of history before its high means anything
CANDLES = 120                    # sessions in the chart
FWD = 20                         # the history's question: what did the stock do over the next 20 sessions
BUCKETS = (("Made a new high that day", None), ("Closed within 0.5% of the high", (-0.5, 0.0)), ("0.5-2% under the high", (-2.0, -0.5)), ("2-5% under", (-5.0, -2.0)), ("5-10% under", (-10.0, -5.0)), ("More than 10% under", (-1e9, -10.0)))


def _row(symbol: str, df: pd.DataFrame, mrank: pd.Series | None, sectors: dict, fo: set, flags: dict | None = None) -> dict | None:
    if df is None or len(df) < MIN_SESSIONS:
        return None
    dates = pd.DatetimeIndex(df.index).normalize()
    H, L, C = (df[c].to_numpy(float) for c in ("high", "low", "close"))
    V = df["volume"].to_numpy(float) if "volume" in df else np.full(len(df), np.nan)
    n = len(C)
    k = int(np.argmax(H))                                              # the first session with the highest high
    for j in range(n - 1, -1, -1):                                     # ... the LAST one when the high was matched later
        if H[j] >= H[k] * 0.99999:
            k = j
            break
    ath = float(H[k])
    pct_below = float((C[-1] / ath - 1) * 100)
    if pct_below < -NEAR_PCT:
        return None
    prior = H[:n - 1].max() if n > 1 else H[0]
    vol_base = np.nanmean(V[-21:-1]) if n > 21 else np.nan
    mom = None
    if mrank is not None and len(mrank):
        m = mrank.reindex(dates[-1:]).iloc[0] if dates[-1] in mrank.index else np.nan
        mom = None if m != m else int(round(float(m) * 100))
    tail = df.tail(CANDLES)
    ret = lambda s: None if n <= s else round(float((C[-1] / C[-1 - s] - 1) * 100), 1)           # noqa: E731
    return {"symbol": symbol, "fo": symbol in fo, "sector": sectors.get(symbol), "sector_known": sectors.get(symbol) in (flags or {}),
            "sector_ok": bool(flags and sectors.get(symbol) in flags and sma_support._asof(flags[sectors.get(symbol)]["d"], dates[-1])), "price": round(float(C[-1]), 2), "ath": round(ath, 2), "ath_date": dates[k].strftime("%Y-%m-%d"),
            "pct_below": round(pct_below, 2), "new_high": bool(H[-1] >= prior * 0.99999 and H[-1] >= ath * 0.99999), "days_since": int(n - 1 - k),
            "vr": None if not vol_base > 0 or V[-1] != V[-1] else round(float(V[-1] / vol_base), 2), "mom": mom, "r3m": ret(63), "r1y": ret(252),
            "candles": {"d": [d.strftime("%Y-%m-%d") for d in pd.DatetimeIndex(tail.index).normalize()], "c": [[round(float(x), 2) for x in r] for r in tail[["open", "high", "low", "close"]].to_numpy()]}}


def stats(frames: dict[str, pd.DataFrame]) -> list[dict]:
    """What buying near a high did in the past, over every stock and session since a stock had a year of history: for each distance-under-the-high bucket the number of observations, the average and
    median return of the next `FWD` sessions (close to close), the share that rose, and the average for 2021-23 and for 2024-26 (the history is one rising market with a few corrections: weigh it that way)."""
    parts = []
    for symbol, df in frames.items():
        if df is None or len(df) < MIN_SESSIONS + FWD + 1:
            continue
        H, C = df["high"].to_numpy(float), df["close"].to_numpy(float)
        run = np.maximum.accumulate(H)
        dist = (C / run - 1) * 100
        new = np.r_[False, H[1:] >= run[:-1] * 0.99999]                 # the day's high is at or over every earlier high
        fwd = np.r_[(C[FWD:] / C[:-FWD] - 1) * 100, np.full(FWD, np.nan)]
        year = pd.DatetimeIndex(df.index).year.to_numpy()
        ok = (np.arange(len(C)) >= MIN_SESSIONS) & ~np.isnan(fwd)
        parts.append(pd.DataFrame({"d": dist[ok], "f": fwd[ok], "y": year[ok], "new": new[ok]}))
    if not parts:
        return []
    a = pd.concat(parts, ignore_index=True)
    out = []
    for name, rng in BUCKETS:
        g = a[a["new"]] if rng is None else a[(a["d"] > rng[0]) & (a["d"] <= rng[1])] if rng[0] > -1e8 else a[a["d"] <= rng[1]]
        if not len(g):
            continue
        early, late = g[g["y"] <= 2023]["f"], g[g["y"] >= 2024]["f"]
        out.append({"bucket": name, "n": int(len(g)), "avg": round(float(g["f"].mean()), 2), "median": round(float(g["f"].median()), 2), "up_pct": round(float((g["f"] > 0).mean() * 100), 1),
                    "avg_2021_23": None if not len(early) else round(float(early.mean()), 2), "avg_2024_26": None if not len(late) else round(float(late.mean()), 2)})
    out.append({"bucket": "Every stock and session (the baseline)", "n": int(len(a)), "avg": round(float(a["f"].mean()), 2), "median": round(float(a["f"].median()), 2), "up_pct": round(float((a["f"] > 0).mean() * 100), 1),
                "avg_2021_23": round(float(a[a["y"] <= 2023]["f"].mean()), 2), "avg_2024_26": round(float(a[a["y"] >= 2024]["f"].mean()), 2)})
    return out


def build(frames: dict[str, pd.DataFrame], sectors: dict[str, str], fo: set[str], now) -> dict:
    """The ath.json payload: the stocks within NEAR_PCT of their high, with counts and the history's own answer (`stats`)."""
    mrank = sma_support.momentum_rank(frames)
    flags = sma_support.sector_flags(frames, sectors)
    rows = []
    for symbol, df in frames.items():
        r = _row(symbol, df, mrank[symbol] if symbol in mrank else None, sectors, fo, flags)
        if r:
            rows.append(r)
    asof = max(pd.DatetimeIndex(df.index).normalize()[-1] for df in frames.values()) if frames else None
    rows.sort(key=lambda r: (-r["pct_below"], r["symbol"]))
    return {"asof": None if asof is None else asof.strftime("%Y-%m-%d"), "updated_at": now.isoformat(), "universe": len(frames), "near_pct": NEAR_PCT, "history_years": 6, "rows": rows,
            "counts": {"new_high": sum(r["new_high"] for r in rows), "at_high": sum(r["pct_below"] >= -0.5 for r in rows), "within_2": sum(r["pct_below"] >= -2 for r in rows), "within_5": sum(r["pct_below"] >= -5 for r in rows),
                       "within_10": len(rows)}, "stats": stats(frames), "fwd_sessions": FWD}


EPOCH = pd.Timestamp("2000-01-01")
HIST_COLS = ["s", "pb", "ds", "nh", "vr", "mom", "so", "f5", "f20"]
HIST_FWD = (5, 20)
HIST_NEAR = 5.0                  # the history lists the stocks within this % of their high (the file stays at a few MB: 5% is about 90,000 rows over 1,200 sessions)


def history(frames: dict[str, pd.DataFrame], sectors: dict[str, str], fo: set[str]) -> dict:
    """The page's backtest view: for every session since a stock had a year of candles, the stocks within HIST_NEAR of their all-time high AS OF THAT SESSION (the highest high up to and including it - nothing
    looks ahead), with what they did next. `dates` are days since 2000-01-01, `rows[d]` the rows of that date as [symbol index, % under the high (1 decimal), sessions since the high, 1 if that session made a new
    high, volume ratio, momentum rank (-1 unknown), sector support (1 / 0, -1 too few stocks), return of the next 5 and the next 20 sessions' closes against that session's close (None while it is not yet known)];
    `base[d]` is the same two returns averaged over every stock that date - what a stock picked at random did."""
    mrank = sma_support.momentum_rank(frames)
    flags = sma_support.sector_flags(frames, sectors)
    by_date: dict[int, list] = {}
    bsum: dict[int, list] = {}
    symbols: list[str] = []
    for symbol, df in frames.items():
        if df is None or len(df) < MIN_SESSIONS + 2:
            continue
        dates = pd.DatetimeIndex(df.index).normalize()
        H, C = df["high"].to_numpy(float), df["close"].to_numpy(float)
        V = df["volume"].to_numpy(float) if "volume" in df else np.full(len(df), np.nan)
        n = len(C)
        run = np.maximum.accumulate(H)
        dist = (C / run - 1) * 100
        rec = np.r_[True, H[1:] >= run[:-1] * 0.99999]                       # a session that matched or beat every earlier high
        last_rec = np.maximum.accumulate(np.where(rec, np.arange(n), 0))
        since = np.arange(n) - last_rec
        fwd = {k: np.r_[(C[k:] / C[:-k] - 1) * 100, np.full(k, np.nan)] for k in HIST_FWD}
        vbase = pd.Series(V).shift(1).rolling(20).mean().to_numpy()
        vr = np.where(vbase > 0, V / vbase, np.nan)
        mr = mrank[symbol].reindex(dates).to_numpy(float) if symbol in mrank else np.full(n, np.nan)
        sec = sectors.get(symbol)
        so = flags[sec]["d"].reindex(dates).fillna(False).to_numpy(bool) if sec in flags else None
        idx = len(symbols)
        day = (dates - EPOCH).days.to_numpy()
        for j in range(MIN_SESSIONS, n):
            d = int(day[j])
            b = bsum.setdefault(d, [0.0, 0, 0.0, 0])
            if fwd[5][j] == fwd[5][j]:
                b[0] += fwd[5][j]; b[1] += 1
            if fwd[20][j] == fwd[20][j]:
                b[2] += fwd[20][j]; b[3] += 1
            if dist[j] < -HIST_NEAR:
                continue
            by_date.setdefault(d, []).append([idx, round(float(dist[j]), 1), int(since[j]), int(rec[j] and H[j] >= run[j] * 0.99999), None if vr[j] != vr[j] else round(float(vr[j]), 1),
                                              -1 if mr[j] != mr[j] else int(round(mr[j] * 100)), -1 if so is None else int(so[j]),
                                              None if fwd[5][j] != fwd[5][j] else round(float(fwd[5][j]), 1), None if fwd[20][j] != fwd[20][j] else round(float(fwd[20][j]), 1)])
        symbols.append(symbol)
    out_dates = sorted(bsum)
    return {"cols": HIST_COLS, "symbols": symbols, "fo": [s for s in symbols if s in fo], "sectors": {s: sectors.get(s) for s in symbols}, "near_pct": HIST_NEAR, "fwd": list(HIST_FWD),
            "dates": out_dates, "rows": [sorted(by_date.get(d, []), key=lambda r: (-r[1], r[0])) for d in out_dates],
            "base": [[None if not bsum[d][1] else round(float(bsum[d][0] / bsum[d][1]), 2), None if not bsum[d][3] else round(float(bsum[d][2] / bsum[d][3]), 2)] for d in out_dates]}

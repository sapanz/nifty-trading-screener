"""The "Stocks" tab: every stock in the build's universe (the market-cap screen, above config.MCAP_MIN_CR - 5,000 crore - when it worked) with the facts the page filters on.
Published as stocks.json by the Price action build. One row per stock, as of the last close:
  sector / sector_ok   the sector's equal-weight index above its own rising 21-day average (sma_support.sector_flags; sector_known False: fewer than three stocks in the sector)
  vr                   the last session's volume against the average of the 20 sessions before it
  ema21                the close against its 21-session exponential average (% above, negative = under)
  sma50 / sma200       the close against its 50- and 200-session simple averages (% above, negative = under)
  wsma30 / wsma30_up   the close against its 30-WEEK simple average (completed weekly candles, as the weekly strategies use) and whether that average is above where it was 4 weeks ago
  ath_pct              the close against the all-time high of the candles held (6 years; 0 = a close at the high)
plus the close, the day's change, the 1-month and 3-month returns and the momentum rank. Nothing here is a trade signal: it is the list to filter.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from signals import sma_support
from signals.weekly_zone_backtest import weekly_bars


def _pct(a: float, b: float) -> float | None:
    return None if not (b == b and b > 0 and a == a) else round(float((a / b - 1) * 100), 2)


def build(frames: dict[str, pd.DataFrame], sectors: dict[str, str], fo: set[str], now, mcap_min: int | None = None) -> dict:
    flags = sma_support.sector_flags(frames, sectors)
    mrank = sma_support.momentum_rank(frames)
    rows = []
    asof = None
    for symbol, df in frames.items():
        if df is None or len(df) < 2:
            continue
        dates = pd.DatetimeIndex(df.index).normalize()
        c, h = df["close"].to_numpy(float), df["high"].to_numpy(float)
        v = df["volume"].to_numpy(float) if "volume" in df else np.full(len(c), np.nan)
        n, last = len(c), float(c[-1])
        asof = dates[-1] if asof is None or dates[-1] > asof else asof
        sma = lambda k: float(np.mean(c[-k:])) if n >= k else np.nan                           # noqa: E731
        base = float(np.nanmean(v[-21:-1])) if n > 21 else np.nan
        ath_i = int(np.argmax(h))
        wc = weekly_bars(df.set_axis(dates))["close"].to_numpy(float)
        w30 = pd.Series(wc).rolling(30).mean().to_numpy() if len(wc) >= 30 else np.array([np.nan])
        sec = sectors.get(symbol)
        ok = bool(sec in flags and sma_support._asof(flags[sec]["d"], dates[-1]))
        mom = mrank[symbol].reindex(dates[-1:]).iloc[0] if symbol in mrank else np.nan
        rows.append({"symbol": symbol, "fo": symbol in fo, "sector": sec, "sector_known": sec in flags, "sector_ok": ok,
                     "close": round(last, 2), "chg_pct": _pct(last, c[-2]), "vr": None if not (base > 0 and v[-1] == v[-1]) else round(float(v[-1] / base), 2),
                     "ema21": _pct(last, float(df["close"].ewm(span=21, adjust=False).mean().iloc[-1])) if n >= 21 else None, "sma50": _pct(last, sma(50)), "sma200": _pct(last, sma(200)), "wsma30": _pct(last, float(w30[-1])), "wsma30_up": bool(len(w30) > 4 and w30[-1] > w30[-5]) if w30[-1] == w30[-1] else None, "ath": round(float(h[ath_i]), 2), "ath_date": dates[ath_i].strftime("%Y-%m-%d"), "ath_pct": _pct(last, float(h[ath_i])),
                     "r1m": _pct(last, c[-22]) if n > 21 else None, "r3m": _pct(last, c[-64]) if n > 63 else None, "mom": None if mom != mom else int(round(float(mom) * 100)),
                     "asof": dates[-1].strftime("%Y-%m-%d")})
    rows.sort(key=lambda r: r["symbol"])
    return {"asof": None if asof is None else asof.strftime("%Y-%m-%d"), "updated_at": now.isoformat(), "mcap_min_cr": mcap_min, "count": len(rows),
            "sectors_measured": len(flags), "history_years": 6, "rows": rows}

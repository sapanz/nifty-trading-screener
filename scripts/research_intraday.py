#!/usr/bin/env python3
"""Research only (nothing is published, no dashboard list changes): do intraday setups on 5-minute candles pay enough to buy a stock OPTION on them?

Downloads RI_MONTHS months of 5-minute candles of every F&O stock (28-day windows, Upstox allows about a month a request), one stock at a time, and trades four
setups on each session - the stock's move is simulated from the candles, then an at-the-money option's return is modelled from it (Black-Scholes with the stock's
recent realised volatility as the implied volatility, 20 days to expiry, time decay for the minutes held, a spread at each end):

  orb15 / orb30   opening-range breakout: the first 15 (30) minutes' high / low; the first 5-minute close beyond it (until 12:30) is the entry (next bar's open),
                  the stop is the other side of the range, the target 1.5 R, out at 15:15 otherwise
  pdhl            the first close beyond the previous day's high / low (from 09:45 to 12:30); stop at the breakout bar's far end
  vwap            a pullback to the session VWAP in a trend: the bar touches VWAP and closes back on the trend side after the price was on that side 6 bars earlier
  gap             a gap of 1% or more that holds through the first 15 minutes (close beyond the open and VWAP): entry at 09:30, stop the session extreme so far

Each setup both sides (call on a long, put on a short); one trade per setup, stock and session. Prints per setup the stock's result in R and %, the option's result with
a 1% and a 3% spread each way, the hold time and the result by year.

  RI_MONTHS (default 24)   RI_SYMBOL_LIMIT (0 = all)   needs UPSTOX_ACCESS_TOKEN (the workflow logs in first)
"""
from __future__ import annotations

import json
import math
import os
import sys
from datetime import timedelta

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

BARS = 75                       # 09:15 .. 15:25 start times
OPEN_MIN = 9 * 60 + 15
R_TARGET = 1.5
MIN_RISK, MAX_RISK = 0.25, 3.0  # the stop distance as % of the entry
DTE = 20                        # calendar days to the monthly expiry when the option is bought
RATE = 0.065
SPREADS = (0.01, 0.03)          # of the premium, each way
SETUPS = ("orb15", "orb30", "pdhl", "vwap", "gap")


def _ncdf(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1 + np.vectorize(math.erf)(x / math.sqrt(2)))


def bs_price(s: np.ndarray, k: np.ndarray, t: np.ndarray, vol: np.ndarray, call: np.ndarray) -> np.ndarray:
    t = np.maximum(t, 1e-5)
    d1 = (np.log(s / k) + (RATE + 0.5 * vol ** 2) * t) / (vol * np.sqrt(t))
    d2 = d1 - vol * np.sqrt(t)
    c = s * _ncdf(d1) - k * np.exp(-RATE * t) * _ncdf(d2)
    p = k * np.exp(-RATE * t) * _ncdf(-d2) - s * _ncdf(-d1)
    return np.where(call, c, p)


def sessions(df: pd.DataFrame) -> list[dict]:
    """One dict per full session: date and 75 x (o, h, l, c, v) arrays, rows missing a bar are dropped."""
    out = []
    idx = pd.DatetimeIndex(df.index)
    if idx.tz is not None:
        idx = idx.tz_convert("Asia/Kolkata").tz_localize(None)
    d = df.copy()
    d.index = idx
    slot = ((idx.hour * 60 + idx.minute) - OPEN_MIN) // 5
    d = d[(slot >= 0) & (slot < BARS)]
    slot = slot[(slot >= 0) & (slot < BARS)]
    d = d.assign(_slot=slot, _day=d.index.normalize())
    for day, g in d.groupby("_day"):
        g = g[~g.index.duplicated()]
        if len(g) < BARS - 3:
            continue
        a = np.full((5, BARS), np.nan)
        for j, col in enumerate(("open", "high", "low", "close", "volume")):
            a[j, g["_slot"].to_numpy()] = g[col].to_numpy(float)
        for row in range(4):                                         # a missing bar carries the last close (prices only)
            for k in range(BARS):
                if np.isnan(a[row, k]):
                    a[row, k] = a[3, k - 1] if k and not np.isnan(a[3, k - 1]) else np.nan
        a[4] = np.where(np.isnan(a[4]), 0.0, a[4])
        if np.isnan(a[:4]).any():
            continue
        out.append({"date": day, "o": a[0], "h": a[1], "l": a[2], "c": a[3], "v": a[4]})
    return out


def _walk(day: dict, k0: int, side: int, entry: float, stop: float, last: int = 72) -> tuple[float, int, str]:
    """From the entry at the open of bar k0: the stop first on a tie, a gap through the stop fills at the open, target R_TARGET x risk, else out at the close of bar `last`."""
    risk = abs(entry - stop)
    target = entry + side * R_TARGET * risk
    o, h, l, c = day["o"], day["h"], day["l"], day["c"]
    for k in range(k0, last + 1):
        if side > 0:
            if k > k0 and o[k] <= stop:
                return float(o[k]), k, "stop"
            if l[k] <= stop:
                return float(stop), k, "stop"
            if h[k] >= target:
                return float(target), k, "target"
        else:
            if k > k0 and o[k] >= stop:
                return float(o[k]), k, "stop"
            if h[k] >= stop:
                return float(stop), k, "stop"
            if l[k] <= target:
                return float(target), k, "target"
    return float(c[last]), last, "time"


def _trade(day: dict, setup: str, k0: int, side: int, stop: float) -> dict | None:
    entry = float(day["o"][k0])
    risk = (entry - stop) * side
    if not risk > 0 or not MIN_RISK <= risk / entry * 100 <= MAX_RISK:
        return None
    exit_px, k1, why = _walk(day, k0, side, entry, stop)
    return {"setup": setup, "side": side, "entry": entry, "exit": exit_px, "bars": k1 - k0 + 1, "why": why, "R": side * (exit_px - entry) / risk, "under": side * (exit_px / entry - 1) * 100,
            "k0": k0, "risk_pct": risk / entry * 100}


def day_signals(day: dict, prev: dict | None) -> list[dict]:
    o, h, l, c, v = day["o"], day["h"], day["l"], day["c"], day["v"]
    tp = (h + l + c) / 3
    cum_v = np.cumsum(v)
    vwap = np.where(cum_v > 0, np.cumsum(tp * v) / np.maximum(cum_v, 1e-9), c)
    out = []
    for name, n_bars in (("orb15", 3), ("orb30", 6)):
        hi, lo = h[:n_bars].max(), l[:n_bars].min()
        for k in range(n_bars, 56):                                   # signal bars up to ~13:30; entries to 12:30 -> k <= 51
            if k > 51:
                break
            if c[k] > hi:
                t = _trade(day, name, k + 1, 1, lo)
                if t:
                    out.append(t)
                break
            if c[k] < lo:
                t = _trade(day, name, k + 1, -1, hi)
                if t:
                    out.append(t)
                break
    if prev is not None:
        pdh, pdl = prev["h"].max(), prev["l"].min()
        for k in range(6, 52):
            if c[k] > pdh and c[k - 1] <= pdh:
                t = _trade(day, "pdhl", k + 1, 1, float(l[k]))
                if t:
                    out.append(t)
                break
            if c[k] < pdl and c[k - 1] >= pdl:
                t = _trade(day, "pdhl", k + 1, -1, float(h[k]))
                if t:
                    out.append(t)
                break
    for k in range(12, 52):
        if l[k] <= vwap[k] * 1.001 and c[k] > vwap[k] and c[k] > o[k] and c[k - 6] > vwap[k - 6] and c[k] > o[0]:
            t = _trade(day, "vwap", k + 1, 1, float(min(l[k], vwap[k] * 0.997)))
            if t:
                out.append(t)
            break
        if h[k] >= vwap[k] * 0.999 and c[k] < vwap[k] and c[k] < o[k] and c[k - 6] < vwap[k - 6] and c[k] < o[0]:
            t = _trade(day, "vwap", k + 1, -1, float(max(h[k], vwap[k] * 1.003)))
            if t:
                out.append(t)
            break
    if prev is not None:
        gap = o[0] / prev["c"][-1] - 1
        if gap >= 0.01 and c[2] > o[0] and c[2] > vwap[2]:
            t = _trade(day, "gap", 3, 1, float(l[:3].min()))
            if t:
                out.append(t)
        elif gap <= -0.01 and c[2] < o[0] and c[2] < vwap[2]:
            t = _trade(day, "gap", 3, -1, float(h[:3].max()))
            if t:
                out.append(t)
    return out


def analyse(symbol: str, df: pd.DataFrame) -> list[dict]:
    """Every trade of every setup on this stock's 5-minute candles."""
    days = sessions(df)
    closes = np.array([d["c"][-1] for d in days])
    rets = np.diff(np.log(closes)) if len(closes) > 1 else np.array([])
    events = []
    for i, day in enumerate(days):
        if i < 21:
            continue
        vol = float(np.std(rets[i - 21:i - 1]) * math.sqrt(252)) if i >= 21 else float("nan")
        if not vol > 0.05:
            continue
        for t in day_signals(day, days[i - 1]):
            events.append({**t, "sym": symbol, "date": day["date"], "year": day["date"].year, "vol": vol})
    return events


def option_returns(ev: pd.DataFrame) -> pd.DataFrame:
    """At-the-money option bought at the entry, sold at the exit: time decay for the minutes held (a trading day = one calendar day of decay)."""
    call = (ev["side"].to_numpy() > 0)
    s0, s1, vol = ev["entry"].to_numpy(float), ev["exit"].to_numpy(float), ev["vol"].to_numpy(float)
    t0 = np.full(len(ev), DTE / 365)
    t1 = t0 - (ev["bars"].to_numpy(float) * 5 / 375) / 365
    p0 = bs_price(s0, s0, t0, vol, call)
    p1 = bs_price(s1, s0, t1, vol, call)
    ev = ev.copy()
    for sp in SPREADS:
        ev[f"opt{int(sp * 100)}"] = (p1 * (1 - sp) / (p0 * (1 + sp)) - 1) * 100
    ev["prem"] = p0 / s0 * 100
    return ev


def _pf(x: pd.Series) -> float:
    w, l = x[x > 0].sum(), -x[x <= 0].sum()
    return float(w / l) if l else float("nan")


def summarise(ev: pd.DataFrame, years: float) -> list[str]:
    lines = []
    for setup in SETUPS:
        for side, label in ((1, "long / call"), (-1, "short / put")):
            g = ev[(ev["setup"] == setup) & (ev["side"] == side)]
            if len(g) < 30:
                lines.append(f"{setup:6s} {label:12s} n={len(g)} (too few)")
                continue
            by = " ".join(f"{y}:{x.opt1.mean():+.0f}%" for y, x in g.groupby("year") if len(x) >= 20)
            lines.append(f"{setup:6s} {label:12s} n={len(g):5d} ({len(g) / years:4.0f}/yr) stock: win {100 * (g.R > 0).mean():2.0f}% avgR {g.R.mean():+.2f} PF {_pf(g.R):.2f} avg {g.under.mean():+.2f}% hold {g.bars.median() * 5:3.0f}min target {100 * (g.why == 'target').mean():2.0f}% stop {100 * (g.why == 'stop').mean():2.0f}%"
                         f" | option (1% spread): avg {g.opt1.mean():+.1f}% win {100 * (g.opt1 > 0).mean():2.0f}% med {g.opt1.median():+.0f}% PF {_pf(g.opt1):.2f}"
                         f" | (3% spread): avg {g.opt3.mean():+.1f}% PF {_pf(g.opt3):.2f} | by year {by}")
    return lines


def main() -> None:
    from signals import data, runtime
    from signals.calendar_utils import ist_today
    from signals.upstox_client import UpstoxClient

    runtime.setup_logging()
    months = int(os.environ.get("RI_MONTHS", "24"))
    limit = int(os.environ.get("RI_SYMBOL_LIMIT", "0"))
    client = UpstoxClient(runtime.get_env("UPSTOX_ACCESS_TOKEN"))
    contracts = client.fetch_futures_contracts(per_symbol=1)
    symbols = sorted(contracts)[:limit] if limit else sorted(contracts)
    equity_map = data.build_instrument_map(client, symbols)
    today = ist_today()
    windows = math.ceil(months * 30.5 / 28)
    events, failed, got = [], 0, 0
    for n, (symbol, key) in enumerate(equity_map.items(), start=1):
        parts = []
        for q in range(windows):
            to_date = today - timedelta(days=28 * q)
            try:
                df = client.get_candles_between(key, "minutes", 5, to_date - timedelta(days=27), to_date)
                if not df.empty:
                    parts.append(df)
            except Exception as exc:  # noqa: BLE001
                failed += 1
                if failed <= 5:
                    print(f"5-minute {symbol} window {q} skipped: {exc}")
            client.throttle()
        if parts:
            df = pd.concat(parts).sort_index()
            df = df[~df.index.duplicated()]
            got += 1
            events += analyse(symbol, df)
        if n == 5 and got == 0:
            print("5-minute candles: every early request failed - stopping")
            break
        if n % 25 == 0:
            print(f"... {n}/{len(equity_map)} stocks, {len(events)} trades so far, {failed} failed requests", flush=True)
    if not events:
        print("no trades")
        return
    ev = option_returns(pd.DataFrame(events))
    days = ev["date"].nunique()
    years = max(days / 250, 0.1)
    print(f"stocks {got}, sessions {days} (~{years:.1f} years), trades {len(ev)}, median ATM premium {ev.prem.median():.1f}% of the price, {failed} failed requests")
    for line in summarise(ev, years):
        print(line)
    print(json.dumps({"by_hour_entry": {int(k): round(float(v), 1) for k, v in ev.groupby(ev.k0 // 12 + 9).opt1.mean().items()}}))


if __name__ == "__main__":
    main()

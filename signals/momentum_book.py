"""The Momentum book - a strategy framed from famous traders' published methods (Dec 2026), shown in the Swing tab and published as momentum_book.json.

Universe: the build's universe (NSE stocks above 5,000 crore). Market gate (O'Neil's "M"): new buys only while the equal-weight index of the universe is above its 50-day
average and that average is higher than 10 sessions earlier. Everything is read at the signal day's close; the order is for the NEXT session only (a buy-stop).

  EP  episodic pivot (Kullamagi)      the stock opens 8%+ above the previous close, its high clears the highest high of the previous 60 sessions and it closes in the upper
                                      half of the day. Buy 0.1% above that day's high; stop 0.1% under its low, at most 10% below the entry.
  MB  momentum burst (Kullamagi)      a top-2% mover (1- or 3-month return), average daily range 4%+, a tight 5-session flag (high to low 12% or less) holding the rising
                                      10/20-day EMAs (10 over 20). Buy 0.1% above the flag's high; stop 0.1% under its low, at most 8%.
  VCP trend template + tight base     close > 50 > 150 > 200-day averages, the 200-day higher than a month ago, 30%+ over the 52-week low, within 25% of the 52-week high,
      (Minervini, Weinstein, Darvas)  relative strength in the top 10% (60% 6-month + 40% 12-month return rank); a 10-session base 12% deep or less and under 60% of the range of
                                      the 40 sessions before, the close within 5% of its high. Buy 0.1% above the base high; stop 0.1% under the base low, at most 8% (at least 1%).
  Exit (all)                          no target: sold at the next open after a close under the 20-day EMA (from the 2nd session after the entry), or at the stop (a gap through it
                                      fills at the open; on the entry day only a close under it counts). One position per stock.
  Money (Turtles, Minervini)          risk 1.5% of the account per trade (shares = 1.5% of capital / (entry - stop)), at most 15 positions and 30% of the account in one, no
                                      leverage; progressive exposure: half the risk in an 8% drawdown, a quarter at 15%, full again at a new equity high.
  The book also takes the dashboard's high-range leader trades (LD) and the swing crossover quality setups (SX), with their own rules (`extra_trades`): the research
  account was +46% a year with them and about +15% on the three setups alone.
The backtest is every trade of the rules in the history held (`rows`) and the same trades run as one account (`portfolio`). No volume rule: the research data had none;
the breakout session's volume ratio is shown for information.
"""
from __future__ import annotations

import random

import numpy as np
import pandas as pd

from signals import sma_support

EPOCH = pd.Timestamp("2000-01-01")
COST_PCT = 0.10
KINDS = ("EP", "MB", "VCP", "LD", "SX", "WMB", "WVCP", "ATHR")
NAMES = {"EP": "Episodic pivot", "MB": "Momentum burst", "VCP": "Trend template + tight base", "LD": "High-range leader", "SX": "Swing crossover (quality)",
         "WMB": "Weekly momentum burst", "WVCP": "Weekly trend template + tight base", "ATHR": "All-time-high breakout retest"}
# The weekly setups (Dec 2026): signals on COMPLETED weekly candles, the buy-stop live through the next week, stops and fills on daily bars, out at the next open after a weekly
# close under the 10-week EMA; only stocks under WEEKLY_PRICE_MAX at the signal week's close (research: about +38% a year from 2023 with a -15% worst drawdown, no volume rule).
WEEKLY_GATE = "sector"        # the weekly setups trade when the stock's SECTOR is in an uptrend, not the whole market (30 Dec 2026 research, 2022-26: about +33% a year instead of +26%,
                              # from 2024 +20% instead of +18%; the worst drawdown deeper, about -23% instead of -17%). "market" restores the market gate.
ATH = dict(base_min=8, window=10, near=0.09, fail=0.90, min_hist=52, breadth=60.0)
# The ATH retest (weekly, 31 Dec 2026, your rules): a weekly CLOSE above the previous all-time high (set 8+ weeks earlier); within 10 weeks a GREEN weekly candle near that old high
# (its low within 9% of it, the close no more than 9% under it) on MORE volume than the week before; buy above that candle's high the next week; NO stop - out at the next open after a
# weekly close under the 30-week average. Traded while 60%+ of the stocks close above their own 30-week average (`wbreadth`). The candle's low sizes the trade only.
# Research (843 stocks, Jan 2022 - Nov 2026, one account 1% risk / 10 positions / 20% max): about +17% a year (15-19%), worst drawdown about -21%; 2022 -3%, 2023 +43%, 2024 +55%,
# 2025 -13%, 2026 +11%; ~100 trades a year, half win, median trade about 0%, average +24% (a few very large winners).
WEEKLY_ADR_MIN = 3.0          # the weekly setups need a 20-day average daily range of 3%+ at the week's close (29 Dec 2026 research: about +29% a year from 2022 instead of +26%, +19% from 2024 instead of +16%, the same -17% drawdown)
WEEKLY_PRICE_MAX = None         # no price line (removed at your request: with Rs 1,000 it was about +38% a year from 2023 instead of +29%)
P = dict(ep_gap=0.08, ep_look=60, ep_stop=10.0, mb_rank=0.98, adr_min=4.0, flag_n=5, flag_max=12.0, vcp_rs=0.90, base=10, wide=40, tight_max=12.0, contract=0.6, max_stop=8.0, trail=20,
         risk=1.5, slots=15, max_pos=40.0, dd_half=8.0, dd_quarter=15.0)
ROBUST_RUNS = 10         # the account re-run with the same-day ties shuffled, for the range shown next to the result
COLS = ["s", "k", "sig", "ent", "entry", "stop", "ext", "exit", "out", "pct", "held", "vr"]           # k: 0 EP / 1 MB / 2 VCP; out: 0 stop, 1 the 20-day EMA, 2 still held
OUT = ["stop", "trail", "open"]


def context(frames: dict[str, pd.DataFrame]) -> dict:
    close = pd.DataFrame({s: df["close"].set_axis(pd.DatetimeIndex(df.index).normalize()) for s, df in frames.items()}).sort_index()
    ret = close.pct_change(fill_method=None)
    idx = (1 + ret.mean(axis=1).fillna(0)).cumprod()
    s50 = idx.rolling(50).mean()
    rs = ((close / close.shift(126) - 1).rank(axis=1, pct=True) * 0.6 + (close / close.shift(252) - 1).rank(axis=1, pct=True) * 0.4).rank(axis=1, pct=True)
    wclose = close.resample("W-FRI").last()
    wrank = lambda n: (wclose / wclose.shift(n) - 1).rank(axis=1, pct=True)            # noqa: E731
    return {"market_up": (idx > s50) & (s50 > s50.shift(10)), "index": idx, "rs": rs,
            "r21": (close / close.shift(21) - 1).rank(axis=1, pct=True), "r63": (close / close.shift(63) - 1).rank(axis=1, pct=True),
            "w13": wrank(13), "w26": wrank(26), "wrs": (wrank(26) * 0.6 + wrank(52) * 0.4).rank(axis=1, pct=True),
            "wbreadth": (wclose > wclose.rolling(30).mean()).sum(axis=1) / wclose.notna().sum(axis=1).replace(0, np.nan) * 100}


def _weekly(df: pd.DataFrame, sym: str, ctx: dict, gate: pd.Series | None = None) -> dict:
    """The stock's weekly candles (Friday-stamped) and what the weekly setups read from them; `wk_of` maps every daily bar to its week."""
    dates = pd.DatetimeIndex(df.index).normalize()
    agg = {"open": "first", "high": "max", "low": "min", "close": "last", **({"volume": "sum"} if "volume" in df else {})}
    w = df.set_axis(dates).resample("W-FRI").agg(agg).dropna(subset=["open", "high", "low", "close"])
    wd = w.index
    wk_of = np.searchsorted(wd.values, dates.values, side="left")
    adr_d = pd.Series((df["high"].to_numpy(float) / df["low"].to_numpy(float) - 1) * 100).rolling(20).mean().to_numpy()
    last = np.full(len(wd), -1); last[wk_of[wk_of < len(wd)]] = np.flatnonzero(wk_of < len(wd))         # the last session of each week
    adr = np.where(last >= 0, adr_d[np.clip(last, 0, None)], np.nan)
    wO, wH, wL, wC = (w[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    col = lambda name: ctx[name][sym].reindex(wd).to_numpy(float) if sym in ctx[name] else np.full(len(wd), np.nan)      # noqa: E731
    return {"wd": wd, "wO": wO, "wH": wH, "wL": wL, "wC": wC, "e10": pd.Series(wC).ewm(span=10, adjust=False).mean().to_numpy(), "e20": pd.Series(wC).ewm(span=20, adjust=False).mean().to_numpy(),
            "s10": pd.Series(wC).rolling(10).mean().to_numpy(), "s30": pd.Series(wC).rolling(30).mean().to_numpy(), "s40": pd.Series(wC).rolling(40).mean().to_numpy(),
            "hi52": pd.Series(wH).rolling(52).max().to_numpy(), "wr": pd.Series((wH / wL - 1) * 100).rolling(10).mean().to_numpy(),
            "r13": col("w13"), "r26": col("w26"), "rs": col("wrs"), "wk_of": wk_of, "adr": adr,
            "wV": w["volume"].to_numpy(float) if "volume" in w else np.full(len(wd), np.nan), "ph": np.maximum.accumulate(np.r_[-np.inf, wH[:-1]]),
            "br": ctx["wbreadth"].reindex(wd).to_numpy(float) if "wbreadth" in ctx else np.full(len(wd), np.nan),
            "mk": [bool(ctx["market_up"].asof(d)) if len(ctx["market_up"]) else False for d in wd] if gate is None else
                  [bool(gate.iloc[i]) if (i := gate.index.searchsorted(d, side="right") - 1) >= 0 else False for d in wd]}
    # `gate` (WEEKLY_GATE = "sector"): the stock's sector index above its rising 21-day average at the week's close, in place of the market gate (no sector known: no setup)


def weekly_setup_at(W: dict, k: int, kind: str, gate: bool = True) -> dict | None:
    """The weekly setup of `kind` ("WMB" / "WVCP") on the completed week k: {trigger, stop} for the next week, or None (also without the market gate or at WEEKLY_PRICE_MAX and above)."""
    if k < 45 or (gate and not W["mk"][k]) or (WEEKLY_PRICE_MAX and not W["wC"][k] < WEEKLY_PRICE_MAX):
        return None
    if WEEKLY_ADR_MIN and not W["adr"][k] >= WEEKLY_ADR_MIN:
        return None                                                              # too slow a stock: it ties up a slot for weeks
    wH, wL, wC, e10, e20 = W["wH"], W["wL"], W["wC"], W["e10"], W["e20"]
    if kind == "WMB":
        if not ((W["r13"][k] >= 0.98 or W["r26"][k] >= 0.98) and W["wr"][k] >= 6):
            return None
        for n in (2, 3, 4):
            fh, fl = wH[k - n + 1:k + 1].max(), wL[k - n + 1:k + 1].min()
            if (fh - fl) / fh * 100 <= 12 and fl >= min(e10[k], e20[k]) * 0.98 and e10[k] > e20[k]:
                return {"kind": "WMB", "trigger": fh * 1.001, "stop": max(fl * 0.999, fh * 1.001 * 0.90), "weeks": n}
        return None
    s10, s30, s40 = W["s10"], W["s30"], W["s40"]
    if np.isnan(s40[k - 4]) or np.isnan(W["hi52"][k]):
        return None
    if not (wC[k] > s10[k] > s30[k] > s40[k] and s40[k] > s40[k - 4] and W["rs"][k] >= 0.90 and wC[k] >= 0.75 * W["hi52"][k]):
        return None
    bh, bl = wH[k - 4:k + 1].max(), wL[k - 4:k + 1].min()
    ph = wH[k - 19:k - 4].max() - wL[k - 19:k - 4].min()
    if (bh - bl) / bh * 100 <= 15 and (bh - bl) <= 0.6 * ph and wC[k] >= bh * 0.95:
        return {"kind": "WVCP", "trigger": bh * 1.001, "stop": max(bl * 0.999, bh * 1.001 * 0.88), "weeks": 5}
    return None


def ath_setup_at(W: dict, k: int, gate: bool = True) -> dict | None:
    """The ATH retest on the completed week k (see ATH): {trigger, stop (the candle's low - sizing only), level (the old high), brk (the breakout week)} or None."""
    wO, wH, wL, wC, wV, ph = W["wO"], W["wH"], W["wL"], W["wC"], W["wV"], W["ph"]
    if k < ATH["min_hist"] + 1 or (gate and not W["br"][k] >= ATH["breadth"]):
        return None
    if not (wC[k] > wO[k] and wV[k] > wV[k - 1]):
        return None                                                              # a green candle on more volume than the week before
    for b in range(k - 1, max(ATH["min_hist"], k - ATH["window"]) - 1, -1):    # the latest breakout in the last 10 weeks
        if not (wC[b] > ph[b] and wC[b - 1] <= ph[b - 1]):
            continue
        lvl = ph[b]
        if b - int(np.argmax(wH[:b])) < ATH["base_min"] or (wC[b + 1:k + 1] < lvl * ATH["fail"]).any():
            return None                                                          # too recent an old high, or the breakout failed since
        lo, hi = lvl * (1 - ATH["near"]), lvl * (1 + ATH["near"])
        if lo <= wL[k] <= hi and wC[k] >= lo:
            return {"kind": "ATHR", "trigger": wH[k] * 1.001, "stop": wL[k] * 0.999, "level": float(lvl), "brk": b, "weeks": k - b}
        return None
    return None


def ath_trades(a: dict, W: dict) -> list[dict]:
    """Every ATH retest trade in one stock: filled in the week after the candle above its high (at the trigger or the open; cancelled if the candle's low breaks first); one trade per
    breakout; out at the next open after a weekly close under the 30-week average (no stop)."""
    O, H, L, C, n = a["o"], a["h"], a["l"], a["c"], a["n"]
    wk_of, wC, s30 = W["wk_of"], W["wC"], W["s30"]
    out, busy, used = [], -1, set()
    for k in range(ATH["min_hist"] + 1, len(wC) - 1):
        st = ath_setup_at(W, k)
        if st is None or st["brk"] in used:
            continue
        e = None
        for d in np.flatnonzero(wk_of == k + 1):
            if H[d] > st["trigger"]:
                e = int(d); break
            if L[d] <= st["stop"]:
                break                                                            # the candle's low broke before the buy: the setup is spent
        if e is None or e <= busy:
            continue
        entry = max(O[e], st["trigger"])
        ext, px, why = n - 1, C[n - 1], 2
        for d in range(e, n - 1):
            j = wk_of[d]
            if wk_of[d + 1] != j and j < len(wC) and not np.isnan(s30[j]) and wC[j] < s30[j]:
                ext, px, why = d + 1, O[d + 1], 1; break
        used.add(st["brk"])
        sig = int(np.flatnonzero(wk_of == k)[-1])
        out.append({"kind": "ATHR", "sig": sig, "ent": e, "entry": float(entry), "stop": float(st["stop"]), "ext": ext, "exit": float(px), "out": why,
                    "pct": float((px / entry - 1) * 100 - COST_PCT), "held": int(ext - e), "vr": None})
        busy = ext if why != 2 else n
    return out


def weekly_trades(a: dict, W: dict, kind: str) -> list[dict]:
    """Every trade of one weekly setup in one stock: a setup on week k, filled in week k+1 above the trigger (the first session that trades through it, at the trigger or the open), the
    stop on daily bars (a gap fills at the open; on the entry day only a close under it counts), out at the next open after a weekly close under the 10-week EMA (from the 4th session)."""
    O, H, L, C, n = a["o"], a["h"], a["l"], a["c"], a["n"]
    wk_of, wC, e10 = W["wk_of"], W["wC"], W["e10"]
    out, busy = [], -1
    for k in range(45, len(wC) - 1):
        st = weekly_setup_at(W, k, kind)
        if st is None:
            continue
        days = np.flatnonzero(wk_of == k + 1)
        e = next((int(d) for d in days if H[d] > st["trigger"]), None)
        if e is None or e <= busy:
            continue
        entry, stop = max(O[e], st["trigger"]), st["stop"]
        ext, px, why = n - 1, C[n - 1], 2
        if C[e] <= stop:
            ext, px, why = e, C[e], 0
        else:
            for d in range(e + 1, n):
                if O[d] <= stop:
                    ext, px, why = d, O[d], 0; break
                if L[d] <= stop:
                    ext, px, why = d, stop, 0; break
                j = wk_of[d]
                if d + 1 < n and wk_of[d + 1] != j and j < len(wC) and d - e >= 3 and wC[j] < e10[j]:
                    ext, px, why = d + 1, O[d + 1], 1; break
        sig = int(np.flatnonzero(wk_of == k)[-1])
        out.append({"kind": kind, "sig": sig, "ent": e, "entry": float(entry), "stop": float(stop), "ext": ext, "exit": float(px), "out": why,
                    "pct": float((px / entry - 1) * 100 - COST_PCT), "held": int(ext - e), "vr": None})
        busy = ext if why != 2 else n
    return out


def _arrays(df: pd.DataFrame, sym: str, ctx: dict) -> dict:
    dates = pd.DatetimeIndex(df.index).normalize()
    o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    v = df["volume"].to_numpy(float) if "volume" in df else np.full(len(c), np.nan)
    col = lambda name: ctx[name][sym].reindex(dates).to_numpy(float) if sym in ctx[name] else np.full(len(c), np.nan)      # noqa: E731
    return {"dates": dates, "o": o, "h": h, "l": l, "c": c, "v": v, "n": len(c),
            "e10": pd.Series(c).ewm(span=10, adjust=False).mean().to_numpy(), "e20": pd.Series(c).ewm(span=P["trail"], adjust=False).mean().to_numpy(),
            "s50": pd.Series(c).rolling(50).mean().to_numpy(), "s150": pd.Series(c).rolling(150).mean().to_numpy(), "s200": pd.Series(c).rolling(200).mean().to_numpy(),
            "hi252": pd.Series(h).rolling(252).max().to_numpy(), "lo252": pd.Series(l).rolling(252).min().to_numpy(),
            "adr": pd.Series((h / l - 1) * 100).rolling(20).mean().to_numpy(), "vavg": pd.Series(v).shift(1).rolling(20).mean().to_numpy(),
            "mk": ctx["market_up"].reindex(dates).fillna(False).to_numpy(bool), "rs": col("rs"), "r21": col("r21"), "r63": col("r63")}


def setup_at(a: dict, k: int, only: str | None = None, gate: bool = True) -> dict | None:
    """The setup at the close of bar k (the order is for bar k+1): {kind, trigger, stop}, the first that applies in the order EP, MB, VCP (`only`: that kind alone); None without
    the market gate (gate=False: the same setup while the gate is off - the live orders show it, marked, at your request; the backtest never takes it)."""
    if k < 70 or (gate and not a["mk"][k]):
        return None                                                                  # EP / MB need about 3 months of candles (new listings count); the template needs a year
    o, h, l, c = a["o"], a["h"], a["l"], a["c"]
    if only in (None, "EP") and o[k] >= c[k - 1] * (1 + P["ep_gap"]) and h[k] > h[k - P["ep_look"] - 1:k - 1].max() and c[k] >= (h[k] + l[k]) / 2:
        return {"kind": "EP", "trigger": h[k] * 1.001, "stop_ref": l[k] * 0.999, "max_stop": P["ep_stop"]}
    if only in (None, "MB") and (a["r21"][k] >= P["mb_rank"] or a["r63"][k] >= P["mb_rank"]) and a["adr"][k] >= P["adr_min"]:
        fh, fl = h[k - P["flag_n"] + 1:k + 1].max(), l[k - P["flag_n"] + 1:k + 1].min()
        if (fh - fl) / fh * 100 <= P["flag_max"] and fl >= min(a["e10"][k], a["e20"][k]) * 0.98 and a["e10"][k] > a["e20"][k]:
            return {"kind": "MB", "trigger": fh * 1.001, "stop_ref": fl * 0.999, "max_stop": P["max_stop"]}
    if only not in (None, "VCP"):
        return None
    s50, s150, s200 = a["s50"], a["s150"], a["s200"]
    if k < 260 or np.isnan(s200[k - 21]) or np.isnan(a["hi252"][k]):
        return None
    if not (c[k] > s50[k] > s150[k] > s200[k] and s200[k] > s200[k - 21] and c[k] >= 1.3 * a["lo252"][k] and c[k] >= 0.75 * a["hi252"][k] and a["rs"][k] >= P["vcp_rs"]):
        return None
    B, W = P["base"], P["wide"]
    pivot, lo = h[k - B + 1:k + 1].max(), l[k - B + 1:k + 1].min()
    prior = h[k - B - W + 1:k - B + 1].max() - l[k - B - W + 1:k - B + 1].min()
    if (pivot - lo) / pivot * 100 > P["tight_max"] or (pivot - lo) > P["contract"] * prior or c[k] < pivot * 0.95:
        return None
    return {"kind": "VCP", "trigger": pivot * 1.001, "stop_ref": lo * 0.999, "max_stop": P["max_stop"]}


def _stop(entry: float, st: dict) -> float:
    stop = max(st["stop_ref"], entry * (1 - st["max_stop"] / 100))
    return entry * 0.99 if (entry - stop) / entry * 100 < 1.0 else stop


def trades(a: dict, only: str | None = None) -> list[dict]:
    """Every trade of one stock: the setup at the close of k, filled at k+1 above the trigger, out at the stop or the open after a close under the 20-day EMA."""
    o, h, l, c, n = a["o"], a["h"], a["l"], a["c"], a["n"]
    out, busy = [], -1
    for t in range(71, n):
        if t <= busy:
            continue
        st = setup_at(a, t - 1, only)
        if st is None or not h[t] > st["trigger"]:
            continue
        entry = max(o[t], st["trigger"])
        stop = _stop(entry, st)
        ext, px, why = n - 1, c[n - 1], 2
        if c[t] <= stop:
            ext, px, why = t, c[t], 0
        else:
            for k in range(t + 1, n):
                if o[k] <= stop:
                    ext, px, why = k, o[k], 0; break
                if l[k] <= stop:
                    ext, px, why = k, stop, 0; break
                if k - t >= 2 and c[k] < a["e20"][k] and k + 1 < n:
                    ext, px, why = k + 1, o[k + 1], 1; break
        vr = a["v"][t] / a["vavg"][t] if a["vavg"][t] == a["vavg"][t] and a["vavg"][t] > 0 else None
        out.append({"kind": st["kind"], "sig": t - 1, "ent": t, "entry": float(entry), "stop": float(stop), "ext": ext, "exit": float(px), "out": why,
                    "pct": float((px / entry - 1) * 100 - COST_PCT), "held": int(ext - t), "vr": None if vr is None else round(float(vr), 2)})
        busy = ext if why != 2 else n
    return out


def portfolio(rows: list[list], symbols: list[str], frames: dict[str, pd.DataFrame], start: pd.Timestamp | None = None, settings: dict | None = None) -> dict:
    """The trades run as one account (100 at the start): sized from the stop (P['risk'] % of equity), at most P['slots'] positions and P['max_pos'] % in one, no leverage,
    progressive exposure; marked to market at every close. -> monthly returns, yearly returns, the equity curve by month, CAGR, worst drawdown."""
    S = {**{k: P[k] for k in ("risk", "slots", "max_pos", "dd_half", "dd_quarter")}, "lev": 1.0, "rate": 15.0, **(settings or {})}
    c = {k: i for i, k in enumerate(COLS)}
    closes = {s: dict(zip(((pd.DatetimeIndex(frames[s].index).normalize() - EPOCH).days), frames[s]["close"].to_numpy(float))) for s in symbols if s in frames}
    days = sorted(set().union(*[set(x) for x in closes.values()])) if closes else []
    if start is not None:
        days = [d for d in days if d >= (start - EPOCH).days]
    by_ent: dict[int, list] = {}
    for r in sorted(rows, key=lambda r: (r[c["ent"]], r[c["k"]])):
        by_ent.setdefault(r[c["ent"]], []).append(r)
    eq = cash = peak = 100.0
    pos, held, last, curve = [], set(), {}, {}
    for d in days:
        keep = []
        for p in pos:
            if p["ext"] <= d and not p["open"]:
                cash += p["qty"] * p["exit"] * (1 - COST_PCT / 200); held.discard(p["sym"])
            else:
                keep.append(p)
        pos = keep
        dd = (eq / peak - 1) * 100
        scale = 0.25 if dd <= -S["dd_quarter"] else 0.5 if dd <= -S["dd_half"] else 1.0
        for r in by_ent.get(d, []):
            sym = symbols[r[c["s"]]]
            if sym in held or len(pos) >= S["slots"] or sym not in closes:
                continue
            sp = (r[c["entry"]] - r[c["stop"]]) / r[c["entry"]] * 100
            gross = sum(p["qty"] * last.get(p["sym"], p["entry"]) for p in pos)
            size = min(eq * S["risk"] * scale / sp, eq * S["max_pos"] / 100, max(0.0, S["lev"] * eq - gross)) if sp > 0 else 0.0
            if not sp > 0 or size < eq * 0.01:
                continue
            q = size / r[c["entry"]]
            cash -= size * (1 + COST_PCT / 200)
            pos.append({"sym": sym, "qty": q, "entry": r[c["entry"]], "ext": r[c["ext"]], "exit": r[c["exit"]], "open": r[c["out"]] == 2}); held.add(sym)
        if cash < 0:
            cash -= -cash * S["rate"] / 100 / 365 * 1.4                              # interest on the borrowed part (about 1.4 calendar days a session)
        val = 0.0
        for p in pos:
            px = closes[p["sym"]].get(d)
            if px is not None:
                last[p["sym"]] = px
            val += p["qty"] * last.get(p["sym"], p["entry"])
        eq = cash + val; peak = max(peak, eq); curve[d] = eq
    if not curve:
        return {}
    s = pd.Series(list(curve.values()), index=EPOCH + pd.to_timedelta(list(curve.keys()), unit="D"))
    m = s.resample("ME").last()
    mr = pd.concat([pd.Series([(m.iloc[0] / 100 - 1) * 100], index=[m.index[0]]), m.pct_change().dropna() * 100])
    y = s.resample("YE").last()
    yr = (y / pd.concat([pd.Series([100.0]), y.iloc[:-1]]).values - 1) * 100
    years = max((s.index[-1] - s.index[0]).days / 365.25, 1e-9)
    return {"start": s.index[0].strftime("%Y-%m-%d"), "end": s.index[-1].strftime("%Y-%m-%d"), "cagr": round(float((s.iloc[-1] / 100) ** (1 / years) * 100 - 100), 1),
            "max_dd": round(float((s / s.cummax() - 1).min() * 100), 1), "avg_month": round(float(mr.mean()), 2), "median_month": round(float(mr.median()), 2),
            "up_months": round(float((mr > 0).mean() * 100)), "worst_month": round(float(mr.min()), 1), "best_month": round(float(mr.max()), 1), "months_10": round(float((mr >= 10).mean() * 100)),
            "monthly": [[d.strftime("%Y-%m"), round(float(v), 2)] for d, v in mr.items()], "yearly": [[int(d.year), round(float(v), 1)] for d, v in zip(y.index, yr)],
            "equity": [[d.strftime("%Y-%m"), round(float(v), 1)] for d, v in m.items()], "settings": S}


def extra_trades(lead: dict | None, past_sma: dict | None) -> list[dict]:
    """The leader trades (leader_trades.history) and the swing crossover quality trades (sma_support.history, long daily crossovers with the quality tag) as book trades."""
    out = []
    if lead:
        c = {k: i for i, k in enumerate(lead["cols"])}
        for r in lead["rows"]:
            out.append({"kind": "LD", "sym": lead["symbols"][r[c["s"]]], "sig": r[c["sig"]], "ent": r[c["ent"]], "entry": r[c["entry"]], "stop": r[c["stop"]], "ext": r[c["ext"]], "exit": r[c["exit"]],
                        "out": 2 if r[c["out"]] == 2 else (0 if r[c["out"]] == 0 else 1), "pct": r[c["pct"]]})
    if past_sma:
        c = {k: i for i, k in enumerate(past_sma["cols"])}
        for r in past_sma["rows"]:
            if r[c["tf"]] == 0 and r[c["side"]] == 0 and r[c["q"]] == 1:
                out.append({"kind": "SX", "sym": past_sma["symbols"][r[c["s"]]], "sig": r[c["sig"]], "ent": r[c["ent"]], "entry": r[c["entry"]], "stop": r[c["stop"]], "ext": r[c["ext"]],
                            "exit": r[c["exit"]], "out": 0 if r[c["out"]] == 0 else 1, "pct": r[c["pct"]]})
    return out


STRATS = {                                                                         # the four views: three single setups and the combined book, each sized for its own account
    "PG": {"name": "Power Gap", "kind": "EP", "settings": {"risk": 3.0, "slots": 10, "max_pos": 40.0, "lev": 2.0}},
    "MB": {"name": "Momentum burst", "kind": "MB", "settings": {"risk": 1.0, "slots": 10, "max_pos": 40.0, "lev": 2.0}},
    "VCP": {"name": "Tight-base breakout", "kind": "VCP", "settings": {"risk": 1.0, "slots": 15, "max_pos": 40.0, "lev": 1.5}},
    "BOOK": {"name": "Combined book", "kind": None, "settings": {"risk": 1.5, "slots": 15, "max_pos": 40.0, "lev": 1.0}, "quality": False},   # the volume rule (QUALITY) is off: back to the unfiltered book on request (29 Dec 2026)
    "WK": {"name": "Weekly setups", "kind": "WEEKLY", "settings": {"risk": 1.5, "slots": 15, "max_pos": 40.0, "lev": 1.0}},
    "ATH": {"name": "ATH retest (weekly)", "kind": "ATHR", "settings": {"risk": 1.0, "slots": 10, "max_pos": 20.0, "lev": 1.0}},
}
# The combined book's quality rule for its three setups (Dec 2026 research, 2021-26 and again on 2023-26 alone): take a breakout only when the breakout day's volume is at least
# VOL_MIN x its 20-day average (a price line PRICE_MAX was tested and dropped) - known only at the close, so the trade is bought AT THAT CLOSE (and only when the
# close is still above the buy-stop level and above the stop). Trade by trade 2024-26: +3.0% against +1.8%; as one account from 2023 about +34% a year against +29%.
QUALITY = {"vol_min": 1.5, "price_max": None     # no price line (removed at your request: with it, about +34% a year from 2023 instead of +28%)
}


def quality_close(a: dict, x: dict) -> dict | None:
    """The combined book's version of a trade (QUALITY): None unless the signal close is under the price line, the breakout day's volume is at least the volume line and that day
    closed above the buy-stop level and the stop; then bought at that close, with the same stop and exit."""
    t = x["ent"]
    px = float(a["c"][t])
    if (QUALITY["price_max"] and a["c"][x["sig"]] >= QUALITY["price_max"]) or x["vr"] is None or x["vr"] < QUALITY["vol_min"] or x["ext"] == t or px <= x["stop"] or px < x["entry"]:
        return None
    return {**x, "entry": px, "pct": float((x["exit"] / px - 1) * 100 - COST_PCT)}


def _weekly_into(v: dict, sym: str, a: dict, W: dict, dates, T: int, sec_info: dict, symbols: list, day) -> None:
    """The weekly view's rows, positions held and orders for one stock (both weekly setups). The orders come from the last COMPLETED week: for the next week when this week is over
    (the last candle is a Friday), else for the week now running - still waiting while no session of it has traded through the trigger."""
    wk_of, wC, e10 = W["wk_of"], W["wC"], W["e10"]
    done = dates[-1].weekday() == 4
    k = len(wC) - 1 if done else len(wC) - 2
    for kind in ("WMB", "WVCP"):
        tr = weekly_trades(a, W, kind)
        if tr:
            if sym not in symbols:
                symbols.append(sym)
            idx = symbols.index(sym)
            for x in tr:
                v["rows"].append([idx, KINDS.index(kind), day(dates[x["sig"]]), day(dates[x["ent"]]), round(x["entry"], 2), round(x["stop"], 2), day(dates[x["ext"]]), round(x["exit"], 2),
                                  x["out"], round(x["pct"], 2), x["held"], None])
            x = tr[-1]
            if x["out"] == 2:
                v["held"].append({"symbol": sym, "kind": kind, **sec_info, "entry_date": dates[x["ent"]].strftime("%Y-%m-%d"), "entry": round(x["entry"], 2), "stop": round(x["stop"], 2),
                                  "last": round(float(a["c"][T]), 2), "pnl_pct": round(float((a["c"][T] / x["entry"] - 1) * 100), 2), "ema20": round(float(e10[-1]), 2), "exit_line": "10-week EMA",
                                  "sell_next_open": bool(done and T - x["ent"] >= 3 and wC[-1] < e10[-1]), "sessions": int(T - x["ent"])})
                continue
        st = weekly_setup_at(W, k, kind) if k >= 0 else None; gate_off = False
        if st is None and k >= 0 and not W["mk"][k]:
            st = weekly_setup_at(W, k, kind, gate=False); gate_off = st is not None
        if st is None:
            continue
        if not done and any(a["h"][d] > st["trigger"] for d in np.flatnonzero(wk_of == k + 1)):
            continue                                                             # this week already traded through it (bought, or the setup is spent)
        trig, stop = float(st["trigger"]), float(st["stop"])
        v["setups"].append({"symbol": sym, "kind": kind, **sec_info, "close": round(float(a["c"][T]), 2), "trigger": round(trig, 2), "stop": round(stop, 2),
                            "risk_pct": round((trig - stop) / trig * 100, 2), "to_trigger_pct": round(float((trig / a["c"][T] - 1) * 100), 2), "vr": None,
                            "rs": None if W["rs"][k] != W["rs"][k] else int(round(float(W["rs"][k]) * 100)), "weeks": st["weeks"],
                            "valid": "next week" if done else "this week", "gate_off": gate_off})


def _ath_into(v: dict, sym: str, a: dict, W: dict, dates, T: int, sec_info: dict, symbols: list, day) -> None:
    """The ATH retest view's rows, position held and order for one stock (orders from the last COMPLETED week, as in `_weekly_into`)."""
    wk_of, wC, s30 = W["wk_of"], W["wC"], W["s30"]
    done = dates[-1].weekday() == 4
    k = len(wC) - 1 if done else len(wC) - 2
    tr = ath_trades(a, W)
    if tr:
        if sym not in symbols:
            symbols.append(sym)
        idx = symbols.index(sym)
        for x in tr:
            v["rows"].append([idx, KINDS.index("ATHR"), day(dates[x["sig"]]), day(dates[x["ent"]]), round(x["entry"], 2), round(x["stop"], 2), day(dates[x["ext"]]), round(x["exit"], 2),
                              x["out"], round(x["pct"], 2), x["held"], None])
        x = tr[-1]
        if x["out"] == 2:
            line = s30[k] if k >= 0 and not np.isnan(s30[k]) else float("nan")
            v["held"].append({"symbol": sym, "kind": "ATHR", **sec_info, "entry_date": dates[x["ent"]].strftime("%Y-%m-%d"), "entry": round(x["entry"], 2), "stop": round(x["stop"], 2),
                              "last": round(float(a["c"][T]), 2), "pnl_pct": round(float((a["c"][T] / x["entry"] - 1) * 100), 2), "ema20": None if line != line else round(float(line), 2),
                              "exit_line": "30-week average", "sell_next_open": bool(done and wC[-1] < s30[-1]), "sessions": int(T - x["ent"])})
            return
    st = ath_setup_at(W, k) if k >= 0 else None; gate_off = False
    if st is None and k >= 0 and not W["br"][k] >= ATH["breadth"]:
        st = ath_setup_at(W, k, gate=False); gate_off = st is not None
    if st is None:
        return
    if not done and any(a["h"][d] > st["trigger"] or a["l"][d] <= st["stop"] for d in np.flatnonzero(wk_of == k + 1)):
        return                                                                   # this week already bought it, or broke the candle's low
    trig, stop = float(st["trigger"]), float(st["stop"])
    v["setups"].append({"symbol": sym, "kind": "ATHR", **sec_info, "close": round(float(a["c"][T]), 2), "trigger": round(trig, 2), "stop": round(stop, 2),
                        "risk_pct": round((trig - stop) / trig * 100, 2), "to_trigger_pct": round(float((trig / a["c"][T] - 1) * 100), 2), "vr": None,
                        "rs": None if W["rs"][k] != W["rs"][k] else int(round(float(W["rs"][k]) * 100)), "weeks": st["weeks"], "level": round(st["level"], 2),
                        "valid": "next week" if done else "this week", "gate_off": gate_off})


def build(frames: dict[str, pd.DataFrame], sectors: dict[str, str], fo: set[str], now, extra: list[dict] | None = None) -> dict:
    """momentum_book.json: for each of STRATS - today's setups (orders for the next session), the trades still held, every past trade and the account backtest."""
    ctx = context(frames)
    flags = sma_support.sector_flags(frames, sectors)
    day = lambda d: int((pd.Timestamp(d) - EPOCH).days)                       # noqa: E731
    symbols: list[str] = []
    out = {k: {"name": v["name"], "settings": {"rate": 15.0, "dd_half": P["dd_half"], "dd_quarter": P["dd_quarter"], **v["settings"]}, "setups": [], "held": [], "rows": [], "quality": bool(v.get("quality"))} for k, v in STRATS.items()}
    asof = None
    for sym, df in frames.items():
        if df is None or len(df) < 75:
            continue
        a = _arrays(df, sym, ctx)
        dates, T = a["dates"], a["n"] - 1
        asof = dates[-1] if asof is None or dates[-1] > asof else asof
        sec = sectors.get(sym)
        sec_info = {"fo": sym in fo, "sector": sec, "sector_known": sec in flags, "sector_ok": bool(sec in flags and sma_support._asof(flags[sec]["d"], dates[-1]))}
        W = None
        for key, cfg in STRATS.items():
            if cfg["kind"] in ("WEEKLY", "ATHR"):
                if W is None:
                    sec_gate = (flags[sec]["d"] if sec in flags else pd.Series(False, index=dates[:1])) if WEEKLY_GATE == "sector" else None
                    W = _weekly(df, sym, ctx, sec_gate)
                (_weekly_into if cfg["kind"] == "WEEKLY" else _ath_into)(out[key], sym, a, W, dates, T, sec_info, symbols, day)
                continue
            tr = trades(a, cfg["kind"])
            taken = [q for q in (quality_close(a, x) for x in tr) if q] if cfg.get("quality") else tr
            if taken:
                if sym not in symbols:
                    symbols.append(sym)
                idx = symbols.index(sym)
                for x in taken:
                    out[key]["rows"].append([idx, KINDS.index(x["kind"]), day(dates[x["sig"]]), day(dates[x["ent"]]), round(x["entry"], 2), round(x["stop"], 2), day(dates[x["ext"]]),
                                             round(x["exit"], 2), x["out"], round(x["pct"], 2), x["held"], x["vr"]])
                x = taken[-1]
                if x["out"] == 2:
                    out[key]["held"].append({"symbol": sym, "kind": x["kind"], **sec_info, "entry_date": dates[x["ent"]].strftime("%Y-%m-%d"), "entry": round(x["entry"], 2),
                                             "stop": round(x["stop"], 2), "last": round(float(a["c"][T]), 2), "pnl_pct": round(float((a["c"][T] / x["entry"] - 1) * 100), 2),
                                             "ema20": round(float(a["e20"][T]), 2), "sell_next_open": bool(T - x["ent"] >= 2 and a["c"][T] < a["e20"][T]), "sessions": int(T - x["ent"])})
            if not (tr and tr[-1]["out"] == 2):
                st = setup_at(a, T, cfg["kind"]); gate_off = False
                if st is None and not a["mk"][T]:                                   # the market gate is off: still show the setup, marked (gate-off trades made about half as much)
                    st = setup_at(a, T, cfg["kind"], gate=False); gate_off = st is not None
                if st is not None and cfg.get("quality") and QUALITY["price_max"] and not a["c"][T] < QUALITY["price_max"]:
                    st = None                                                           # the combined book leaves out the stocks priced at the line or above
                if st is not None:
                    trig = float(st["trigger"]); stop = _stop(trig, st)
                    vbase = float(np.nanmean(a["v"][-20:])) if a["n"] >= 20 else float("nan")
                    out[key]["setups"].append({"min_volume": int(round(QUALITY["vol_min"] * vbase)) if cfg.get("quality") and vbase == vbase and vbase > 0 else None,"symbol": sym, "kind": st["kind"], **sec_info, "close": round(float(a["c"][T]), 2), "trigger": round(trig, 2), "stop": round(stop, 2),
                                               "risk_pct": round((trig - stop) / trig * 100, 2), "to_trigger_pct": round(float((trig / a["c"][T] - 1) * 100), 2),
                                               "vr": None if not (a["vavg"][T] == a["vavg"][T] and a["vavg"][T] > 0) else round(float(a["v"][T] / a["vavg"][T]), 2),
                                               "rs": None if a["rs"][T] != a["rs"][T] else int(round(float(a["rs"][T]) * 100)), "gate_off": gate_off})
    for x in extra or []:                                                        # the combined book also takes the leaders and the swing crossover (quality), with their own entries and exits
        if x["sym"] not in frames:
            continue
        if x["sym"] not in symbols:
            symbols.append(x["sym"])
        out["BOOK"]["rows"].append([symbols.index(x["sym"]), KINDS.index(x["kind"]), int(x["sig"]), int(x["ent"]), round(float(x["entry"]), 2), round(float(x["stop"]), 2), int(x["ext"]),
                                    round(float(x["exit"]), 2), int(x["out"]), round(float(x["pct"]), 2),
                                    int(np.busday_count((EPOCH + pd.Timedelta(days=int(x["ent"]))).date(), (EPOCH + pd.Timedelta(days=int(x["ext"]))).date())), None])
    for key, v in out.items():
        v["setups"].sort(key=lambda r: (KINDS.index(r["kind"]), r["to_trigger_pct"]))
        v["held"].sort(key=lambda r: r["entry_date"])
        v["rows"].sort(key=lambda r: (r[3], r[1], r[0]))
        v["portfolio"] = portfolio(v["rows"], symbols, frames, start=pd.Timestamp("2022-01-01"), settings=v["settings"])
        runs = []                                                                # the same account with the same-day ties taken in other orders: how much luck is in the result
        for seed in range(ROBUST_RUNS):
            rows = list(v["rows"]); random.Random(seed).shuffle(rows)
            q = portfolio(rows, symbols, frames, start=pd.Timestamp("2022-01-01"), settings=v["settings"])
            if q:
                runs.append((q["cagr"], q["max_dd"], q["avg_month"]))
        if runs:
            r = np.array(runs)
            v["portfolio"]["robust"] = {"runs": len(runs), "cagr_median": round(float(np.median(r[:, 0])), 1), "cagr_min": round(float(r[:, 0].min()), 1), "cagr_max": round(float(r[:, 0].max()), 1),
                                        "dd_median": round(float(np.median(r[:, 1])), 1), "dd_worst": round(float(r[:, 1].min()), 1), "avg_month_median": round(float(np.median(r[:, 2])), 2)}
        v["kinds"] = sorted({r[1] for r in v["rows"]})
        if v["portfolio"]:                                                      # the market over the same months (the equal-weight index, 100 at the account's start), for the chart
            ix = ctx["index"]
            ix = ix[ix.index >= pd.Timestamp(v["portfolio"]["start"])]
            if len(ix):
                mi = (ix / ix.iloc[0] * 100).resample("ME").last()
                v["portfolio"]["bench"] = [[d.strftime("%Y-%m"), round(float(x), 1)] for d, x in mi.items() if d.strftime("%Y-%m") in {e[0] for e in v["portfolio"]["equity"]}]
    mk = ctx["market_up"]
    return {"asof": None if asof is None else asof.strftime("%Y-%m-%d"), "updated_at": now.isoformat(), "universe": len(frames), "market_ok": bool(len(mk) and mk.iloc[-1]),
            "ath_breadth": None if not len(ctx["wbreadth"].dropna()) else round(float(ctx["wbreadth"].dropna().iloc[-1]), 1), "ath_breadth_min": ATH["breadth"],
            "names": NAMES, "kinds": list(KINDS), "params": P, "cols": COLS, "out": OUT, "symbols": symbols, "fo": [s for s in symbols if s in fo],
            "sectors": {s: sectors.get(s) for s in symbols}, "order": list(STRATS), "strategies": out, "quality": QUALITY}

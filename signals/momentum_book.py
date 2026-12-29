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
KINDS = ("EP", "MB", "VCP", "LD", "SX")
NAMES = {"EP": "Episodic pivot", "MB": "Momentum burst", "VCP": "Trend template + tight base", "LD": "High-range leader", "SX": "Swing crossover (quality)"}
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
    return {"market_up": (idx > s50) & (s50 > s50.shift(10)), "index": idx, "rs": rs,
            "r21": (close / close.shift(21) - 1).rank(axis=1, pct=True), "r63": (close / close.shift(63) - 1).rank(axis=1, pct=True)}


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


def setup_at(a: dict, k: int, only: str | None = None) -> dict | None:
    """The setup at the close of bar k (the order is for bar k+1): {kind, trigger, stop}, the first that applies in the order EP, MB, VCP (`only`: that kind alone); None without
    the market gate."""
    if k < 70 or not a["mk"][k]:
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
    "BOOK": {"name": "Combined book", "kind": None, "settings": {"risk": 1.5, "slots": 15, "max_pos": 40.0, "lev": 1.0}, "quality": True},
}
# The combined book's quality rule for its three setups (Dec 2026 research, 2021-26 and again on 2023-26 alone): take a breakout only when the breakout day's volume is at least
# VOL_MIN x its 20-day average and the stock's close on the signal day is under PRICE_MAX rupees - known only at the close, so the trade is bought AT THAT CLOSE (and only when the
# close is still above the buy-stop level and above the stop). Trade by trade 2024-26: +3.0% against +1.8%; as one account from 2023 about +34% a year against +29%.
QUALITY = {"vol_min": 1.5, "price_max": 1000.0
}


def quality_close(a: dict, x: dict) -> dict | None:
    """The combined book's version of a trade (QUALITY): None unless the signal close is under the price line, the breakout day's volume is at least the volume line and that day
    closed above the buy-stop level and the stop; then bought at that close, with the same stop and exit."""
    t = x["ent"]
    px = float(a["c"][t])
    if a["c"][x["sig"]] >= QUALITY["price_max"] or x["vr"] is None or x["vr"] < QUALITY["vol_min"] or x["ext"] == t or px <= x["stop"] or px < x["entry"]:
        return None
    return {**x, "entry": px, "pct": float((x["exit"] / px - 1) * 100 - COST_PCT)}


def build(frames: dict[str, pd.DataFrame], sectors: dict[str, str], fo: set[str], now, extra: list[dict] | None = None) -> dict:
    """momentum_book.json: for each of STRATS - today's setups (orders for the next session), the trades still held, every past trade and the account backtest."""
    ctx = context(frames)
    flags = sma_support.sector_flags(frames, sectors)
    day = lambda d: int((pd.Timestamp(d) - EPOCH).days)                       # noqa: E731
    symbols: list[str] = []
    out = {k: {"name": v["name"], "settings": {"rate": 15.0, "dd_half": P["dd_half"], "dd_quarter": P["dd_quarter"], **v["settings"]}, "setups": [], "held": [], "rows": []} for k, v in STRATS.items()}
    asof = None
    for sym, df in frames.items():
        if df is None or len(df) < 75:
            continue
        a = _arrays(df, sym, ctx)
        dates, T = a["dates"], a["n"] - 1
        asof = dates[-1] if asof is None or dates[-1] > asof else asof
        sec = sectors.get(sym)
        sec_info = {"fo": sym in fo, "sector": sec, "sector_known": sec in flags, "sector_ok": bool(sec in flags and sma_support._asof(flags[sec]["d"], dates[-1]))}
        for key, cfg in STRATS.items():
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
                st = setup_at(a, T, cfg["kind"])
                if st is not None and cfg.get("quality") and not a["c"][T] < QUALITY["price_max"]:
                    st = None                                                           # the combined book leaves out the stocks priced at the line or above
                if st is not None:
                    trig = float(st["trigger"]); stop = _stop(trig, st)
                    vbase = float(np.nanmean(a["v"][-20:])) if a["n"] >= 20 else float("nan")
                    out[key]["setups"].append({"min_volume": int(round(QUALITY["vol_min"] * vbase)) if cfg.get("quality") and vbase == vbase and vbase > 0 else None,"symbol": sym, "kind": st["kind"], **sec_info, "close": round(float(a["c"][T]), 2), "trigger": round(trig, 2), "stop": round(stop, 2),
                                               "risk_pct": round((trig - stop) / trig * 100, 2), "to_trigger_pct": round(float((trig / a["c"][T] - 1) * 100), 2),
                                               "vr": None if not (a["vavg"][T] == a["vavg"][T] and a["vavg"][T] > 0) else round(float(a["v"][T] / a["vavg"][T]), 2),
                                               "rs": None if a["rs"][T] != a["rs"][T] else int(round(float(a["rs"][T]) * 100))})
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
            "names": NAMES, "kinds": list(KINDS), "params": P, "cols": COLS, "out": OUT, "symbols": symbols, "fo": [s for s in symbols if s in fo],
            "sectors": {s: sectors.get(s) for s in symbols}, "order": list(STRATS), "strategies": out, "quality": QUALITY}

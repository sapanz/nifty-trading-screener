#!/usr/bin/env python3
"""Research only: daily candles WITH volume for the whole market-cap universe (every NSE stock above config.MCAP_MIN_CR, plus the F&O stocks).

Same universe as the dashboard build. Publishes one file, universe_daily.csv.gz (symbol,fo,ts,open,high,low,close,volume) to the temporary `research-data` branch.
Run through .github/workflows/research_universe.yml (Upstox TOTP login first; refuses market hours there).
"""
import json
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from signals import config, data, runtime, value_universe  # noqa: E402
from signals.calendar_utils import ist_today  # noqa: E402
from signals.publish import publish_directory  # noqa: E402
from signals.upstox_client import UpstoxClient  # noqa: E402

OUT = Path("research_out")
BRANCH = "research-data"


def main() -> None:
    runtime.setup_logging()
    years = int(os.environ.get("RU_YEARS", "6"))
    limit = int(os.environ.get("RU_SYMBOL_LIMIT", "0"))
    email, password = os.environ.get("SCREENER_EMAIL"), os.environ.get("SCREENER_PASSWORD")
    if not (email and password):
        raise SystemExit("SCREENER_EMAIL / SCREENER_PASSWORD are needed for the market-cap universe")
    client = UpstoxClient(runtime.get_env("UPSTOX_ACCESS_TOKEN"))
    fo = set(data.fetch_fo_eligible_symbols(client))
    big = value_universe.fetch_screen_symbols(email, password, config.MCAP_SCREEN_QUERY)
    if len(big) < config.MCAP_MIN_SYMBOLS:
        raise SystemExit(f"only {len(big)} symbols came back for the market-cap screen - the list looks cut short")
    symbols = sorted((big & set(client.fetch_instrument_map())) | fo)
    if limit:
        symbols = symbols[:limit]
    print(f"universe: {len(big)} screener symbols, {len(symbols)} to download ({len(fo & set(symbols))} F&O)")
    equity_map = data.build_instrument_map(client, symbols)
    frames = data._fetch_history(equity_map, fetch_one=lambda key: client.get_daily_history(key, years=years), throttle=client.throttle, label="daily")
    parts = []
    for sym, df in frames.items():
        d = df.reset_index().rename(columns={"timestamp": "ts", "index": "ts"})[["ts", "open", "high", "low", "close", "volume"]]
        d.insert(0, "fo", int(sym in fo))
        d.insert(0, "symbol", sym)
        parts.append(d)
    if not parts:
        raise SystemExit("no candles downloaded")
    out = pd.concat(parts, ignore_index=True)
    OUT.mkdir(exist_ok=True)
    out.to_csv(OUT / "universe_daily.csv.gz", index=False)
    (OUT / "meta_universe.json").write_text(json.dumps({"asof": ist_today().isoformat(), "years": years, "symbols": len(frames), "rows": len(out)}))
    print(f"universe_daily: {len(frames)} symbols, {len(out)} rows, {out['ts'].min()} to {out['ts'].max()}")
    token, repository = os.environ.get("GITHUB_TOKEN"), os.environ.get("GITHUB_REPOSITORY")
    if token and repository:
        publish_directory(str(OUT), repository, token, BRANCH, f"universe daily {ist_today().isoformat()}")
        print(f"published to {BRANCH}")


if __name__ == "__main__":
    main()

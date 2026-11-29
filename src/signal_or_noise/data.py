"""Download and cache public Binance perpetual-futures data (no API key needed).

Timestamp convention: every row is labelled with the time at which its values are KNOWN.
- funding_rate at t is the rate settled at t.
- close at t is the close of the 8h candle that ENDED at t (opened at t - 8h).
"""
from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import pandas as pd
import requests

FAPI = "https://fapi.binance.com"
RAW = Path(__file__).resolve().parents[2] / "data" / "raw"
START = "2021-01-01"
END = "2026-10-31"  # fixed and inclusive (whole UTC day), so results are reproducible
INTERVAL = pd.Timedelta("8h")

log = logging.getLogger(__name__)


def _to_ms(when: str | pd.Timestamp) -> int:
    t = pd.Timestamp(when)
    t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
    return int(t.timestamp() * 1000)


def _window(start: str, end: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    """First instant of `start` and the first instant AFTER the `end` day (UTC)."""
    return pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC") + pd.Timedelta("1D")


def _paginate(path: str, params: dict, start_ms: int, end_ms: int, next_start) -> list:
    """Request pages until the API returns nothing more."""
    rows = []
    while start_ms <= end_ms:
        r = requests.get(f"{FAPI}{path}", params={**params, "startTime": start_ms,
                                                  "endTime": end_ms}, timeout=30)
        r.raise_for_status()
        batch = r.json()
        if not batch:
            break
        rows.extend(batch)
        start_ms = next_start(batch[-1])
        time.sleep(0.2)  # be polite to the public API
    return rows


def round_to_hour(index: pd.DatetimeIndex,
                  tolerance: pd.Timedelta = pd.Timedelta("1s")) -> pd.DatetimeIndex:
    """Round timestamps to the nearest hour; fail loudly if any is further off than `tolerance`.

    Binance stamps funding events a few milliseconds after the hour.
    """
    rounded = index.round("h")
    too_far = abs(index - rounded) > tolerance
    if too_far.any():
        raise ValueError(f"{too_far.sum()} timestamp(s) more than {tolerance} from a whole hour, "
                         f"first: {index[too_far][0]}")
    if rounded.has_duplicates:
        raise ValueError("duplicate timestamps after rounding to the hour")
    return rounded


def parse_funding(rows: list) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    times = pd.DatetimeIndex(pd.to_datetime(df["fundingTime"], unit="ms", utc=True))
    out = pd.DataFrame({"funding_rate": df["fundingRate"].astype(float).to_numpy()},
                       index=round_to_hour(times).rename("time"))
    return out.sort_index()


def parse_klines(rows: list, now: pd.Timestamp) -> pd.DataFrame:
    """Candles labelled by CLOSE time. Candles that have not closed by `now` are dropped."""
    cols = ["open", "high", "low", "close", "volume"]
    df = pd.DataFrame([r[:6] for r in rows], columns=["open_time", *cols])
    close_time = pd.to_datetime(df["open_time"], unit="ms", utc=True) + INTERVAL
    df.index = pd.DatetimeIndex(close_time, name="time")
    return df.loc[df.index <= now, cols].astype(float).sort_index()


def fetch_funding_rates(symbol: str, start: str = START, end: str = END) -> pd.DataFrame:
    """Funding rate history (one row per funding event, normally every 8 hours)."""
    first, after = _window(start, end)
    rows = _paginate("/fapi/v1/fundingRate", {"symbol": symbol, "limit": 1000},
                     _to_ms(first), _to_ms(after) - 1, lambda last: last["fundingTime"] + 1)
    return parse_funding(rows)


def fetch_klines(symbol: str, start: str = START, end: str = END) -> pd.DataFrame:
    """Perpetual-futures 8h candles whose close time falls inside the window."""
    first, after = _window(start, end)
    # Request by OPEN time, one interval early, so the candle closing at `first` is included.
    rows = _paginate("/fapi/v1/klines", {"symbol": symbol, "interval": "8h", "limit": 1500},
                     _to_ms(first - INTERVAL), _to_ms(after - INTERVAL) - 1,
                     lambda last: last[0] + 1)
    df = parse_klines(rows, now=pd.Timestamp.now(tz="UTC"))
    return df[(df.index >= first) & (df.index < after)]


def join_funding_prices(funding: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """Inner join on time. Always logs how many rows on each side had no match."""
    joined = funding.join(prices[["close"]], how="inner")
    lost_funding, lost_prices = len(funding) - len(joined), len(prices) - len(joined)
    level = logging.WARNING if lost_funding or lost_prices else logging.INFO
    log.log(level, "join: %d matched; unmatched funding rows: %d; unmatched price rows: %d",
            len(joined), lost_funding, lost_prices)
    return joined


def cache_path(symbol: str, start: str, end: str) -> Path:
    return RAW / f"{symbol}_{start}_{end}.parquet"


def load_or_download(symbol: str = "BTCUSDT", start: str = START, end: str = END) -> pd.DataFrame:
    """Funding rates joined with the price known at the same time, cached as parquet."""
    path = cache_path(symbol, start, end)
    if path.exists():
        return pd.read_parquet(path)
    if _window(start, end)[1] > pd.Timestamp.now(tz="UTC"):
        # A cache for an unfinished period would be silently incomplete forever.
        raise ValueError(f"end date {end} is not over yet (UTC)")
    df = join_funding_prices(fetch_funding_rates(symbol, start, end),
                             fetch_klines(symbol, start, end))
    RAW.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--symbol", default="BTCUSDT")
    p.add_argument("--start", default=START)
    p.add_argument("--end", default=END, help="inclusive UTC date")
    a = p.parse_args()
    data = load_or_download(a.symbol, a.start, a.end)
    print(data.describe())
    print(f"{len(data)} rows from {data.index.min()} to {data.index.max()}")

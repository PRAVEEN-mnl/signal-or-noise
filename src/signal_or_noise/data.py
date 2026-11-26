"""Download and cache public Binance perpetual-futures data (no API key needed)."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
import requests

FAPI = "https://fapi.binance.com"
RAW = Path(__file__).resolve().parents[2] / "data" / "raw"


def _to_ms(date: str) -> int:
    return int(pd.Timestamp(date, tz="UTC").timestamp() * 1000)


def fetch_funding_rates(symbol: str, start: str, end: str | None = None) -> pd.DataFrame:
    """Funding rate history (one row per funding event, normally every 8 hours)."""
    start_ms, end_ms = _to_ms(start), _to_ms(end) if end else int(time.time() * 1000)
    rows = []
    while start_ms < end_ms:
        r = requests.get(f"{FAPI}/fapi/v1/fundingRate", params={
            "symbol": symbol, "startTime": start_ms, "endTime": end_ms, "limit": 1000}, timeout=30)
        r.raise_for_status()
        batch = r.json()
        if not batch:
            break
        rows.extend(batch)
        start_ms = batch[-1]["fundingTime"] + 1
        time.sleep(0.2)  # be polite to the public API
    df = pd.DataFrame(rows)
    df["time"] = pd.to_datetime(df["fundingTime"], unit="ms", utc=True)
    df["funding_rate"] = df["fundingRate"].astype(float)
    return df.set_index("time")[["funding_rate"]].sort_index()


def fetch_klines(symbol: str, start: str, end: str | None = None, interval: str = "8h") -> pd.DataFrame:
    """Perpetual-futures OHLCV candles."""
    start_ms, end_ms = _to_ms(start), _to_ms(end) if end else int(time.time() * 1000)
    rows = []
    while start_ms < end_ms:
        r = requests.get(f"{FAPI}/fapi/v1/klines", params={
            "symbol": symbol, "interval": interval, "startTime": start_ms,
            "endTime": end_ms, "limit": 1500}, timeout=30)
        r.raise_for_status()
        batch = r.json()
        if not batch:
            break
        rows.extend(batch)
        start_ms = batch[-1][0] + 1
        time.sleep(0.2)
    cols = ["open_time", "open", "high", "low", "close", "volume"]
    df = pd.DataFrame([b[:6] for b in rows], columns=cols)
    df["time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df[cols[1:]] = df[cols[1:]].astype(float)
    return df.set_index("time")[cols[1:]].sort_index()


def load_or_download(symbol: str, start: str, end: str | None = None) -> pd.DataFrame:
    """Return funding rates joined with 8h close prices, cached as parquet."""
    RAW.mkdir(parents=True, exist_ok=True)
    path = RAW / f"{symbol}_{start}_{end or 'now'}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    funding = fetch_funding_rates(symbol, start, end)
    prices = fetch_klines(symbol, start, end)[["close"]]
    df = funding.join(prices, how="inner")
    df.to_parquet(path)
    return df


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--symbol", default="BTCUSDT")
    p.add_argument("--start", default="2021-01-01")
    p.add_argument("--end", default=None)
    a = p.parse_args()
    data = load_or_download(a.symbol, a.start, a.end)
    print(data.describe())
    print(f"{len(data)} rows from {data.index.min()} to {data.index.max()}")

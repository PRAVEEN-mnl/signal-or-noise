"""Offline tests for the data cleaning steps (no network needed)."""
import logging

import pandas as pd
import pytest

from signal_or_noise import data as d


def _ms(text):
    return int(pd.Timestamp(text, tz="UTC").timestamp() * 1000)


def _candle(open_time, close):
    return [_ms(open_time), "1", "2", "0.5", str(close), "10"]


def test_funding_jitter_is_rounded_to_the_hour():
    rows = [{"fundingTime": _ms("2021-01-01 00:00") + 47, "fundingRate": "0.0001"},
            {"fundingTime": _ms("2021-01-01 08:00") - 3, "fundingRate": "-0.0002"}]
    out = d.parse_funding(rows)
    assert list(out.index) == list(pd.to_datetime(["2021-01-01 00:00", "2021-01-01 08:00"], utc=True))
    assert list(out["funding_rate"]) == [0.0001, -0.0002]


def test_funding_more_than_one_second_off_raises():
    rows = [{"fundingTime": _ms("2021-01-01 08:00") + 1001, "fundingRate": "0.0001"}]
    with pytest.raises(ValueError, match="from a whole hour"):
        d.parse_funding(rows)


def test_duplicate_after_rounding_raises():
    rows = [{"fundingTime": _ms("2021-01-01 08:00") + k, "fundingRate": "0.0001"} for k in (1, 2)]
    with pytest.raises(ValueError, match="duplicate"):
        d.parse_funding(rows)


def test_candles_are_labelled_by_close_time():
    out = d.parse_klines([_candle("2021-01-01 00:00", 100)], now=pd.Timestamp("2021-02-01", tz="UTC"))
    # the candle opening at 00:00 is only known at 08:00
    assert out.index[0] == pd.Timestamp("2021-01-01 08:00", tz="UTC")
    assert out["close"].iloc[0] == 100


def test_unfinished_candle_is_dropped():
    rows = [_candle("2021-01-01 00:00", 100), _candle("2021-01-01 08:00", 101)]
    out = d.parse_klines(rows, now=pd.Timestamp("2021-01-01 13:00", tz="UTC"))
    assert list(out["close"]) == [100]


def test_join_logs_unmatched_rows(caplog):
    idx = pd.date_range("2021-01-01", periods=3, freq="8h", tz="UTC")
    funding = pd.DataFrame({"funding_rate": [1e-4] * 3}, index=idx)
    prices = pd.DataFrame({"close": [1.0, 2.0]}, index=idx[:2])
    with caplog.at_level(logging.INFO):
        out = d.join_funding_prices(funding, prices)
    assert len(out) == 2
    assert "unmatched funding rows: 1; unmatched price rows: 0" in caplog.text


def test_cache_name_contains_end_date():
    assert d.cache_path("BTCUSDT", d.START, d.END).name == "BTCUSDT_2021-01-01_2026-10-31.parquet"


def test_unfinished_period_is_not_cached():
    with pytest.raises(ValueError, match="not over yet"):
        d.load_or_download("BTCUSDT", "2021-01-01", "2999-01-01")

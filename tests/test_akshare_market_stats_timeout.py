# -*- coding: utf-8 -*-
"""Regression tests for AkShare market statistics timeout handling.

Eastmoney spot (stock_zh_a_spot_em) was removed on 2026-12-14; market
stats now come from Sina (stock_zh_a_spot) only, with no fallback.
"""

import sys
from types import SimpleNamespace

import pandas as pd


from data_provider.akshare_fetcher import AkshareFetcher


def _market_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "代码": ["600000", "000001"],
            "名称": ["浦发银行", "平安银行"],
            "最新价": [11.0, 9.0],
            "昨收": [10.0, 10.0],
            "成交额": [100_000_000, 200_000_000],
        }
    )


def _install(monkeypatch, fake_call):
    sina_api = object()
    monkeypatch.setitem(
        sys.modules,
        "akshare",
        SimpleNamespace(stock_zh_a_spot=sina_api),
    )
    monkeypatch.setattr(
        "data_provider.akshare_fetcher._akshare_call_with_timeout",
        fake_call,
    )
    return sina_api


def test_market_stats_sina_call_uses_timeout_wrapper(monkeypatch) -> None:
    calls = []

    def fake_call(func, *args, timeout=None, call_name="", **kwargs):
        calls.append((func, timeout, call_name))
        return _market_frame()

    sina_api = _install(monkeypatch, fake_call)
    fetcher = AkshareFetcher(sleep_min=0, sleep_max=0)
    fetcher._market_stats_call_timeout = 7

    stats = fetcher.get_market_stats()

    assert calls == [(sina_api, 7, "ak.stock_zh_a_spot")]
    assert stats == {
        "up_count": 1,
        "down_count": 1,
        "flat_count": 0,
        "limit_up_count": 1,
        "limit_down_count": 1,
        "total_amount": 3.0,
    }


def test_market_stats_returns_none_after_sina_timeout(monkeypatch) -> None:
    calls = []

    def fake_call(func, *args, timeout=None, call_name="", **kwargs):
        calls.append((func, timeout, call_name))
        raise TimeoutError(f"{call_name} timeout")

    sina_api = _install(monkeypatch, fake_call)
    fetcher = AkshareFetcher(sleep_min=0, sleep_max=0)
    fetcher._market_stats_call_timeout = 5

    assert fetcher.get_market_stats() is None
    # No Eastmoney fallback anymore: exactly one Sina attempt.
    assert calls == [(sina_api, 5, "ak.stock_zh_a_spot")]


def test_market_stats_returns_none_on_empty_sina_frame(monkeypatch) -> None:
    def fake_call(func, *args, timeout=None, call_name="", **kwargs):
        return pd.DataFrame()

    _install(monkeypatch, fake_call)
    fetcher = AkshareFetcher(sleep_min=0, sleep_max=0)

    assert fetcher.get_market_stats() is None

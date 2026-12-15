# -*- coding: utf-8 -*-
"""
Regression tests for HK realtime quotes after Eastmoney removal.

stock_hk_spot_em was removed on 2026-12-14; HK realtime now goes
straight to Sina stock_hk_spot, with no EM cache in between.

Covers: data_provider/akshare_fetcher.py _get_hk_realtime_quote
"""

import sys
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock, patch

import pandas as pd

try:
    import json_repair  # noqa: F401
except ImportError:
    if "json_repair" not in sys.modules:
        sys.modules["json_repair"] = MagicMock()

from data_provider import akshare_fetcher as akshare_fetcher_module
from data_provider.akshare_fetcher import AkshareFetcher


class _DummyCircuitBreaker:
    def __init__(self):
        self.failures = []
        self.successes = []

    def is_available(self, source: str) -> bool:
        return True

    def record_success(self, source: str) -> None:
        self.successes.append(source)

    def record_failure(self, source: str, error=None) -> None:
        self.failures.append((source, error))


def _make_spot_df():
    """Simulate stock_hk_spot() return value (sina source)."""
    return pd.DataFrame([{
        '代码': '00700',
        '名称': '腾讯控股',
        '最新价': 368.0,
        '涨跌额': 3.5,
        '涨跌幅': 0.96,
        '买入': 367.8,
        '卖出': 368.2,
        '昨收': 364.5,
        '今开': 365.0,
        '最高': 370.0,
        '最低': 364.0,
        '成交量': 9800,
        '成交额': 3606400.0,
    }])


class TestHKRealtimeFallback(unittest.TestCase):
    """港股实时直接走新浪 stock_hk_spot，东财接口不再被调用。"""

    def setUp(self):
        self.fetcher = AkshareFetcher()
        akshare_fetcher_module._hk_realtime_cache.update({
            "data": None,
            "timestamp": 0,
            "ttl": 1200,
            "failure_ttl": 30,
            "last_result": None,
        })
        # Bypass rate limiting
        self.fetcher._enforce_rate_limit = lambda: None
        self.fetcher._set_random_user_agent = lambda: None

    @patch("data_provider.akshare_fetcher.get_realtime_circuit_breaker")
    def test_sina_success_returns_quote_with_name(self, mock_cb):
        """新浪 stock_hk_spot 成功时返回含名称的 quote，东财不被调用。"""
        mock_cb.return_value = _DummyCircuitBreaker()
        ak_mock = MagicMock()
        ak_mock.stock_hk_spot.return_value = _make_spot_df()

        with patch.dict(sys.modules, {"akshare": ak_mock}):
            quote = self.fetcher._get_hk_realtime_quote("HK00700")

        self.assertIsNotNone(quote)
        self.assertEqual(quote.name, "腾讯控股")
        self.assertAlmostEqual(quote.price, 368.0)
        ak_mock.stock_hk_spot_em.assert_not_called()

    @patch("data_provider.akshare_fetcher.get_realtime_circuit_breaker")
    def test_repeated_lookup_refetches_sina_without_em_cache(self, mock_cb):
        """东财热缓存已移除：重复查询每次都走新浪接口。"""
        mock_cb.return_value = _DummyCircuitBreaker()
        ak_mock = MagicMock()
        ak_mock.stock_hk_spot.return_value = _make_spot_df()
        self.fetcher._set_random_user_agent = MagicMock()
        self.fetcher._enforce_rate_limit = MagicMock()

        with patch.dict(sys.modules, {"akshare": ak_mock}):
            first_quote = self.fetcher._get_hk_realtime_quote("HK00700")
            cached_quote = self.fetcher._get_hk_realtime_quote("HK00700")

        self.assertIsNotNone(first_quote)
        self.assertIsNotNone(cached_quote)
        self.assertEqual(ak_mock.stock_hk_spot.call_count, 2)
        ak_mock.stock_hk_spot_em.assert_not_called()
        self.assertEqual(self.fetcher._set_random_user_agent.call_count, 2)
        self.assertEqual(self.fetcher._enforce_rate_limit.call_count, 2)

    @patch("data_provider.akshare_fetcher.get_realtime_circuit_breaker")
    def test_parallel_cold_lookups_each_fetch_sina(self, mock_cb):
        """并发冷查询各自走新浪接口，东财全市场接口不再被调用。"""
        mock_cb.return_value = _DummyCircuitBreaker()
        codes = ["00700", "09988", "03690", "01810"]
        sina_df = pd.concat(
            [_make_spot_df().assign(代码=code) for code in codes],
            ignore_index=True,
        )
        ak_mock = MagicMock()

        def delayed_sina_response():
            time.sleep(0.05)
            return sina_df

        ak_mock.stock_hk_spot.side_effect = delayed_sina_response
        start = threading.Barrier(len(codes))

        def fetch(code: str):
            fetcher = AkshareFetcher()
            fetcher._set_random_user_agent = lambda: None
            fetcher._enforce_rate_limit = lambda: None
            start.wait(timeout=2)
            return fetcher._get_hk_realtime_quote(f"HK{code}")

        with patch.dict(sys.modules, {"akshare": ak_mock}):
            with ThreadPoolExecutor(max_workers=len(codes)) as executor:
                quotes = list(executor.map(fetch, codes))

        self.assertTrue(all(quote is not None for quote in quotes))
        ak_mock.stock_hk_spot_em.assert_not_called()
        self.assertEqual(ak_mock.stock_hk_spot.call_count, len(codes))

    @patch("data_provider.akshare_fetcher.get_realtime_circuit_breaker")
    def test_sina_failure_returns_none_without_em(self, mock_cb):
        """新浪失败时返回 None，且不回退东财接口。"""
        mock_cb.return_value = _DummyCircuitBreaker()
        ak_mock = MagicMock()
        ak_mock.stock_hk_spot.side_effect = Exception("新浪接口异常")

        with patch.dict(sys.modules, {"akshare": ak_mock}):
            quote = self.fetcher._get_hk_realtime_quote("HK00700")

        self.assertIsNone(quote)
        ak_mock.stock_hk_spot.assert_called_once()
        ak_mock.stock_hk_spot_em.assert_not_called()

    @patch("data_provider.akshare_fetcher.get_realtime_circuit_breaker")
    def test_parallel_lookups_do_not_use_em_negative_cache(self, mock_cb):
        """并发查询不写东财负缓存，各自走新浪。"""
        mock_cb.return_value = _DummyCircuitBreaker()
        codes = ["00700", "09988", "03690", "01810"]
        ak_mock = MagicMock()
        ak_mock.stock_hk_spot.return_value = pd.concat(
            [_make_spot_df().assign(代码=code) for code in codes],
            ignore_index=True,
        )
        start = threading.Barrier(len(codes))

        def fetch(code: str):
            fetcher = AkshareFetcher()
            fetcher._set_random_user_agent = lambda: None
            fetcher._enforce_rate_limit = lambda: None
            start.wait(timeout=2)
            return fetcher._get_hk_realtime_quote(f"HK{code}")

        with patch.dict(sys.modules, {"akshare": ak_mock}):
            with ThreadPoolExecutor(max_workers=len(codes)) as executor:
                quotes = list(executor.map(fetch, codes))

        self.assertTrue(all(quote is not None for quote in quotes))
        ak_mock.stock_hk_spot_em.assert_not_called()
        self.assertEqual(ak_mock.stock_hk_spot.call_count, len(codes))
        self.assertIsNone(akshare_fetcher_module._hk_realtime_cache["last_result"])

    @patch("data_provider.akshare_fetcher.get_realtime_circuit_breaker")
    def test_both_fail_returns_none(self, mock_cb):
        """新浪失败时返回 None，不抛异常。"""
        mock_cb.return_value = _DummyCircuitBreaker()
        ak_mock = MagicMock()
        ak_mock.stock_hk_spot_em.side_effect = Exception("东方财富接口超时")
        ak_mock.stock_hk_spot.side_effect = Exception("新浪接口超时")

        with patch.dict(sys.modules, {"akshare": ak_mock}):
            quote = self.fetcher._get_hk_realtime_quote("HK00700")

        self.assertIsNone(quote)

    @patch("data_provider.akshare_fetcher.get_realtime_circuit_breaker")
    def test_sina_returns_empty_df_returns_none(self, mock_cb):
        """新浪返回空 DataFrame 时返回 None，不写东财缓存。"""
        mock_cb.return_value = _DummyCircuitBreaker()
        ak_mock = MagicMock()
        ak_mock.stock_hk_spot.return_value = pd.DataFrame(columns=['代码', '名称', '最新价'])

        with patch.dict(sys.modules, {"akshare": ak_mock}):
            quote = self.fetcher._get_hk_realtime_quote("HK00700")

        self.assertIsNone(quote)
        self.assertIsNone(akshare_fetcher_module._hk_realtime_cache["data"])
        ak_mock.stock_hk_spot_em.assert_not_called()

    @patch("data_provider.akshare_fetcher.get_realtime_circuit_breaker")
    def test_sina_missing_code_column_returns_none(self, mock_cb):
        """新浪结构异常时返回 None 并记录熔断失败，不污染缓存。"""
        cb = _DummyCircuitBreaker()
        mock_cb.return_value = cb
        ak_mock = MagicMock()
        ak_mock.stock_hk_spot.return_value = pd.DataFrame([{
            "名称": "腾讯控股",
            "最新价": 370.0,
        }])

        with patch.dict(sys.modules, {"akshare": ak_mock}):
            quote = self.fetcher._get_hk_realtime_quote("HK00700")

        self.assertIsNone(quote)
        ak_mock.stock_hk_spot.assert_called_once()
        ak_mock.stock_hk_spot_em.assert_not_called()
        self.assertIsNone(akshare_fetcher_module._hk_realtime_cache["data"])
        self.assertTrue(any(source == "akshare_hk_sina" for source, _ in cb.failures))

    @patch("data_provider.akshare_fetcher.get_realtime_circuit_breaker")
    def test_malformed_hot_cache_falls_back_without_refetching_em(self, mock_cb):
        """缓存解析失败时应跳过昂贵的主接口重拉，并使用备用接口。"""
        mock_cb.return_value = _DummyCircuitBreaker()
        akshare_fetcher_module._hk_realtime_cache.update({
            "data": pd.DataFrame([{"名称": "腾讯控股"}]),
            "timestamp": akshare_fetcher_module.time.time(),
        })
        ak_mock = MagicMock()
        ak_mock.stock_hk_spot.return_value = _make_spot_df()
        self.fetcher._set_random_user_agent = MagicMock()
        self.fetcher._enforce_rate_limit = MagicMock()

        with patch.dict(sys.modules, {"akshare": ak_mock}):
            quote = self.fetcher._get_hk_realtime_quote("HK00700")

        self.assertIsNotNone(quote)
        self.assertAlmostEqual(quote.price, 368.0)
        ak_mock.stock_hk_spot_em.assert_not_called()
        ak_mock.stock_hk_spot.assert_called_once()
        self.fetcher._set_random_user_agent.assert_called_once()
        self.fetcher._enforce_rate_limit.assert_called_once()

    @patch("data_provider.akshare_fetcher.get_realtime_circuit_breaker")
    def test_circuit_breaker_open_returns_none(self, mock_cb):
        """熔断状态下直接返回 None。"""
        cb = _DummyCircuitBreaker()
        cb.is_available = lambda source: False
        mock_cb.return_value = cb
        ak_mock = MagicMock()

        with patch.dict(sys.modules, {"akshare": ak_mock}):
            quote = self.fetcher._get_hk_realtime_quote("HK00700")

        self.assertIsNone(quote)
        ak_mock.stock_hk_spot_em.assert_not_called()


if __name__ == "__main__":
    unittest.main()

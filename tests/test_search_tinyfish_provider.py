# -*- coding: utf-8 -*-
"""Tests for TinyFish search provider (mocked HTTP)."""

import sys
import unittest
from unittest.mock import MagicMock, patch

if "newspaper" not in sys.modules:
    mock_np = MagicMock()
    mock_np.Article = MagicMock()
    mock_np.Config = MagicMock()
    sys.modules["newspaper"] = mock_np

from src.search_service import SearchService, TinyFishSearchProvider


def _fake_response(status=200, payload=None):
    resp = MagicMock()
    resp.status_code = status
    resp.headers = {"content-type": "application/json"}
    resp.json.return_value = payload or {}
    resp.text = ""
    return resp


class TestTinyFishSearchProvider(unittest.TestCase):
    def test_search_maps_results_and_uses_x_api_key(self) -> None:
        provider = TinyFishSearchProvider(["dummy_key"])
        payload = {
            "results": [
                {
                    "title": "康方生物依沃西更新",
                    "url": "https://www.akesobio.com/news/1",
                    "site_name": "akesobio.com",
                    "date": "2026-12-20",
                    "snippet": "最新消息 " * 60,
                }
            ],
            "total_results": 1,
        }
        with patch("src.search_service.requests.get", return_value=_fake_response(200, payload)) as mock_get:
            resp = provider.search("康方生物 依沃西", max_results=5, days=7)

        self.assertTrue(resp.success)
        self.assertEqual(resp.provider, "TinyFish")
        self.assertEqual(len(resp.results), 1)
        self.assertEqual(resp.results[0].source, "akesobio.com")
        self.assertEqual(resp.results[0].published_date, "2026-12-20")
        self.assertLessEqual(len(resp.results[0].snippet), 500)

        args, kwargs = mock_get.call_args
        self.assertEqual(args[0], "https://api.search.tinyfish.ai")
        self.assertEqual(kwargs["headers"]["X-API-Key"], "dummy_key")
        self.assertEqual(kwargs["params"]["query"], "康方生物 依沃西")
        self.assertEqual(kwargs["params"]["language"], "zh")
        self.assertIn("after_date", kwargs["params"])
        self.assertEqual(kwargs["timeout"], 30)

    def test_http_error_returns_failure(self) -> None:
        provider = TinyFishSearchProvider(["dummy_key"])
        with patch(
            "src.search_service.requests.get",
            return_value=_fake_response(429, {"error": {"message": "rate limited"}}),
        ):
            resp = provider.search("RKLB news", max_results=3)
        self.assertFalse(resp.success)
        self.assertIn("rate limited", resp.error_message)

    def test_service_registers_tinyfish_before_serpapi(self) -> None:
        service = SearchService(
            bocha_keys=["bo"], exa_keys=["e"], tavily_keys=["t"],
            brave_keys=["b"], tinyfish_keys=["tf"], serpapi_keys=["s"],
        )
        names = [p.name for p in service._providers]
        self.assertEqual(names, ["Bocha", "Exa", "Tavily", "Brave", "TinyFish", "SerpAPI"])


if __name__ == "__main__":
    unittest.main()

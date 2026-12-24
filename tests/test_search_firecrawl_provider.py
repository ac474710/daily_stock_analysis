# -*- coding: utf-8 -*-
"""Tests for Firecrawl search provider (mocked HTTP)."""

import sys
import unittest
from unittest.mock import MagicMock, patch

if "newspaper" not in sys.modules:
    mock_np = MagicMock()
    mock_np.Article = MagicMock()
    mock_np.Config = MagicMock()
    sys.modules["newspaper"] = mock_np

from src.search_service import FirecrawlSearchProvider, SearchService


def _fake_response(status=200, payload=None):
    resp = MagicMock()
    resp.status_code = status
    resp.headers = {"content-type": "application/json"}
    resp.json.return_value = payload or {}
    resp.text = ""
    return resp


class TestFirecrawlSearchProvider(unittest.TestCase):
    def test_search_maps_results_and_caps_limit(self) -> None:
        provider = FirecrawlSearchProvider(["dummy_key"])
        payload = {
            "success": True,
            "creditsUsed": 2,
            "data": {
                "web": [
                    {
                        "title": "康方生物依沃西更新",
                        "url": "https://www.akesobio.com/news/1",
                        "description": "最新消息 " * 60,
                        "date": "2026-12-20T08:00:00Z",
                    }
                ]
            },
        }
        with patch("src.search_service.requests.post", return_value=_fake_response(200, payload)) as mock_post:
            resp = provider.search("康方生物 依沃西", max_results=20, days=7)

        self.assertTrue(resp.success)
        self.assertEqual(resp.provider, "Firecrawl")
        self.assertEqual(len(resp.results), 1)
        self.assertEqual(resp.results[0].source, "akesobio.com")
        self.assertEqual(resp.results[0].published_date, "2026-12-20")
        self.assertLessEqual(len(resp.results[0].snippet), 500)

        args, kwargs = mock_post.call_args
        self.assertEqual(args[0], "https://api.firecrawl.dev/v2/search")
        self.assertEqual(kwargs["headers"]["Authorization"], "Bearer dummy_key")
        self.assertEqual(kwargs["json"]["query"], "康方生物 依沃西")
        self.assertEqual(kwargs["json"]["limit"], 10)
        self.assertEqual(kwargs["timeout"], 30)

    def test_http_error_returns_failure(self) -> None:
        provider = FirecrawlSearchProvider(["dummy_key"])
        with patch(
            "src.search_service.requests.post",
            return_value=_fake_response(402, {"error": "insufficient credits"}),
        ):
            resp = provider.search("RKLB news", max_results=3)
        self.assertFalse(resp.success)
        self.assertIn("insufficient credits", resp.error_message)

    def test_service_registers_firecrawl_after_serpapi_before_minimax(self) -> None:
        service = SearchService(
            bocha_keys=["bo"], exa_keys=["e"], tavily_keys=["t"],
            brave_keys=["b"], keenable_keys=["k"], tinyfish_keys=["tf"],
            serpapi_keys=["s"], firecrawl_keys=["fc"], minimax_keys=["mm"],
        )
        names = [p.name for p in service._providers]
        self.assertEqual(
            names,
            ["Bocha", "Exa", "Tavily", "Brave", "Keenable", "TinyFish",
             "SerpAPI", "Firecrawl", "MiniMax"],
        )


if __name__ == "__main__":
    unittest.main()

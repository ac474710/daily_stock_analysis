# -*- coding: utf-8 -*-
"""Tests for Exa search provider (mocked HTTP)."""

import sys
import unittest
from unittest.mock import MagicMock, patch

if "newspaper" not in sys.modules:
    mock_np = MagicMock()
    mock_np.Article = MagicMock()
    mock_np.Config = MagicMock()
    sys.modules["newspaper"] = mock_np

from src.search_service import ExaSearchProvider, SearchService


def _fake_response(status=200, payload=None):
    resp = MagicMock()
    resp.status_code = status
    resp.headers = {"content-type": "application/json"}
    resp.json.return_value = payload or {}
    resp.text = ""
    return resp


class TestExaSearchProvider(unittest.TestCase):
    def test_search_maps_results_and_uses_lite(self) -> None:
        provider = ExaSearchProvider(["dummy_key"])
        payload = {
            "results": [
                {
                    "title": "Akeso ivonescimab update",
                    "url": "https://www.akesobio.com/news/1",
                    "publishedDate": "2026-12-20T09:30:00.000Z",
                    "text": "Fresh coverage " * 60,
                }
            ],
            "costDollars": {"total": 0.004},
        }
        with patch("src.search_service.requests.post", return_value=_fake_response(200, payload)) as mock_post:
            resp = provider.search("康方生物 依沃西", max_results=5, days=7)

        self.assertTrue(resp.success)
        self.assertEqual(resp.provider, "Exa")
        self.assertEqual(len(resp.results), 1)
        self.assertEqual(resp.results[0].title, "Akeso ivonescimab update")
        self.assertEqual(resp.results[0].source, "akesobio.com")
        self.assertEqual(resp.results[0].published_date, "2026-12-20")
        self.assertLessEqual(len(resp.results[0].snippet), 500)

        args, kwargs = mock_post.call_args
        self.assertEqual(args[0], "https://api.exa.ai/search")
        self.assertEqual(kwargs["headers"]["x-api-key"], "dummy_key")
        self.assertEqual(kwargs["json"]["type"], "lite")
        self.assertEqual(kwargs["json"]["numResults"], 5)
        self.assertIn("startPublishedDate", kwargs["json"])

    def test_http_error_returns_failure(self) -> None:
        provider = ExaSearchProvider(["dummy_key"])
        with patch(
            "src.search_service.requests.post",
            return_value=_fake_response(401, {"error": "invalid api key"}),
        ):
            resp = provider.search("RKLB news", max_results=3)
        self.assertFalse(resp.success)
        self.assertIn("invalid api key", resp.error_message)

    def test_service_registers_exa_after_bocha(self) -> None:
        service = SearchService(bocha_keys=["bo"], brave_keys=["b"], exa_keys=["e"], serpapi_keys=["s"])
        names = [p.name for p in service._providers]
        self.assertEqual(names, ["Bocha", "Exa", "Brave", "SerpAPI"])


if __name__ == "__main__":
    unittest.main()

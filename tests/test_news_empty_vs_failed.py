# -*- coding: utf-8 -*-
"""Empty news search vs failed search distinction (upstream 19c6ae8)."""

from src.agent.news_evidence import NewsEvidenceAccumulator
from src.search_service import SearchResponse


def test_zero_hit_search_is_empty_not_failed():
    acc = NewsEvidenceAccumulator()
    acc.record(0)
    assert acc.empty_search_limitation([]) == "news: empty"


def test_failed_search_is_fetch_failed():
    acc = NewsEvidenceAccumulator()
    acc.record(0, failed=True)
    assert acc.empty_search_limitation([]) == "news: fetch_failed"


def test_timeout_tool_call_is_timeout():
    acc = NewsEvidenceAccumulator()
    acc.record(0)
    log = [{"tool": "search_stock_news", "timeout": True}]
    assert acc.empty_search_limitation(log) == "news: timeout"


def test_no_search_no_limitation_and_hits_no_limitation():
    acc = NewsEvidenceAccumulator()
    assert acc.empty_search_limitation([]) is None
    acc.record(3)
    assert acc.empty_search_limitation([]) is None


def test_to_context_distinguishes_failure_from_empty():
    failed = SearchResponse(query="q", results=[], provider="p", success=False)
    empty = SearchResponse(query="q", results=[], provider="p", success=True)
    assert "搜索失败" in failed.to_context()
    assert "未找到相关结果" in empty.to_context()

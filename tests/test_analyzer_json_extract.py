# -*- coding: utf-8 -*-
"""JSON extraction tolerance for reasoning-style models (e.g. DeepSeek
via Inferaft), which may wrap the JSON fence with preamble/postamble
text or return truncated JSON."""
import unittest

from src.analyzer import GeminiAnalyzer


def _extract(text):
    analyzer = GeminiAnalyzer.__new__(GeminiAnalyzer)
    return analyzer._extract_analysis_json_object(text)


class TestExtractAnalysisJsonObject(unittest.TestCase):
    def test_pure_json(self):
        _s, data = _extract('{"sentiment_score": 60, "dashboard": {}}')
        self.assertEqual(data["sentiment_score"], 60)

    def test_fenced_json(self):
        _s, data = _extract('```json\n{"sentiment_score": 60, "dashboard": {}}\n```')
        self.assertEqual(data["sentiment_score"], 60)

    def test_preamble_and_postamble_around_fence(self):
        text = '好的，以下是分析：\n```json\n{"sentiment_score": 60, "dashboard": {}}\n```\n以上供参考'
        _s, data = _extract(text)
        self.assertEqual(data["sentiment_score"], 60)

    def test_embedded_object_with_preamble(self):
        text = '分析如下 {"sentiment_score": 60, "dashboard": {}} 完毕'
        _s, data = _extract(text)
        self.assertEqual(data["sentiment_score"], 60)

    def test_truncated_json_repaired(self):
        text = '{"sentiment_score": 60, "analysis_summary": "摘要", "dashboard": {"core_conclusion": {"one_sentence": "观望"'
        _s, data = _extract(text)
        self.assertEqual(data["sentiment_score"], 60)

    def test_empty_raises(self):
        with self.assertRaises(ValueError):
            _extract("   ")


if __name__ == "__main__":
    unittest.main()

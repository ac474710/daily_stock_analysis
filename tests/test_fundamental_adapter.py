# -*- coding: utf-8 -*-
"""
Tests for fundamental adapter helpers.
"""

import os
import sys
import unittest
from datetime import datetime, timedelta
from unittest.mock import patch

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from data_provider.fundamental_adapter import (
    AkshareFundamentalAdapter,
    _build_dividend_payload,
    _extract_latest_row,
    _parse_dividend_plan_to_per_share,
    _sina_report_latest_value,
)


class TestFundamentalAdapter(unittest.TestCase):
    def test_parse_dividend_plan_to_per_share_supports_cn_patterns(self) -> None:
        self.assertAlmostEqual(_parse_dividend_plan_to_per_share("10派3元(含税)"), 0.3, places=6)
        self.assertAlmostEqual(_parse_dividend_plan_to_per_share("每10股派发2.5元"), 0.25, places=6)
        self.assertAlmostEqual(_parse_dividend_plan_to_per_share("每股派0.8元"), 0.8, places=6)
        self.assertIsNone(_parse_dividend_plan_to_per_share("仅送股，不现金分红"))

    def test_extract_latest_row_returns_none_when_code_mismatch(self) -> None:
        df = pd.DataFrame(
            {
                "股票代码": ["600000", "000001"],
                "值": [1, 2],
            }
        )
        row = _extract_latest_row(df, "600519")
        self.assertIsNone(row)

    def test_extract_latest_row_fallback_when_no_code_column(self) -> None:
        df = pd.DataFrame({"值": [1, 2]})
        row = _extract_latest_row(df, "600519")
        self.assertIsNotNone(row)
        self.assertEqual(row["值"], 1)

    def test_dragon_tiger_no_match_with_code_column_is_ok(self) -> None:
        adapter = AkshareFundamentalAdapter()
        df = pd.DataFrame(
            {
                "股票代码": ["600000"],
                "日期": ["2026-01-01"],
            }
        )
        with patch.object(adapter, "_call_df_candidates", return_value=(df, "stock_lhb_stock_statistic_em", [])):
            result = adapter.get_dragon_tiger_flag("600519")
        self.assertEqual(result["status"], "ok")
        self.assertFalse(result["is_on_list"])
        self.assertEqual(result["recent_count"], 0)

    def test_dragon_tiger_match_is_ok(self) -> None:
        adapter = AkshareFundamentalAdapter()
        today = pd.Timestamp.now().strftime("%Y-%m-%d")
        df = pd.DataFrame(
            {
                "股票代码": ["600519"],
                "日期": [today],
            }
        )
        with patch.object(adapter, "_call_df_candidates", return_value=(df, "stock_lhb_stock_statistic_em", [])):
            result = adapter.get_dragon_tiger_flag("600519")
        self.assertEqual(result["status"], "ok")
        self.assertTrue(result["is_on_list"])
        self.assertGreaterEqual(result["recent_count"], 1)

    def test_fundamental_bundle_includes_financial_report_and_dividend_payload(self) -> None:
        adapter = AkshareFundamentalAdapter()
        now = datetime.now()
        within_ttm = (now - timedelta(days=30)).strftime("%Y-%m-%d")
        future_day = (now + timedelta(days=10)).strftime("%Y-%m-%d")
        old_day = (now - timedelta(days=500)).strftime("%Y-%m-%d")
        fin_df = pd.DataFrame(
            {
                "股票代码": ["600519"],
                "报告期": [within_ttm],
                "营业总收入": [1000.0],
                "归母净利润": [300.0],
                "经营活动产生的现金流量净额": [500.0],
                "净资产收益率": [18.2],
                "营业收入同比": [12.0],
                "净利润同比": [9.5],
            }
        )
        forecast_df = pd.DataFrame({"股票代码": ["600519"], "业绩变动": ["预增"]})
        quick_df = pd.DataFrame({"股票代码": ["600519"], "净利润-净利润": [300.0]})
        dividend_df = pd.DataFrame(
            {
                "股票代码": ["600519", "600519", "600519", "600519"],
                "除息日": [within_ttm, within_ttm, future_day, old_day],
                "分配方案": ["10派3元(含税)", "10派3元(含税)", "10派5元", "10派1元"],
            }
        )

        def fake_candidates(candidates, stock_code=None, candidate_timeout_seconds=None):
            name = candidates[0][0]
            return {
                "stock_financial_abstract": (fin_df, name, []),
                "stock_yjyg_em": (forecast_df, name, []),
                "stock_yjkb_em": (quick_df, name, []),
            }.get(name, (dividend_df, "stock_fhps_detail_em", [])
                  if name == "stock_history_dividend_detail"
                  else (None, None, []))

        with patch.object(
            adapter, "_call_df_candidates", side_effect=fake_candidates
        ):
            result = adapter.get_fundamental_bundle("600519")

        financial_report = result["earnings"].get("financial_report", {})
        self.assertEqual(financial_report.get("report_date"), within_ttm)
        self.assertEqual(financial_report.get("revenue"), 1000.0)
        self.assertEqual(financial_report.get("net_profit_parent"), 300.0)
        self.assertEqual(financial_report.get("operating_cash_flow"), 500.0)
        self.assertEqual(financial_report.get("roe"), 18.2)

        dividend_payload = result["earnings"].get("dividend", {})
        events = dividend_payload.get("events", [])
        self.assertEqual(len(events), 2)  # duplicate + future day filtered
        self.assertEqual(dividend_payload.get("ttm_event_count"), 1)
        self.assertAlmostEqual(dividend_payload.get("ttm_cash_dividend_per_share"), 0.3, places=6)

    def test_core_sections_skip_optional_market_wide_blocks(self) -> None:
        """Core fetch must not call forecast/institution (market-wide EM paging).

        Regression: 2026-12-15 000568 financial summary vanished because the
        optional blocks blew the stage budget and the all-or-nothing timeout
        discarded the already-fetched financial report.
        """
        adapter = AkshareFundamentalAdapter()
        fin_df = pd.DataFrame({
            "股票代码": ["000568"], "报告期": ["2026-09-30"],
            "营业总收入": [1000.0], "归母净利润": [300.0],
            "经营活动产生的现金流量净额": [500.0], "净资产收益率": [18.2],
        })
        calls = []

        def fake_candidates(candidates, stock_code=None, candidate_timeout_seconds=None):
            calls.append([name for name, _ in candidates])
            if any("financial" in name for name, _ in candidates):
                return fin_df, "stock_financial_abstract", []
            return None, None, []

        with patch.object(adapter, "_call_df_candidates", side_effect=fake_candidates):
            result = adapter.get_fundamental_bundle(
                "000568", sections={"financial", "dividend"},
            )
        self.assertEqual(result["earnings"]["financial_report"]["revenue"], 1000.0)
        flat = [name for group in calls for name in group]
        self.assertNotIn("stock_yjyg_em", flat)
        self.assertNotIn("stock_yjkb_em", flat)
        self.assertNotIn("stock_institute_hold", flat)
        self.assertNotIn("stock_gdfx_top_10_em", flat)
        # Dividend: Sina/CNInfo before Eastmoney.
        self.assertLess(
            flat.index("stock_history_dividend_detail"),
            flat.index("stock_fhps_detail_em"),
        )

    def test_core_sections_empty_financial_is_not_supported(self) -> None:
        adapter = AkshareFundamentalAdapter()
        with patch.object(adapter, "_call_df_candidates", return_value=(None, None, ["x:Timeout"])):
            result = adapter.get_fundamental_bundle(
                "000568", sections={"financial", "dividend"},
            )
        self.assertEqual(result["status"], "not_supported")
        self.assertNotIn("financial_report", result["earnings"])


    def test_build_dividend_payload_returns_empty_when_code_not_matched(self) -> None:
        now = datetime.now().strftime("%Y-%m-%d")
        df = pd.DataFrame(
            {
                "股票代码": ["000001"],
                "除息日": [now],
                "分配方案": ["10派3元(含税)"],
            }
        )

        payload = _build_dividend_payload(df, stock_code="600519")
        self.assertEqual(payload, {})

    def test_build_dividend_payload_skips_after_tax_plan(self) -> None:
        now = datetime.now().strftime("%Y-%m-%d")
        df = pd.DataFrame(
            {
                "股票代码": ["600519"],
                "除息日": [now],
                "分配方案": ["10派3元(税后)"],
            }
        )

        payload = _build_dividend_payload(df, stock_code="600519")
        self.assertEqual(payload, {})

    def test_build_dividend_payload_sina_per_ten_shares_column(self) -> None:
        """Sina 派息(税前)(元) is per 10 shares; 预案 rows must not count.

        Regression: 2026-12-16 000568 B-card 股息率 blank because the bare
        Sina column matched no per-share keyword.
        """
        now = datetime.now()
        recent = (now - timedelta(days=30)).strftime("%Y-%m-%d")
        recent2 = (now - timedelta(days=200)).strftime("%Y-%m-%d")
        df = pd.DataFrame(
            {
                "公告日期": [recent, recent2, recent],
                "送股(股)": [0, 0, 0],
                "转增(股)": [0, 0, 0],
                "派息(税前)(元)": [44.171215, 13.58, 99.0],
                "进度": ["实施", "实施", "预案"],
                "除权除息日": [recent, recent2, "--"],
                "股权登记日": [recent, recent2, "--"],
            }
        )
        payload = _build_dividend_payload(df, stock_code="000568")
        self.assertEqual(payload.get("ttm_event_count"), 2)
        self.assertAlmostEqual(
            payload.get("ttm_cash_dividend_per_share"), 5.7751215, places=6
        )

    def test_build_dividend_payload_sina_bare_paixi_column(self) -> None:
        """Current AkShare renames 派息(税前)(元) to bare 派息 (per 10 shares).

        Regression: 2026-12-17 run 50031372956 all three dividend sources
        returned rows but payload was empty, 股息率(TTM) blank.
        """
        now = datetime.now()
        recent = (now - timedelta(days=30)).strftime("%Y-%m-%d")
        recent2 = (now - timedelta(days=200)).strftime("%Y-%m-%d")
        df = pd.DataFrame(
            {
                "公告日期": [recent, recent2],
                "送股": [0, 0],
                "转增": [0, 0],
                "派息": [44.171215, 13.58],
                "进度": ["实施", "实施"],
                "除权除息日": [recent, recent2],
                "股权登记日": [recent, recent2],
            }
        )
        payload = _build_dividend_payload(df, stock_code="000568")
        self.assertEqual(payload.get("ttm_event_count"), 2)
        self.assertAlmostEqual(
            payload.get("ttm_cash_dividend_per_share"), 5.7751215, places=6
        )

    def test_sina_report_latest_value_picks_latest_period(self) -> None:
        """货币资金/研发费用 come from Sina statements, not the abstract."""
        bs_df = pd.DataFrame(
            {
                "报告日": ["20251231", "20260930"],
                "货币资金": [100.0, 250.0],
                "资产总计": [1000.0, 1200.0],
            }
        )
        is_df = pd.DataFrame(
            {"报告日": ["20260930"], "研发费用": [12.5], "营业收入": [900.0]}
        )
        self.assertEqual(_sina_report_latest_value(bs_df, ["货币资金"]), 250.0)
        self.assertEqual(_sina_report_latest_value(is_df, ["研发费用"]), 12.5)
        self.assertIsNone(_sina_report_latest_value(None, ["货币资金"]))

    def test_sina_report_supplement_uses_pinned_akshare_signature(self) -> None:
        """akshare<1.20: stock_financial_report_sina(stock=code, symbol=报表).

        Regression: 2026-12-18 run 50275996455 both supplement calls
        failed TypeError (0ms) because symbol=/indicator= is the
        >=1.20.52 signature; cash/R&D stayed blank.
        """
        adapter = AkshareFundamentalAdapter()
        abstract_df = pd.DataFrame(
            {"指标": ["营业总收入", "归母净利润"], "20260930": [900.0, 300.0]}
        )
        bs_df = pd.DataFrame({"报告日": ["20260930"], "货币资金": [250.0]})
        is_df = pd.DataFrame({"报告日": ["20260930"], "研发费用": [12.5]})
        calls = []

        def fake_candidates(candidates, stock_code=None, candidate_timeout_seconds=None):
            name, kwargs = candidates[0]
            calls.append((name, kwargs))
            if name == "stock_financial_abstract":
                return abstract_df, name, []
            if name == "stock_financial_report_sina":
                return (bs_df if kwargs.get("symbol") == "资产负债表" else is_df), name, []
            return None, None, []

        with patch.object(adapter, "_call_df_candidates", side_effect=fake_candidates):
            result = adapter.get_fundamental_bundle("000568", sections={"financial"})
        report_calls = [kw for name, kw in calls if name == "stock_financial_report_sina"]
        self.assertEqual(
            sorted(report_calls, key=lambda kw: kw["symbol"]),
            [
                {"stock": "sz000568", "symbol": "利润表"},
                {"stock": "sz000568", "symbol": "资产负债表"},
            ],
        )
        payload = result["earnings"].get("financial_report", {})
        self.assertEqual(payload.get("cash_and_equivalents"), 250.0)
        self.assertEqual(payload.get("research_expense"), 12.5)

    def test_dividend_falls_back_when_first_source_unparseable(self) -> None:
        adapter = AkshareFundamentalAdapter()
        now = datetime.now()
        recent = (now - timedelta(days=30)).strftime("%Y-%m-%d")
        bad_df = pd.DataFrame({"公告日期": [recent], "未知列": [1]})
        good_df = pd.DataFrame(
            {
                "公告日期": [recent],
                "派息(税前)(元)": [44.171215],
                "进度": ["实施"],
                "除权除息日": [recent],
            }
        )
        calls = []

        def fake_candidates(candidates, stock_code=None, candidate_timeout_seconds=None):
            name = candidates[0][0]
            calls.append(name)
            if name == "stock_history_dividend_detail":
                return bad_df, name, []
            if name == "stock_dividend_cninfo":
                return good_df, name, []
            return None, None, []

        with patch.object(adapter, "_call_df_candidates", side_effect=fake_candidates):
            result = adapter.get_fundamental_bundle("000568", sections={"dividend"})
        dividend = result["earnings"].get("dividend", {})
        self.assertAlmostEqual(
            dividend.get("ttm_cash_dividend_per_share"), 4.4171215, places=5
        )
        self.assertEqual(
            calls, ["stock_history_dividend_detail", "stock_dividend_cninfo"]
        )

    def test_build_dividend_payload_cninfo_paixi_bili_column(self) -> None:
        """cninfo backup: 派息比例 is per-10-shares; 实施方案公告日期 must
        not shadow 实施方案分红说明 (2026-12-28, 000568 blank dividend)."""
        now = datetime.now()
        recent = (now - timedelta(days=30)).strftime("%Y-%m-%d")
        df = pd.DataFrame(
            {
                "实施方案公告日期": [recent],
                "分红类型": ["年度分红"],
                "派息比例": [44.171215],
                "股权登记日": [recent],
                "除权日": [recent],
                "派息日": [recent],
                "实施方案分红说明": ["10派44.171215元(含税)"],
                "报告时间": ["2025年年报"],
            }
        )
        payload = _build_dividend_payload(df, stock_code="000568")
        self.assertAlmostEqual(
            payload.get("ttm_cash_dividend_per_share"), 4.4171215, places=5
        )

    def test_build_dividend_payload_fhps_cash_dividend_ratio_column(self) -> None:
        """Eastmoney fhps backup: 现金分红-现金分红比例 is per-10-shares."""
        now = datetime.now()
        recent = (now - timedelta(days=30)).strftime("%Y-%m-%d")
        df = pd.DataFrame(
            {
                "报告期": [recent],
                "现金分红-现金分红比例": [13.58],
                "现金分红-股息率": [1.5],
                "股权登记日": [recent],
                "除权除息日": [recent],
                "方案进度": ["实施分配"],
            }
        )
        payload = _build_dividend_payload(df, stock_code="000568")
        self.assertAlmostEqual(
            payload.get("ttm_cash_dividend_per_share"), 1.358, places=5
        )

    def test_candidate_timeout_falls_through_to_next_source(self) -> None:
        """A hung first candidate must not starve later candidates.

        Regression: 2026-12-16 000568 core bundle timed out inside the
        first Sina financial call; dividend never ran, B-card blank.
        """
        import time as _time
        import types as _types

        adapter = AkshareFundamentalAdapter()
        good_df = pd.DataFrame({"股票代码": ["000568"], "值": [1]})

        def hung(symbol=None):
            _time.sleep(5)
            return good_df

        def fast(symbol=None):
            return good_df

        fake_ak = _types.SimpleNamespace(
            stock_financial_abstract=hung,
            stock_financial_analysis_indicator=fast,
        )
        started = _time.time()
        with patch.dict(sys.modules, {"akshare": fake_ak}):
            df, source, errors = adapter._call_df_candidates(
                [
                    ("stock_financial_abstract", {"symbol": "000568"}),
                    ("stock_financial_analysis_indicator", {"symbol": "000568"}),
                ],
                candidate_timeout_seconds=0.2,
            )
        self.assertLess(_time.time() - started, 3)
        self.assertEqual(source, "stock_financial_analysis_indicator")
        self.assertIsNotNone(df)
        self.assertIn("stock_financial_abstract:Timeout", errors)

    def test_financial_abstract_revenue_ttm(self) -> None:
        """PS(TTM) needs TTM revenue: latest YTD + prior FY - prior YTD."""
        from data_provider.fundamental_adapter import _financial_abstract_row

        df = pd.DataFrame(
            {
                "指标": ["营业总收入", "归母净利润"],
                "20250930": [900.0, 300.0],
                "20241231": [1000.0, 350.0],
                "20240930": [800.0, 280.0],
            }
        )
        row = _financial_abstract_row(df)
        self.assertIsNotNone(row)
        self.assertAlmostEqual(float(row["营业收入TTM"]), 1100.0)

    def test_build_dividend_payload_ttm_window_boundary(self) -> None:
        now = datetime.now()
        day_365 = (now - timedelta(days=365)).strftime("%Y-%m-%d")
        day_366 = (now - timedelta(days=366)).strftime("%Y-%m-%d")
        df = pd.DataFrame(
            {
                "股票代码": ["600519", "600519"],
                "除息日": [day_365, day_366],
                "分配方案": ["10派3元(含税)", "10派5元(含税)"],
            }
        )

        payload = _build_dividend_payload(df, stock_code="600519")
        self.assertEqual(payload.get("ttm_event_count"), 1)
        self.assertAlmostEqual(payload.get("ttm_cash_dividend_per_share"), 0.3, places=6)


if __name__ == "__main__":
    unittest.main()

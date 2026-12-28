# -*- coding: utf-8 -*-
"""
AkShare fundamental adapter (fail-open).

This adapter intentionally uses capability probing against multiple AkShare
endpoint candidates. It should never raise to caller; partial data is allowed.
"""

from __future__ import annotations

import logging
import math
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

logger = logging.getLogger(__name__)

_DIVIDEND_KEYWORD_MAP: Dict[str, List[str]] = {
    "per_share": [
        "每股派息",
        "每股现金红利",
        "每股分红",
        "每股派现",
        "派现(元/股)",
        "派息(元/股)",
        "税前派息(元/股)",
        "现金分红(税前)",
    ],
    "plan_text": [
        "分配方案",
        "分红方案",
        "实施方案",
        "派息方案",
        "方案",
        "预案",
        "方案说明",
    ],
    "ex_dividend_date": ["除权除息日", "除息日", "除权日", "除权除息", "除息日期"],
    "record_date": ["股权登记日", "登记日"],
    "announce_date": ["公告日期", "公告日", "实施公告日", "预案公告日"],
    "report_date": ["报告期", "报告日期", "截止日期", "统计截止日期"],
}


def _safe_float(value: Any) -> Optional[float]:
    """Best-effort float conversion."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        try:
            return float(value)
        except (TypeError, ValueError):
            return None
    s = str(value).strip().replace(",", "").replace("%", "")
    if not s:
        return None
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def _safe_str(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _safe_datetime(value: Any) -> Optional[datetime]:
    if value is None:
        return None
    try:
        parsed = pd.to_datetime(value)
    except Exception:
        return None
    if pd.isna(parsed):
        return None
    try:
        return parsed.to_pydatetime()
    except Exception:
        return None


def _normalize_code(raw: Any) -> str:
    s = _safe_str(raw).upper()
    if "." in s:
        s = s.split(".", 1)[0]
    s = re.sub(r"^(SH|SZ|BJ)", "", s)
    return s


def _pick_by_keywords(row: pd.Series, keywords: List[str]) -> Optional[Any]:
    """
    Return first non-empty row value whose column name contains any keyword.
    """
    for col in row.index:
        col_s = str(col)
        if any(k in col_s for k in keywords):
            val = row.get(col)
            if val is not None and str(val).strip() not in ("", "-", "nan", "None"):
                return val
    return None


def _parse_dividend_plan_to_per_share(plan_text: str) -> Optional[float]:
    """Parse per-share cash dividend from Chinese plan text."""
    text = _safe_str(plan_text)
    if not text:
        return None

    for pattern in (
        r"(?:每)?\s*10\s*股?\s*派(?:发)?\s*([0-9]+(?:\.[0-9]+)?)\s*元",
        r"10\s*派\s*([0-9]+(?:\.[0-9]+)?)\s*元",
    ):
        match = re.search(pattern, text)
        if match:
            parsed = _safe_float(match.group(1))
            if parsed is not None and parsed > 0:
                return parsed / 10.0

    match_per_share = re.search(r"每\s*股\s*派(?:发)?\s*([0-9]+(?:\.[0-9]+)?)\s*元", text)
    if match_per_share:
        parsed = _safe_float(match_per_share.group(1))
        if parsed is not None and parsed > 0:
            return parsed
    return None


def _extract_cash_dividend_per_share(row: pd.Series) -> Optional[float]:
    """Extract pre-tax cash dividend per share from a row."""
    # Plan-text columns only: a bare "方案" keyword also matches
    # 实施方案公告日期 (cninfo) and 方案进度 (fhps), and _pick_by_keywords
    # returns the first match, so the date/progress string shadowed the
    # real 实施方案分红说明 and both backup sources parsed to nothing
    # (2026-12-28, 000568: cninfo+fhps fetched ok, dividend still blank).
    plan_text = ""
    for col in row.index:
        col_s = str(col)
        if any(k in col_s for k in _DIVIDEND_KEYWORD_MAP["plan_text"]) and not any(
            k in col_s for k in ("日期", "进度")
        ):
            val = row.get(col)
            if val is not None and str(val).strip() not in ("", "-", "nan", "None"):
                plan_text = _safe_str(val)
                break
    # Keep pre-tax semantics; skip explicit after-tax plans unless pre-tax marker exists.
    if "税后" in plan_text and "税前" not in plan_text and "含税" not in plan_text:
        return None

    # Sina (stock_history_dividend_detail) reports 派息(税前)(元) under a
    # 分红方案(每10股) header, and Eastmoney fhps uses 元/10股: both are
    # per-10-shares amounts. The bare Sina column name matched none of the
    # per-share keywords, so A-share dividend payloads came back empty and
    # the B-card 股息率 cell stayed blank (2026-12-16, 000568).
    for col in row.index:
        col_s = str(col).strip()
        # Current AkShare renames Sina's 派息(税前)(元) to bare 派息
        # (still per-10-shares); matching only the old name left the
        # dividend payload empty for every source (2026-12-17, 000568).
        if "派息" in col_s and (
            "10股" in col_s or col_s in ("派息", "派息(税前)(元)")
        ) or col_s in (
            # Backup sources, also per-10-shares pre-tax amounts:
            # cninfo 派息比例, Eastmoney fhps 现金分红-现金分红比例.
            # Neither matched any keyword before, so when the Sina
            # primary timed out the fallbacks could never fill the
            # dividend cell (2026-12-28, 000568).
            "派息比例",
            "现金分红-现金分红比例",
            "现金分红比例",
        ):
            per_ten = _safe_float(row.get(col))
            if per_ten is not None and per_ten > 0:
                return per_ten / 10.0
    direct = _safe_float(_pick_by_keywords(row, _DIVIDEND_KEYWORD_MAP["per_share"]))
    if direct is not None and direct > 0:
        return direct
    return _parse_dividend_plan_to_per_share(plan_text)


def _filter_rows_by_code(
    df: pd.DataFrame, stock_code: str, *, require_code: bool = False,
) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    code_cols = [c for c in df.columns if any(k in str(c) for k in ("代码", "股票代码", "证券代码", "symbol", "ts_code"))]
    if not code_cols:
        if require_code:
            raise ValueError("Market-wide result is missing a stock code column")
        return df

    target = _normalize_code(stock_code)
    for col in code_cols:
        try:
            series = df[col].astype(str).map(_normalize_code)
            filtered = df[series == target]
            if not filtered.empty:
                return filtered
        except Exception:
            continue
    return pd.DataFrame()


def _recent_report_dates(now: Optional[datetime] = None) -> List[str]:
    """Bound report-period fallback to the two most recently completed quarters."""
    now = now or datetime.now()
    quarter_start = datetime(now.year, (now.month - 1) // 3 * 3 + 1, 1)
    dates = []
    for _ in range(2):
        end = quarter_start - timedelta(days=1)
        dates.append(end.strftime("%Y%m%d"))
        quarter_start = datetime(end.year, (end.month - 1) // 3 * 3 + 1, 1)
    return dates


def _normalize_report_date(value: Any) -> Optional[str]:
    parsed = _safe_datetime(value)
    return parsed.date().isoformat() if parsed else None


def _earnings_forecast_summary(row: pd.Series) -> str:
    """Read disclosure text by exact column, never an announcement date/rate."""
    for column in ("业绩变动", "业绩变动原因", "预告类型", "预告", "摘要"):
        value = row.get(column)
        if isinstance(value, str) and value.strip().lower() not in ("", "-", "nan", "none", "nat", "<na>"):
            return value.strip()[:200]
    return ""


def _earnings_quick_summary(row: pd.Series) -> str:
    """Summarize AkShare's numeric quick-report columns, excluding metadata."""
    fields = (
        ("营业收入-营业收入", "营业收入", "元"),
        ("营业收入-同比增长", "营收同比", "%"),
        ("净利润-净利润", "净利润", "元"),
        ("净利润-同比增长", "净利润同比", "%"),
        ("每股收益", "每股收益", "元"),
        ("净资产收益率", "净资产收益率", "%"),
    )
    parts = []
    for column, label, unit in fields:
        value = _safe_float(row.get(column))
        if value is not None and math.isfinite(value):
            parts.append(f"{label}{value:.12g}{unit}")
    return "；".join(parts)[:200]


def _build_dividend_payload(
    dividend_df: pd.DataFrame,
    stock_code: str,
    max_events: int = 5,
) -> Dict[str, Any]:
    work_df = _filter_rows_by_code(dividend_df, stock_code)
    if work_df.empty:
        return {}

    now_date = datetime.now().date()
    ttm_start_date = now_date - timedelta(days=365)
    dedupe_keys = set()
    events: List[Dict[str, Any]] = []

    for _, row in work_df.iterrows():
        if not isinstance(row, pd.Series):
            continue
        ex_dt = _safe_datetime(_pick_by_keywords(row, _DIVIDEND_KEYWORD_MAP["ex_dividend_date"]))
        record_dt = _safe_datetime(_pick_by_keywords(row, _DIVIDEND_KEYWORD_MAP["record_date"]))
        announce_dt = _safe_datetime(_pick_by_keywords(row, _DIVIDEND_KEYWORD_MAP["announce_date"]))
        event_dt = ex_dt or record_dt or announce_dt
        if event_dt is None:
            continue
        event_date = event_dt.date()
        if event_date > now_date:
            continue

        # Only implemented distributions count toward TTM cash; 预案 rows
        # carry an announcement date but no ex-dividend date yet.
        progress = _pick_by_keywords(row, ["方案进度", "进度"])
        if progress is not None and "实施" not in str(progress):
            continue

        per_share = _extract_cash_dividend_per_share(row)
        if per_share is None or per_share <= 0:
            continue

        dedupe_key = (event_date.isoformat(), round(per_share, 6))
        if dedupe_key in dedupe_keys:
            continue
        dedupe_keys.add(dedupe_key)

        events.append(
            {
                "event_date": event_date.isoformat(),
                "ex_dividend_date": ex_dt.date().isoformat() if ex_dt else None,
                "record_date": record_dt.date().isoformat() if record_dt else None,
                "announcement_date": announce_dt.date().isoformat() if announce_dt else None,
                "cash_dividend_per_share": round(per_share, 6),
                "is_pre_tax": True,
            }
        )

    if not events:
        return {}

    events.sort(key=lambda item: item.get("event_date") or "", reverse=True)
    ttm_events: List[Dict[str, Any]] = []
    for item in events:
        event_dt = _safe_datetime(item.get("event_date"))
        if event_dt is None:
            continue
        event_date = event_dt.date()
        if ttm_start_date <= event_date <= now_date:
            ttm_events.append(item)

    return {
        "events": events[:max(1, max_events)],
        "ttm_event_count": len(ttm_events),
        "ttm_cash_dividend_per_share": (
            round(sum(float(item.get("cash_dividend_per_share") or 0.0) for item in ttm_events), 6)
            if ttm_events else None
        ),
        "coverage": "cash_dividend_pre_tax",
        "as_of": now_date.isoformat(),
    }


def _extract_latest_row(df: pd.DataFrame, stock_code: str) -> Optional[pd.Series]:
    """
    Select the most relevant row for the given stock.
    """
    if df is None or df.empty:
        return None

    code_cols = [c for c in df.columns if any(k in str(c) for k in ("代码", "股票代码", "证券代码", "ts_code", "symbol"))]
    target = _normalize_code(stock_code)
    if code_cols:
        for col in code_cols:
            try:
                series = df[col].astype(str).map(_normalize_code)
                matched = df[series == target]
                if not matched.empty:
                    return matched.iloc[0]
            except Exception:
                continue
        return None

    # Fallback: use latest row
    return df.iloc[0]


def _financial_abstract_row(df: pd.DataFrame) -> Optional[pd.Series]:
    """Normalize Sina's metric rows and report-period columns into one row."""
    periods = [c for c in df.columns if re.fullmatch(r"\d{8}", str(c)) and _normalize_report_date(str(c))]
    if not periods:
        return None
    period = max(periods, key=str)
    metrics = df.drop_duplicates(subset=["指标"]).set_index("指标")[period]
    # Include AkShare's unit-bearing labels; exact aliases keep percentages
    # separate from amounts and preserve qualifiers such as weighted ROE.
    aliases = {
        "营业总收入": ["营业总收入", "营业收入", "营业总收入(元)"],
        "归母净利润": ["归母净利润", "归属于母公司股东的净利润", "归属净利润(元)"],
        "经营活动产生的现金流量净额": [
            "经营活动产生的现金流量净额", "经营活动产生的现金流量净额(元)", "经营现金流量净额(元)", "经营现金流量净额",
        ],
        "营业收入同比": ["营业总收入同比增长率", "营业收入同比增长率", "营业总收入同比增长(%)", "营业总收入增长率"],
        "净利润同比": ["净利润同比增长率", "归母净利润同比增长率", "归属净利润同比增长(%)", "归属母公司净利润增长率"],
        "净资产收益率": ["净资产收益率", "净资产收益率(加权)", "净资产收益率(%)", "净资产收益率(加权)(%)", "净资产收益率(ROE)"],
        "毛利率": ["销售毛利率", "毛利率", "销售毛利率(%)"],
        # B 分组指标卡扩充（新浪财务摘要指标行，取不到为缺失）
        "净利率": ["销售净利率", "净利率", "销售净利率(%)", "净利率(%)"],
        "总资产收益率": ["总资产收益率", "总资产报酬率", "总资产收益率(%)", "总资产净利率"],
        "货币资金": ["货币资金", "货币资金(元)", "现金及现金等价物", "现金及现金等价物余额"],
        "资产负债率": ["资产负债率", "资产负债率(%)"],
        "研发费用": ["研发费用", "研发费用(元)", "研究开发费用"],
        "基本每股收益": ["基本每股收益", "每股收益", "基本每股收益(元)", "每股收益(元)"],
        "每股净资产": ["每股净资产", "每股净资产(元)"],
        "自由现金流": ["企业自由现金流量", "自由现金流", "自由现金流量", "股东自由现金流量"],
    }
    values = {"报告期": str(period)}
    for key, names in aliases.items():
        for name in names:
            value = _safe_float(metrics.get(name))
            if value is not None and math.isfinite(value):
                values[key] = value
                break
    # TTM revenue for PS(TTM): latest YTD + prior full year - prior-year
    # same-period YTD. The abstract frame carries every report period, so
    # this needs no extra request. Annual latest period is already TTM.
    try:
        rev_names = aliases["营业总收入"]
        def _rev_at(p: str) -> Optional[float]:
            col = df.drop_duplicates(subset=["指标"]).set_index("指标")[p]
            for name in rev_names:
                v = _safe_float(col.get(name))
                if v is not None and math.isfinite(v):
                    return v
            return None

        latest_rev = values.get("营业总收入")
        if latest_rev is not None:
            if str(period).endswith("1231"):
                values["营业收入TTM"] = latest_rev
            else:
                prior_annual = f"{int(str(period)[:4]) - 1}1231"
                prior_same = f"{int(str(period)[:4]) - 1}{str(period)[4:]}"
                if prior_annual in periods and prior_same in periods:
                    annual_rev = _rev_at(prior_annual)
                    same_rev = _rev_at(prior_same)
                    if annual_rev is not None and same_rev is not None:
                        ttm = latest_rev + annual_rev - same_rev
                        if ttm > 0:
                            values["营业收入TTM"] = ttm
    except Exception:
        pass
    return pd.Series(values)


def _sina_report_latest_value(
    df: Optional[pd.DataFrame], keywords: List[str]
) -> Optional[float]:
    """Latest-period value of a Sina three-statement item column.

    stock_financial_report_sina returns one row per 报告日 with statement
    items as columns (货币资金 on 资产负债表, 研发费用 on 利润表). The
    key-indicator abstract (stock_financial_abstract) has neither item,
    so the B-card cash/R&D cells stayed blank (2026-12-17, 000568).
    """
    if df is None or df.empty:
        return None
    work = df
    if "报告日" in work.columns:
        work = work.sort_values("报告日", ascending=False)
    for _, row in work.iterrows():
        value = _safe_float(_pick_by_keywords(row, keywords))
        if value is not None and math.isfinite(value):
            return value
    return None


class AkshareFundamentalAdapter:
    """AkShare adapter for fundamentals, capital flow and dragon-tiger signals."""

    def _call_df_candidates(
        self,
        candidates: List[Tuple[str, Dict[str, Any]]],
        *,
        stock_code: Optional[str] = None,
        candidate_timeout_seconds: Optional[float] = None,
    ) -> Tuple[Optional[pd.DataFrame], Optional[str], List[str]]:
        """Try candidates in order, each with its own hard timeout.

        A single hung upstream (Sina intermittently stalls from overseas
        runners) must not consume the whole stage budget and discard the
        sections fetched after it: 2026-12-16 000568 core bundle timed out
        inside the first financial call, so dividend never ran and the
        whole B-card was blank. Per-candidate timeout + timing log makes
        the slow source visible and lets the next candidate run.
        """
        errors: List[str] = []
        try:
            import akshare as ak
        except Exception as exc:
            return None, None, [f"import_akshare:{type(exc).__name__}"]

        for func_name, kwargs in candidates:
            fn = getattr(ak, func_name, None)
            if fn is None:
                continue
            started = time.time()
            try:
                if candidate_timeout_seconds and candidate_timeout_seconds > 0:
                    # Daemon thread, not ThreadPoolExecutor: pool threads are
                    # non-daemon and concurrent.futures joins them in an
                    # atexit hook, so a hung upstream call abandoned here
                    # (2026-12-28: Sina endpoints) kept the whole process
                    # alive after main() finished until the CI job timed
                    # out. A daemon worker is dropped at process exit.
                    result_holder: Dict[str, Any] = {}

                    def _run_candidate() -> None:
                        try:
                            result_holder["df"] = fn(**kwargs)
                        except BaseException as exc:  # noqa: BLE001
                            result_holder["error"] = exc

                    worker = threading.Thread(
                        target=_run_candidate,
                        name=f"fundamental-fetch:{func_name}",
                        daemon=True,
                    )
                    worker.start()
                    worker.join(timeout=candidate_timeout_seconds)
                    if worker.is_alive():
                        raise FuturesTimeoutError()
                    if "error" in result_holder:
                        raise result_holder["error"]
                    df = result_holder.get("df")
                else:
                    df = fn(**kwargs)
                elapsed_ms = int((time.time() - started) * 1000)
                if isinstance(df, pd.Series):
                    df = df.to_frame().T
                if isinstance(df, pd.DataFrame) and not df.empty and stock_code is not None:
                    # Market-wide endpoints must contain the requested stock.
                    # A nonempty table for other stocks must not stop fallback.
                    df = _filter_rows_by_code(df, stock_code, require_code=True)
                if isinstance(df, pd.DataFrame) and not df.empty:
                    logger.info(
                        "[fundamental-fetch] %s ok rows=%s (%dms)",
                        func_name, len(df), elapsed_ms,
                    )
                    return df, func_name, errors
                logger.info(
                    "[fundamental-fetch] %s empty (%dms)", func_name, elapsed_ms,
                )
            except FuturesTimeoutError:
                elapsed_ms = int((time.time() - started) * 1000)
                logger.warning(
                    "[fundamental-fetch] %s timeout after %dms (limit %.1fs)",
                    func_name, elapsed_ms, candidate_timeout_seconds or 0,
                )
                errors.append(f"{func_name}:Timeout")
                continue
            except Exception as exc:
                elapsed_ms = int((time.time() - started) * 1000)
                logger.warning(
                    "[fundamental-fetch] %s failed %s (%dms)",
                    func_name, type(exc).__name__, elapsed_ms,
                )
                errors.append(f"{func_name}:{type(exc).__name__}")
                continue
        return None, None, errors

    def get_fundamental_bundle(self, stock_code: str, sections: Optional[set] = None) -> Dict[str, Any]:
        """
        Return normalized fundamental blocks from AkShare with partial tolerance.

        ``sections`` optionally restricts which blocks run (subset of
        {"financial", "forecast", "dividend", "institution"}). Callers with a
        hard stage budget should fetch the core {"financial", "dividend"}
        sections separately from the optional market-wide Eastmoney-backed
        {"forecast", "institution"} sections: the latter paginate the whole
        A-share market and routinely exceed the budget on overseas runners,
        and an all-or-nothing timeout would discard an already-fetched
        financial report (2026-12-15: 000568 financial summary vanished).
        """
        _sections = sections if sections is not None else {"financial", "forecast", "dividend", "institution"}
        result: Dict[str, Any] = {
            "status": "not_supported",
            "growth": {},
            "earnings": {},
            "institution": {},
            "source_chain": [],
            "errors": [],
        }

        # Reuse the provider's market mapping after package initialization;
        # importing it at module scope would cycle through data_provider.base.
        from .akshare_fetcher import _to_sina_tx_symbol

        shareholder_symbol = _to_sina_tx_symbol(stock_code)
        stock_code = _normalize_code(stock_code)
        report_dates = _recent_report_dates()

        if "financial" in _sections:
            # Financial indicators
            # Per-stock Sina sources only, each hard-capped: the former
            # third candidate stock_financial_analysis_indicator({}) is a
            # market-wide pull that can stall for minutes and starve the
            # dividend section behind it.
            fin_df, fin_source, fin_errors = self._call_df_candidates([
                ("stock_financial_abstract", {"symbol": stock_code}),
                ("stock_financial_analysis_indicator", {"symbol": stock_code}),
            ], candidate_timeout_seconds=6.0)
            result["errors"].extend(fin_errors)
            if fin_df is not None:
                row = _financial_abstract_row(fin_df) if "指标" in fin_df else _extract_latest_row(fin_df, stock_code)
                if row is not None:
                    revenue_yoy = _safe_float(_pick_by_keywords(row, ["营业收入同比", "营收同比", "收入同比", "同比增长"]))
                    profit_yoy = _safe_float(_pick_by_keywords(row, ["净利润同比", "净利同比", "归母净利润同比"]))
                    roe = _safe_float(_pick_by_keywords(row, ["净资产收益率", "ROE", "净资产收益"]))
                    gross_margin = _safe_float(_pick_by_keywords(row, ["毛利率"]))
                    report_date = _normalize_report_date(_pick_by_keywords(row, _DIVIDEND_KEYWORD_MAP["report_date"]))
                    is_wide = "指标" in fin_df
                    revenue = _safe_float(
                        row.get("营业总收入") if is_wide else _pick_by_keywords(row, ["营业总收入", "营业收入", "营收"])
                    )
                    net_profit_parent = _safe_float(
                        row.get("归母净利润") if is_wide else _pick_by_keywords(row, ["归母净利润", "母公司股东净利润", "净利润"])
                    )
                    operating_cash_flow = _safe_float(
                        _pick_by_keywords(row, ["经营活动产生的现金流量净额", "经营现金流", "经营活动现金流"])
                    )
                    def _row_float(key, keywords):
                        if is_wide:
                            return _safe_float(row.get(key))
                        return _safe_float(_pick_by_keywords(row, keywords))

                    net_margin = _row_float("净利率", ["销售净利率", "净利率"])
                    roa = _row_float("总资产收益率", ["总资产收益率", "总资产报酬率", "总资产净利率"])
                    cash_equivalents = _row_float("货币资金", ["货币资金", "现金及现金等价物"])
                    debt_ratio = _row_float("资产负债率", ["资产负债率"])
                    research_expense = _row_float("研发费用", ["研发费用", "研究开发费用"])
                    eps = _row_float("基本每股收益", ["基本每股收益", "每股收益"])
                    book_value_per_share = _row_float("每股净资产", ["每股净资产"])
                    free_cash_flow = _row_float("自由现金流", ["自由现金流"])
                    if cash_equivalents is None or research_expense is None:
                        # Abstract has no 货币资金/研发费用 rows; pull the
                        # Sina balance sheet / income statement in parallel,
                        # each hard-capped like the other candidates.
                        # akshare<1.20 (pinned) signature is
                        # stock_financial_report_sina(stock=code,
                        # symbol=报表类型); the symbol=/indicator= form
                        # only exists in >=1.20.52 and raised TypeError
                        # (2026-12-18 run 50275996455).
                        def _report(indicator):
                            df, src, errs = self._call_df_candidates(
                                [(
                                    "stock_financial_report_sina",
                                    {"stock": shareholder_symbol, "symbol": indicator},
                                )],
                                candidate_timeout_seconds=4.0,
                            )
                            if df is None and any(
                                e.endswith(":Timeout") for e in errs
                            ):
                                # Sina stalls intermittently from overseas
                                # runners (2026-12-28: 利润表 timed out at
                                # 4s while 资产负债表 returned in 2.1s, so
                                # 研发费用 went missing). One retry on a
                                # fresh connection with a wider budget;
                                # the worker is a daemon thread, so an
                                # abandoned retry cannot hang exit.
                                logger.info(
                                    "[fundamental-fetch] stock_financial_report_sina %s retry after timeout",
                                    indicator,
                                )
                                df, src, retry_errs = self._call_df_candidates(
                                    [(
                                        "stock_financial_report_sina",
                                        {"stock": shareholder_symbol, "symbol": indicator},
                                    )],
                                    candidate_timeout_seconds=8.0,
                                )
                                errs = errs + retry_errs
                            return df, src, errs

                        with ThreadPoolExecutor(max_workers=2) as _pool:
                            _bs_future = _pool.submit(_report, "资产负债表")
                            _is_future = _pool.submit(_report, "利润表")
                            _bs_df, _bs_src, _bs_err = _bs_future.result()
                            _is_df, _is_src, _is_err = _is_future.result()
                        result["errors"].extend(_bs_err + _is_err)
                        if cash_equivalents is None:
                            cash_equivalents = _sina_report_latest_value(
                                _bs_df, ["货币资金", "现金及现金等价物"]
                            )
                        if research_expense is None:
                            research_expense = _sina_report_latest_value(
                                _is_df, ["研发费用", "研究开发费用"]
                            )
                        if _bs_src or _is_src:
                            result["source_chain"].append(
                                "financial_report_sina:stock_financial_report_sina"
                            )
                    research_ratio = (
                        round(research_expense / revenue * 100.0, 4)
                        if research_expense is not None and revenue
                        else None
                    )
                    growth_payload = {
                        "revenue_yoy": revenue_yoy,
                        "net_profit_yoy": profit_yoy,
                        "roe": roe,
                        "gross_margin": gross_margin,
                        "net_margin": net_margin,
                        "roa": roa,
                    }
                    financial_report_payload = {
                        "report_date": report_date,
                        "revenue": revenue,
                        "net_profit_parent": net_profit_parent,
                        "operating_cash_flow": operating_cash_flow,
                        "roe": roe,
                        "currency": "CNY",
                        # B 分组指标卡扩充；市值/PE/PB/PS/52周由实时行情快照兜底
                        "net_margin": net_margin,
                        "roa": roa,
                        "free_cash_flow": free_cash_flow,
                        "cash_and_equivalents": cash_equivalents,
                        "debt_ratio": debt_ratio,
                        "research_expense": research_expense,
                        "research_ratio": research_ratio,
                        "eps": eps,
                        "book_value_per_share": book_value_per_share,
                        "revenue_ttm": _safe_float(row.get("营业收入TTM")) if is_wide else None,
                    }
                    if any(v is not None for k, v in financial_report_payload.items() if k not in ("report_date", "currency")):
                        result["earnings"]["financial_report"] = financial_report_payload
                    if any(v is not None for v in growth_payload.values()):
                        result["growth"] = growth_payload
                    if result["growth"] or result["earnings"].get("financial_report"):
                        result["source_chain"].append(f"growth:{fin_source}")

        if "forecast" in _sections:
            # Earnings forecast
            forecast_df, forecast_source, forecast_errors = self._call_df_candidates([
                ("stock_yjyg_em", {"date": report_date})
                for report_date in report_dates
            ], stock_code=stock_code, candidate_timeout_seconds=5.0)
            result["errors"].extend(forecast_errors)
            if forecast_df is not None:
                row = _extract_latest_row(forecast_df, stock_code)
                if row is not None:
                    summary = _earnings_forecast_summary(row)
                    if summary:
                        result["earnings"]["forecast_summary"] = summary
                        result["source_chain"].append(f"earnings_forecast:{forecast_source}")

            # Earnings quick report
            quick_df, quick_source, quick_errors = self._call_df_candidates([
                ("stock_yjkb_em", {"date": report_date})
                for report_date in report_dates
            ], stock_code=stock_code, candidate_timeout_seconds=5.0)
            result["errors"].extend(quick_errors)
            if quick_df is not None:
                row = _extract_latest_row(quick_df, stock_code)
                if row is not None:
                    summary = _earnings_quick_summary(row)
                    if summary:
                        result["earnings"]["quick_report_summary"] = summary
                        result["source_chain"].append(f"earnings_quick:{quick_source}")

        if "dividend" in _sections:
            # Dividend details (cash dividend, pre-tax)
            # Try candidates in order until one yields a usable payload: a
            # nonempty frame whose columns do not parse must not block the
            # next source.
            for candidate in (
                ("stock_history_dividend_detail", {"symbol": stock_code, "indicator": "分红", "date": ""}),
                ("stock_dividend_cninfo", {"symbol": stock_code}),
                ("stock_fhps_detail_em", {"symbol": stock_code}),
            ):
                dividend_df, dividend_source, dividend_errors = self._call_df_candidates(
                    [candidate], candidate_timeout_seconds=4.0,
                )
                result["errors"].extend(dividend_errors)
                if dividend_df is None:
                    continue
                dividend_payload = _build_dividend_payload(dividend_df, stock_code, max_events=5)
                if dividend_df is not None and not dividend_payload:
                    result["errors"].append(
                        f"{dividend_source}:NoUsableDividendPayload"
                    )
                if dividend_payload:
                    result["earnings"]["dividend"] = dividend_payload
                    result["source_chain"].append(f"dividend:{dividend_source}")
                    logger.info(
                        "[dividend] %s source=%s ttm_cash_per_share=%s events=%s",
                        stock_code, dividend_source,
                        dividend_payload.get("ttm_cash_dividend_per_share"),
                        dividend_payload.get("ttm_event_count"),
                    )
                    break

        if "institution" in _sections:
            # Institution / top shareholders
            inst_df, inst_source, inst_errors = self._call_df_candidates([
                ("stock_institute_hold", {
                    "symbol": f"{report_date[:4]}{int(report_date[4:6]) // 3}",
                })
                for report_date in report_dates
            ], stock_code=stock_code, candidate_timeout_seconds=5.0)
            result["errors"].extend(inst_errors)
            if inst_df is not None:
                row = _extract_latest_row(inst_df, stock_code)
                if row is not None:
                    inst_change = _safe_float(_pick_by_keywords(row, ["增减", "变化", "变动", "持股变化"]))
                    result["institution"]["institution_holding_change"] = inst_change
                    result["source_chain"].append(f"institution:{inst_source}")

            top10_df, top10_source, top10_errors = self._call_df_candidates([
                ("stock_gdfx_top_10_em", {"symbol": shareholder_symbol, "date": report_date})
                for report_date in report_dates
            ], candidate_timeout_seconds=5.0)
            result["errors"].extend(top10_errors)
            if top10_df is not None:
                row = _extract_latest_row(top10_df, stock_code)
                if row is not None:
                    holder_change = _safe_float(_pick_by_keywords(row, ["增减", "变化", "持股变化", "变动"]))
                    result["institution"]["top10_holder_change"] = holder_change
                    result["source_chain"].append(f"top10:{top10_source}")

        has_content = bool(result["growth"] or result["earnings"] or result["institution"])
        result["status"] = "partial" if has_content else "not_supported"
        return result

    def get_capital_flow(self, stock_code: str, top_n: int = 5) -> Dict[str, Any]:
        """
        Return stock + sector capital flow.
        """
        result: Dict[str, Any] = {
            "status": "not_supported",
            "stock_flow": {},
            "sector_rankings": {"top": [], "bottom": []},
            "source_chain": [],
            "errors": [],
        }

        from .akshare_fetcher import _to_sina_tx_symbol

        market = _to_sina_tx_symbol(stock_code)[:2]
        stock_code = _normalize_code(stock_code)
        stock_df, stock_source, stock_errors = self._call_df_candidates([
            ("stock_individual_fund_flow", {"stock": stock_code, "market": market}),
        ])
        result["errors"].extend(stock_errors)
        if stock_df is not None and "日期" in stock_df:
            dates = pd.to_datetime(stock_df["日期"], errors="coerce")
            if dates.notna().any():
                row = stock_df.loc[dates.idxmax()]
                net_inflow = _safe_float(row.get("主力净流入-净额"))
                if net_inflow is not None and math.isfinite(net_inflow):
                    result["stock_flow"] = {
                        "main_net_inflow": net_inflow,
                        "inflow_5d": None,
                        "inflow_10d": None,
                    }
                    result["source_chain"].append(f"capital_stock:{stock_source}")

        sector_df, sector_source, sector_errors = self._call_df_candidates([
            ("stock_sector_fund_flow_rank", {}),
        ])
        result["errors"].extend(sector_errors)
        if sector_df is not None:
            name_col = next((c for c in sector_df.columns if any(k in str(c) for k in ("板块", "行业", "名称", "name"))), None)
            flow_col = "今日主力净流入-净额" if "今日主力净流入-净额" in sector_df else None
            if name_col and flow_col:
                work_df = sector_df[[name_col, flow_col]].copy()
                work_df[flow_col] = pd.to_numeric(work_df[flow_col], errors="coerce")
                work_df = work_df.loc[work_df[flow_col].between(-math.inf, math.inf, inclusive="neither")]
                top_df = work_df.nlargest(top_n, flow_col)
                bottom_df = work_df.nsmallest(top_n, flow_col)
                result["sector_rankings"] = {
                    "top": [{"name": _safe_str(r[name_col]), "net_inflow": float(r[flow_col])} for _, r in top_df.iterrows()],
                    "bottom": [{"name": _safe_str(r[name_col]), "net_inflow": float(r[flow_col])} for _, r in bottom_df.iterrows()],
                }
                result["source_chain"].append(f"capital_sector:{sector_source}")

        has_content = bool(result["stock_flow"] or result["sector_rankings"]["top"] or result["sector_rankings"]["bottom"])
        result["status"] = "partial" if has_content else "not_supported"
        return result

    def get_dragon_tiger_flag(self, stock_code: str, lookback_days: int = 20) -> Dict[str, Any]:
        """
        Return dragon-tiger signal in lookback window.
        """
        result: Dict[str, Any] = {
            "status": "not_supported",
            "is_on_list": False,
            "recent_count": 0,
            "latest_date": None,
            "source_chain": [],
            "errors": [],
        }

        df, source, errors = self._call_df_candidates([
            ("stock_lhb_stock_statistic_em", {}),
            ("stock_lhb_detail_em", {}),
            ("stock_lhb_jgmmtj_em", {}),
        ])
        result["errors"].extend(errors)
        if df is None:
            return result

        # Try code filter
        code_cols = [c for c in df.columns if any(k in str(c) for k in ("代码", "股票代码", "证券代码"))]
        target = _normalize_code(stock_code)
        matched = pd.DataFrame()
        for col in code_cols:
            try:
                series = df[col].astype(str).map(_normalize_code)
                cur = df[series == target]
                if not cur.empty:
                    matched = cur
                    break
            except Exception:
                continue
        if matched.empty:
            result["source_chain"].append(f"dragon_tiger:{source}")
            result["status"] = "ok" if code_cols else "partial"
            return result

        date_col = next((c for c in matched.columns if any(k in str(c) for k in ("日期", "上榜", "交易日", "time"))), None)
        parsed_dates: List[datetime] = []
        if date_col is not None:
            for val in matched[date_col].astype(str).tolist():
                try:
                    parsed_dates.append(pd.to_datetime(val).to_pydatetime())
                except Exception:
                    continue
        now = datetime.now()
        start = now - timedelta(days=max(1, lookback_days))
        recent_dates = [d for d in parsed_dates if start <= d <= now]

        result["is_on_list"] = bool(recent_dates)
        result["recent_count"] = len(recent_dates) if recent_dates else int(len(matched))
        result["latest_date"] = max(recent_dates).date().isoformat() if recent_dates else (
            max(parsed_dates).date().isoformat() if parsed_dates else None
        )
        result["status"] = "ok"
        result["source_chain"].append(f"dragon_tiger:{source}")
        return result

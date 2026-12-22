"""
妙想(MiaoXiang)金融数据源 — 东方财富妙想 Skills MX_API 封装

定位：
    东财官方妙想 Skills 接口，覆盖 A股/港股/美股。配置 key 后作为
    优先数据源：日线历史 + 实时行情快照 + 个股资金流 / 筹码分布，
    失败自动降级到同花顺/腾讯/新浪/yfinance 等现有源。
    每日额度 150 次：每只股票日线 1 次 + 快照 1 次 + 资金/筹码各 1 次，
    6 只约 24 次/天，留足余量。

数据来源：
    妙想量化 API（MX_API），自然语言查询返回结构化表格：
    POST https://mkapi2.dfcfs.com/finskillshub/api/claw/query
    Header: apikey: <MX_APIKEY>
    Body:   {"toolQuery": "<自然语言查询>"}

启用条件：
    配置 MX_APIKEY 后由 DataFetcherManager 自动实例化。
"""

import logging
import re
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import requests

from .base import (
    BaseFetcher,
    DataFetchError,
    _is_etf_code,
    _is_non_cn_request,
    normalize_stock_code,
)
from .realtime_types import ChipDistribution, RealtimeSource, UnifiedRealtimeQuote

logger = logging.getLogger(__name__)

# 妙想 API 基础地址（国内直连）
MX_API_BASE_URL = "https://mkapi2.dfcfs.com/finskillshub/api/claw/query"

# 查询结果缓存 TTL（秒）：同一股票的资金流/筹码短期内复用，降低配额消耗
MX_CACHE_TTL_SECONDS = 300.0
# 相邻请求最小间隔（秒）：对自然语言接口保持礼貌
MX_MIN_REQUEST_INTERVAL_SECONDS = 0.3





def _parse_number(text: Any) -> Optional[float]:
    """从 '13.91' / '13.91元' / '-1.5' 等文本中提取数值。"""
    if text is None:
        return None
    s = str(text).strip().replace(",", "")
    m = re.search(r"(-?\d+(?:\.\d+)?)", s)
    return float(m.group(1)) if m else None


def _parse_money_yuan(text: Any) -> Optional[float]:
    """把 '-93.64万元' / '1.2亿' / '-493.5万' 解析为元的浮点数。"""
    if text is None:
        return None
    s = str(text).strip().replace(",", "")
    if "%" in s or "％" in s:
        return None
    val = _parse_number(s)
    if val is None:
        return None
    if "亿" in s:
        val *= 1e8
    elif "万" in s:
        val *= 1e4
    return val


def _parse_ratio(text: Any) -> Optional[float]:
    """把 '83.24%' 解析为 0.8324；'0.83' 视为已是小数。"""
    val = _parse_number(text)
    if val is None:
        return None
    if "%" in str(text or ""):
        val = val / 100.0
    if val > 1.0:
        # 兜底：个别查询可能返回 83.24 但不带 % 号
        val = val / 100.0
    return val


class MiaoxiangFetcher(BaseFetcher):
    """妙想金融数据源（资金流 / 筹码分布补充源）"""

    name = "MiaoxiangFetcher"
    # 声明该补充源可服务的资金流市场；探测与预算分配据此判断,
    # 避免把仅支持其他市场的同名方法实现(如 FutuFetcher 仅港股)误判为本市场补充源
    capital_flow_markets = {"cn", "hk", "us"}
    # Admission is shared by chip/flow queries and by fresh manager instances.
    # Never queue another quota-consuming request behind an abandoned worker.
    _request_lock = threading.Lock()

    def __init__(
        self,
        api_key: str = "",
        priority: int = 0,
        timeout: int = 10,
        base_url: str = MX_API_BASE_URL,
        cache_ttl: float = MX_CACHE_TTL_SECONDS,
    ) -> None:
        self.api_key = (api_key or "").strip()
        self.priority = int(priority)
        self.timeout = int(timeout)
        self.base_url = base_url.rstrip("/")
        self._cache_ttl = float(cache_ttl)
        self._cache: Dict[str, Tuple[float, Any]] = {}
        self._cache_lock = threading.Lock()
        self._last_request_ts = 0.0

    def is_available_for_request(self, capability: str = "") -> bool:
        return bool(self.api_key)

    # ------------------------------------------------------------------
    # MX_API 客户端
    # ------------------------------------------------------------------

    def _query_tables(self, cache_key: str, tool_query: str) -> List[Dict[str, Any]]:
        """执行一次自然语言查询，返回 dataTableDTOList（带 TTL 缓存）。"""
        with self._cache_lock:
            cached = self._cache.get(cache_key)
            if cached and (time.time() - cached[0]) < self._cache_ttl:
                return cached[1]

        if not self._request_lock.acquire(blocking=False):
            raise DataFetchError("妙想 API 请求仍在执行，跳过本次补充查询")
        try:
            wait = MX_MIN_REQUEST_INTERVAL_SECONDS - (time.time() - self._last_request_ts)
            if wait > 0:
                time.sleep(wait)
            try:
                response = requests.post(
                    self.base_url,
                    headers={"apikey": self.api_key, "Content-Type": "application/json"},
                    json={"toolQuery": tool_query},
                    timeout=self.timeout,
                )
                response.raise_for_status()
                payload = response.json()
            except requests.RequestException as exc:
                raise DataFetchError(f"妙想 API 请求失败: {exc}") from exc
            finally:
                self._last_request_ts = time.time()
        finally:
            self._request_lock.release()

        if payload.get("status") != 0:
            message = str(payload.get("message", ""))[:120]
            raise DataFetchError(f"妙想 API 返回错误: status={payload.get('status')} {message}")

        # 兼容两种官方返回形态（有限的显式候选路径，不做递归兜底）：
        #   A. 实测形态:  data.data.searchDataResultDTO.dataTableDTOList
        #   B. 公开文档:  data.dataTableDTOList
        tables: list = []
        data_node = payload.get("data")
        if isinstance(data_node, dict):
            candidate_a = (
                data_node.get("data", {})
                if isinstance(data_node.get("data"), dict) else {}
            ).get("searchDataResultDTO", {})
            candidate_a = candidate_a.get("dataTableDTOList") if isinstance(candidate_a, dict) else None
            candidate_b = data_node.get("dataTableDTOList")
            for candidate in (candidate_a, candidate_b):
                if isinstance(candidate, list) and candidate:
                    tables = [t for t in candidate if isinstance(t, dict)]
                    break
        if not tables:
            raise DataFetchError("妙想 API 未返回数据表格")

        with self._cache_lock:
            self._cache[cache_key] = (time.time(), tables)
        return tables

    @staticmethod
    def _table_name_map(table_dto: Dict[str, Any]) -> Dict[str, Any]:
        """Use the same numeric-key/list mapping for selection and row parsing."""
        name_map = table_dto.get("nameMap") or {}
        if isinstance(name_map, list):
            name_map = {str(i): v for i, v in enumerate(name_map)}
        return name_map

    @staticmethod
    def _table_rows(table_dto: Dict[str, Any]) -> List[Dict[str, str]]:
        """把 MX 表格（headName 为行轴 + 指标列数组）转为 [{label: value}] 行列表。"""
        table = table_dto.get("table") or {}
        name_map = MiaoxiangFetcher._table_name_map(table_dto)
        heads = table.get("headName") or []
        rows: List[Dict[str, str]] = []
        for key, values in table.items():
            if key == "headName" or not isinstance(values, list):
                continue
            label = str(name_map.get(key, name_map.get(str(key), key)))
            for idx, value in enumerate(values):
                while len(rows) <= idx:
                    rows.append({})
                rows[idx][label] = "" if value is None else str(value)
        # 保留每行对应日期（headName），便于资金流按日聚合
        for idx, head in enumerate(heads):
            while len(rows) <= idx:
                rows.append({})
            rows[idx]["_date"] = str(head)
        return rows

    def _table_labels(self, table_dto: Dict[str, Any]) -> List[str]:
        """返回表格包含的全部指标名（经 nameMap 映射）。"""
        table = table_dto.get("table") or {}
        name_map = self._table_name_map(table_dto)
        labels: List[str] = []
        for key in table:
            if key == "headName":
                continue
            labels.append(str(name_map.get(key, name_map.get(str(key), key))))
        return labels

    def _find_table_by_label(self, tables: List[Dict[str, Any]], keyword: str) -> Optional[Dict[str, Any]]:
        """返回包含指定指标名的表格；命中多张时优先行数最多的（时间序列优先于当前快照）。"""
        best: Optional[Dict[str, Any]] = None
        best_rows = -1
        for table_dto in tables:
            if not any(keyword in label for label in self._table_labels(table_dto)):
                continue
            rows = len((table_dto.get("table") or {}).get("headName") or [])
            if rows > best_rows:
                best = table_dto
                best_rows = rows
        return best

    def _find_table_by_label_score(
        self,
        tables: List[Dict[str, Any]],
        required_keyword: str,
        wanted_keywords: List[str],
    ) -> Optional[Dict[str, Any]]:
        """自然语言返回的表格组合不稳定：按"目标字段命中数"评分选表，行数少者优先（快照优于序列）。"""
        best: Optional[Dict[str, Any]] = None
        best_key = (-1, 10**9)
        for table_dto in tables:
            labels = self._table_labels(table_dto)
            if not any(required_keyword in label for label in labels):
                continue
            score = sum(1 for kw in wanted_keywords if any(kw in label for label in labels))
            rows = len((table_dto.get("table") or {}).get("headName") or [])
            if (score, -rows) > best_key:
                best = table_dto
                best_key = (score, -rows)
        return best


    # ------------------------------------------------------------------
    # 市场宽度统计（成交额/涨跌家数/涨跌停）
    # ------------------------------------------------------------------

    @staticmethod
    def _stats_value(table_dto: Dict[str, Any], label_keyword: str, row_hint: str = "") -> Optional[float]:
        """从妙想表格按指标名取数值，优先 rawTable 原始数值。

        row_hint 非空时按 headName 行名匹配（如「东方财富全A」行），
        否则取第一行。
        """
        name_map = MiaoxiangFetcher._table_name_map(table_dto)
        raw = table_dto.get("rawTable") or {}
        table = table_dto.get("table") or {}
        heads = [str(h) for h in (raw.get("headName") or table.get("headName") or [])]
        row_idx = 0
        if row_hint:
            for idx, head in enumerate(heads):
                if row_hint in head:
                    row_idx = idx
                    break
            else:
                return None
        return MiaoxiangFetcher._stats_value_at(table_dto, label_keyword, row_idx)

    @staticmethod
    def _stats_value_at(table_dto: Dict[str, Any], label_keyword: str, row_idx: int) -> Optional[float]:
        name_map = MiaoxiangFetcher._table_name_map(table_dto)
        raw = table_dto.get("rawTable") or {}
        table = table_dto.get("table") or {}
        for key, label in name_map.items():
            if label_keyword not in str(label):
                continue
            for source in (raw, table):
                values = source.get(key) or source.get(str(key))
                if isinstance(values, list) and len(values) > row_idx:
                    val = _parse_number(values[row_idx])
                    if val is not None:
                        # 格式化表里「1.44万亿」需按万亿换算；rawTable 已是元
                        text = str(values[row_idx])
                        if source is table and "万亿" in text:
                            val *= 1e12
                        elif source is table and "亿" in text:
                            val *= 1e8
                        return val
        return None

    _FULL_MARKET_HINTS = ("全部A股", "东方财富全A", "全A", "两市", "沪深京", "全市场", "A股合计")
    _MARKET_HINTS = (
        ("sh", ("上证", "沪市", "上海证券", "上海A股")),
        ("sz", ("深证", "深市", "深圳证券", "深圳A股")),
        ("bj", ("北证", "北交所", "北京证券", "北交")),
    )

    @classmethod
    def _breadth_candidates(cls, tables):
        """收集每张表每一行的涨跌家数/成交额候选，标注口径（全市场/单市场）。"""
        cands = []
        for table_dto in tables:
            entity = str(table_dto.get("entityName") or "")
            raw = table_dto.get("rawTable") or {}
            table = table_dto.get("table") or {}
            heads = [str(h) for h in (raw.get("headName") or table.get("headName") or [])] or [entity]
            for idx, head in enumerate(heads):
                scope_text = f"{entity} {head}"
                up = cls._stats_value_at(table_dto, "上涨家数", idx)
                down = cls._stats_value_at(table_dto, "下跌家数", idx)
                amount = cls._stats_value_at(table_dto, "成交额", idx)
                if up is None or down is None or amount is None:
                    continue
                if any(h in scope_text for h in cls._FULL_MARKET_HINTS):
                    scope = "full"
                else:
                    scope = next((k for k, hints in cls._MARKET_HINTS
                                  if any(h in scope_text for h in hints)), "unknown")
                cands.append({"scope": scope, "up": up, "down": down, "amount": amount})
        return cands

    @classmethod
    def _pick_breadth(cls, tables):
        """全市场口径优先；无全市场行则沪深（及北交所）分市场相加；
        只有单市场/未知口径时返回 None，绝不把单边数字当全市场。"""
        cands = cls._breadth_candidates(tables)
        full = [c for c in cands if c["scope"] == "full"]
        if full:
            # 多个全市场候选取家数最大者（防同名子集）
            return max(full, key=lambda c: c["up"] + c["down"])
        by_market = {}
        for c in cands:
            if c["scope"] in ("sh", "sz", "bj"):
                prev = by_market.get(c["scope"])
                if prev is None or c["up"] + c["down"] > prev["up"] + prev["down"]:
                    by_market[c["scope"]] = c
        # 实体名缺失但家数已达全市场量级（>=4000）的未知口径可接受
        unknown_full = [c for c in cands if c["scope"] == "unknown"
                        and c["up"] + c["down"] >= 4000]
        if unknown_full:
            return max(unknown_full, key=lambda c: c["up"] + c["down"])
        if "sh" in by_market and "sz" in by_market:
            picked = list(by_market.values())
            return {
                "scope": "sum",
                "up": sum(c["up"] for c in picked),
                "down": sum(c["down"] for c in picked),
                "amount": sum(c["amount"] for c in picked),
            }
        return None

    @classmethod
    def _parse_market_stats_tables(
        cls,
        breadth_tables: List[Dict[str, Any]],
        limit_tables: List[Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        """把妙想两路查询表格解析为 market_stats dict；核心字段缺失返回 None。"""
        breadth = cls._pick_breadth(breadth_tables)
        if not breadth:
            logger.warning("[MarketStats] MiaoxiangFetcher no full-market breadth row")
            return None
        up, down, amount_yuan = breadth["up"], breadth["down"], breadth["amount"]

        limit_up = limit_down = flat = None
        for table_dto in limit_tables:
            if limit_up is None:
                limit_up = cls._stats_value(table_dto, "涨停家数", row_hint="东方财富全A")
            if limit_down is None:
                limit_down = cls._stats_value(table_dto, "跌停家数", row_hint="东方财富全A")
            if flat is None:
                flat = cls._stats_value(table_dto, "平盘家数", row_hint="东方财富全A")
            if flat is None:
                # 平盘表另一种形态：行名在 rawTable 的 key 上
                for src in (table_dto.get("rawTable") or {}, table_dto.get("table") or {}):
                    for key, values in src.items():
                        if "东方财富全A" in str(key) and isinstance(values, list) and values:
                            flat = _parse_number(values[0])
                            break
                    if flat is not None:
                        break

        # 口径校验：全A总家数约 5500，单市场（沪市约2200/深市约2900）
        # 远低于 4000；不足判取数失败标注缺失，不喂单边数字。
        total = up + down + (flat or 0)
        if total < 4000:
            logger.warning(
                "[MarketStats] MiaoxiangFetcher breadth total=%s <4000, "
                "likely single-market scope, discarding", int(total))
            return None

        return {
            "up_count": int(up),
            "down_count": int(down),
            "flat_count": int(flat or 0),
            "limit_up_count": int(limit_up or 0),
            "limit_down_count": int(limit_down or 0),
            # 与 AkshareFetcher 口径一致：亿元
            "total_amount": amount_yuan / 1e8,
        }

    def get_market_stats(self, *, allow_cache: bool = True) -> Optional[Dict[str, Any]]:
        """A股市场宽度：妙想自然语言查询两路（涨跌家数+成交额、涨跌停）。

        此前妙想/同花顺均未实现本方法，Akshare 新浪全市场接口
        56+ 页顺序拉取在 30s 超时内完不成，大盘复盘恒为 0。
        妙想每天 150 次额度，本方法消耗 2 次。
        """
        if not self.api_key:
            return None
        try:
            breadth_tables = self._query_tables(
                "market_stats_breadth",
                "今日A股两市成交额、上涨家数、下跌家数",
            )
            limit_tables = self._query_tables(
                "market_stats_limit",
                "今日A股涨停家数、跌停家数、平盘家数",
            )
        except Exception as exc:
            logger.warning("[MarketStats] MiaoxiangFetcher query failed: %s", exc)
            return None
        stats = self._parse_market_stats_tables(breadth_tables, limit_tables)
        if stats:
            logger.info(
                "[MarketStats] MiaoxiangFetcher up=%s down=%s limit_up=%s "
                "limit_down=%s amount=%.0f(100M)",
                stats["up_count"], stats["down_count"],
                stats["limit_up_count"], stats["limit_down_count"],
                stats["total_amount"],
            )
        return stats

    # ------------------------------------------------------------------
    # 筹码分布
    # ------------------------------------------------------------------

    def get_chip_distribution(self, stock_code: str) -> Optional[ChipDistribution]:
        """
        通过妙想 API 获取筹码分布核心指标：
        获利比例 / 平均成本 / 90%集中度 / 70%集中度。

        Returns:
            ChipDistribution（source=miaoxiang），失败抛 DataFetchError。
        """
        stock_code = normalize_stock_code(stock_code)
        if _is_non_cn_request(stock_code) or _is_etf_code(stock_code):
            logger.debug(f"[API Skip] {stock_code} is not an A-share stock, no chip distribution data")
            return None

        tables = self._query_tables(
            f"chip:{stock_code}",
            f"{stock_code} 获利比例 平均成本 90%筹码集中度 70%筹码集中度",
        )
        target = self._find_table_by_label_score(
            tables,
            required_keyword="平均成本",
            wanted_keywords=["获利比例", "90%筹码集中度", "70%筹码集中度"],
        )
        if target is None:
            target = self._find_table_by_label(tables, "筹码")
        if target is None:
            raise DataFetchError("妙想 API 筹码分布返回缺少可用表格")

        rows = self._table_rows(target)
        if not rows:
            raise DataFetchError("妙想 API 筹码分布表格为空")
        row = rows[0]

        avg_cost = _parse_number(row.get("平均成本"))
        profit_ratio = _parse_ratio(row.get("获利比例"))
        concentration_90 = _parse_ratio(row.get("90%筹码集中度"))
        concentration_70 = _parse_ratio(row.get("70%筹码集中度"))

        if avg_cost is None or avg_cost <= 0:
            raise DataFetchError(f"妙想 API 筹码分布平均成本无效: {row}")

        chip = ChipDistribution(
            code=stock_code,
            date=str(row.get("_date", "")).split(" ")[0],
            source="miaoxiang",
        )
        chip.avg_cost = float(avg_cost)
        if profit_ratio is not None:
            chip.profit_ratio = float(profit_ratio)
        if concentration_90 is not None:
            chip.concentration_90 = float(concentration_90)
        if concentration_70 is not None:
            chip.concentration_70 = float(concentration_70)
        return chip

    # ------------------------------------------------------------------
    # 个股资金流
    # ------------------------------------------------------------------

    def get_capital_flow(self, stock_code: str, top_n: int = 5) -> Dict[str, Any]:
        """
        通过妙想 API 获取个股主力资金流：
        今日主力净流入 + 近5日/近10日主力净流入合计。

        Returns:
            与 AkshareFundamentalAdapter.get_capital_flow 同构的 payload。
        """
        result: Dict[str, Any] = {
            "status": "not_supported",
            "stock_flow": {},
            "sector_rankings": {"top": [], "bottom": []},
            "source_chain": [],
            "errors": [],
        }
        stock_code = normalize_stock_code(stock_code)
        if _is_non_cn_request(stock_code) or _is_etf_code(stock_code):
            return result

        try:
            tables = self._query_tables(
                f"flow:{stock_code}",
                f"{self._query_code(stock_code)} 近10日每日主力净流入资金",
            )
        except DataFetchError as exc:
            result["errors"].append(f"miaoxiang: {exc}")
            return result
        # Natural-language responses may include prices or ratios before the amount.
        # Only explicit monetary metrics may feed currency-valued stock_flow fields.
        amount_labels = {"主力净流入", "主力净流入资金", "主力净流入金额"}
        amount_tables = [
            table for table in tables
            if any(label in amount_labels for label in self._table_labels(table))
        ]
        target = self._find_table_by_label(amount_tables, "主力净流入")
        if target is None:
            result["errors"].append("miaoxiang: no capital flow table")
            return result

        rows = self._table_rows(target)
        series: List[Tuple[str, Optional[float]]] = []
        for row in rows:
            label = next((k for k in row if k in amount_labels), None)
            value = _parse_money_yuan(row.get(label)) if label is not None else None
            # Keep missing observations in their original trading window; dropping
            # them would backfill today's value or compress a 5/10-day aggregate.
            series.append((str(row.get("_date", "")), value))

        if not series or all(value is None for _, value in series):
            result["errors"].append("miaoxiang: empty capital flow series")
            return result

        # headName 通常按日期倒序（最新在前），这里显式按日期排序保证聚合正确
        series.sort(key=lambda item: item[0], reverse=True)
        latest = series[0][1]
        # 窗口字段必须拿到完整交易日数据才输出,避免把部分历史合计
        # 误标为 5日/10日净流入(稀疏历史的次新股会注入错误中期信号)
        def window_sum(size: int) -> Optional[float]:
            values = [value for _, value in series[:size]]
            if len(values) < size or any(value is None for value in values):
                return None
            return sum(values)

        inflow_5d = window_sum(5)
        inflow_10d = window_sum(10)

        result["stock_flow"] = {
            "main_net_inflow": latest,
            "inflow_5d": inflow_5d,
            "inflow_10d": inflow_10d,
        }
        result["status"] = "partial"
        result["source_chain"].append("miaoxiang:capital_flow")
        return result

    # ------------------------------------------------------------------
    # 代码格式 / 字段解析工具
    # ------------------------------------------------------------------

    @staticmethod
    def _query_code(stock_code: str) -> str:
        """自然语言查询用的代码：港股 09926.HK，美股原样，A股 6 位数字。"""
        code = normalize_stock_code(stock_code)
        if code.upper().startswith("HK") and code[2:].isdigit():
            return f"{code[2:].zfill(5)}.HK"
        return code

    @staticmethod
    def _pick(row: Dict[str, str], keywords: List[str]) -> Optional[str]:
        for key, value in row.items():
            if key == "_date":
                continue
            if any(kw in key for kw in keywords):
                return value
        return None

    @staticmethod
    def _parse_volume(value: Optional[str], label_hint: str = "") -> Optional[float]:
        """成交量转股：识别 万/亿 缩放与「手」单位（1 手=100 股）。"""
        if value is None:
            return None
        s = str(value).strip().replace(",", "")
        num = _parse_number(s)
        if num is None:
            return None
        if "亿" in s:
            num *= 1e8
        elif "万" in s:
            num *= 1e4
        if "手" in s or "手" in label_hint:
            num *= 100
        return num

    # ------------------------------------------------------------------
    # 实时行情快照（A股/港股/美股优先源）
    # ------------------------------------------------------------------

    def get_realtime_quote(self, stock_code: str) -> Optional[UnifiedRealtimeQuote]:
        code = normalize_stock_code(stock_code)
        if _is_etf_code(code):
            return None
        tables = self._query_tables(
            f"quote:{code}",
            f"{self._query_code(code)} 最新价 涨跌幅 涨跌额 开盘价 最高价 最低价 "
            "昨收价 成交量 成交额 换手率 量比",
        )
        target = self._find_table_by_label_score(
            tables,
            required_keyword="最新价",
            wanted_keywords=["涨跌幅", "开盘价", "最高价", "成交量", "换手率"],
        )
        if target is None:
            target = self._find_table_by_label(tables, "收盘价")
        if target is None:
            raise DataFetchError("妙想 API 实时行情返回缺少可用表格")
        rows = self._table_rows(target)
        if not rows:
            raise DataFetchError("妙想 API 实时行情表格为空")
        row = rows[0]
        price = _parse_number(self._pick(row, ["最新价", "收盘价", "现价"]))
        if price is None or price <= 0:
            raise DataFetchError(f"妙想 API 实时行情最新价无效: {row}")
        quote = UnifiedRealtimeQuote(
            code=code,
            name=str(self._pick(row, ["股票简称", "证券简称", "名称"]) or ""),
            source=RealtimeSource.MIAOXIANG,
            price=price,
            change_pct=_parse_number(self._pick(row, ["涨跌幅"])),
            change_amount=_parse_number(self._pick(row, ["涨跌额"])),
            open_price=_parse_number(self._pick(row, ["开盘价"])),
            high=_parse_number(self._pick(row, ["最高价"])),
            low=_parse_number(self._pick(row, ["最低价"])),
            pre_close=_parse_number(self._pick(row, ["昨收价", "前收盘价"])),
            volume=(lambda v: int(v) if v is not None else None)(
                self._parse_volume(self._pick(row, ["成交量"]))
            ),
            amount=_parse_money_yuan(self._pick(row, ["成交额"])),
            turnover_rate=_parse_number(self._pick(row, ["换手率"])),
            volume_ratio=_parse_number(self._pick(row, ["量比"])),
        )
        logger.info(f"[MiaoxiangFetcher] {code} realtime quote: price={price}")
        return quote

    # ------------------------------------------------------------------
    # 日线历史（自然语言查询，字段/天数不达标则抛错降级）
    # ------------------------------------------------------------------

    def _fetch_raw_data(self, stock_code: str, start_date: str, end_date: str) -> pd.DataFrame:
        code = normalize_stock_code(stock_code)
        tables = self._query_tables(
            f"daily:{code}:{end_date}",
            f"{self._query_code(code)} 最近60个交易日每日开盘价 收盘价 最高价 "
            "最低价 成交量 成交额 涨跌幅",
        )
        target = self._find_table_by_label(tables, "收盘价")
        if target is None:
            raise DataFetchError("妙想 API 日线返回缺少收盘价表格")
        rows = self._table_rows(target)
        records = []
        for row in rows:
            date_text = str(row.get("_date", "")).strip()
            m = re.search(r"(\d{4})[-/年](\d{1,2})[-/月](\d{1,2})", date_text)
            if not m:
                continue
            close = _parse_number(self._pick(row, ["收盘价"]))
            if close is None or close <= 0:
                continue
            records.append(
                {
                    "date": f"{m.group(1)}-{int(m.group(2)):02d}-{int(m.group(3)):02d}",
                    "open": _parse_number(self._pick(row, ["开盘价"])),
                    "high": _parse_number(self._pick(row, ["最高价"])),
                    "low": _parse_number(self._pick(row, ["最低价"])),
                    "close": close,
                    "volume": self._parse_volume(self._pick(row, ["成交量"])),
                    "amount": _parse_money_yuan(self._pick(row, ["成交额"])),
                    "pct_chg": _parse_number(self._pick(row, ["涨跌幅"])),
                }
            )
        df = pd.DataFrame(records)
        if df.empty:
            raise DataFetchError("妙想 API 日线无可用行")
        df = df.drop_duplicates(subset=["date"]).sort_values("date")
        df = df[(df["date"] >= start_date) & (df["date"] <= end_date)]
        # 天数/字段完整性门槛：不够就降级到现有日线源，不硬凑
        if len(df) < 20:
            raise DataFetchError(
                f"妙想 API 日线仅 {len(df)} 行（需>=20），降级到现有源"
            )
        if df[["open", "high", "low"]].isna().any().any():
            raise DataFetchError("妙想 API 日线 OHLC 字段不完整，降级到现有源")
        logger.info(
            f"[MiaoxiangFetcher] {code} daily rows={len(df)} "
            f"range={df['date'].iloc[0]}~{df['date'].iloc[-1]}"
        )
        return df.reset_index(drop=True)

    def _normalize_data(self, df: pd.DataFrame, stock_code: str) -> pd.DataFrame:
        out = df.copy()
        out["date"] = pd.to_datetime(out["date"])
        for col in ("open", "high", "low", "close", "volume", "amount", "pct_chg"):
            out[col] = pd.to_numeric(out[col], errors="coerce")
        if out["pct_chg"].isna().all():
            out["pct_chg"] = out["close"].pct_change() * 100
        out["volume"] = out["volume"].fillna(0)
        out["amount"] = out["amount"].fillna(0)
        return out[["date", "open", "high", "low", "close", "volume", "amount", "pct_chg"]]

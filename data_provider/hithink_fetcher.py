# -*- coding: utf-8 -*-
"""
===================================
同花顺 Financial-API 数据源 (HithinkFetcher)
===================================

数据来源：同花顺官方 Financial-API（https://fuyao.aicubes.cn）
接口文档：https://github.com/Hithink-Tech-Org/Financial-API/blob/main/docs/api/a-share/prices.md

覆盖能力（仅 A 股）：
1. 实时行情快照：GET /api/a-share/prices/snapshot?thscodes=000568.SZ
2. 历史日 K 线：GET /api/a-share/prices/historical?thscode=000568.SZ&interval=1d
   &start=<毫秒时间戳>&end=<毫秒时间戳>&adjust=forward

特点：
- 官方 API + API Key 鉴权（请求头 X-api-key），海外 runner 直连，
  不依赖东方财富等易被限流/连接失败的公开接口
- 统一响应信封：HTTP 恒为 200，业务结果看 code 字段（0=成功）
- 成交量单位为股、成交额单位为元，与本项目标准口径一致
- 未配置 HITHINK_FINANCE_API_KEY 时不实例化（见 DataFetcherManager），
  本类内部也做兜底：无 Key 时直接抛 DataFetchError 由管理器降级
"""

import logging
import os
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional

import pandas as pd
import requests

from .base import BaseFetcher, DataFetchError, is_bse_code, normalize_stock_code
from .realtime_types import RealtimeSource, UnifiedRealtimeQuote, safe_float, safe_int

logger = logging.getLogger(__name__)

# 同花顺 K 线 date_ms / 快照 timestamp 均为北京时间语义
_CST = timezone(timedelta(hours=8))

DEFAULT_BASE_URL = "https://fuyao.aicubes.cn"
DEFAULT_TIMEOUT_SECONDS = 15


def to_thscode(stock_code: str) -> Optional[str]:
    """
    将本项目股票代码转换为同花顺 thscode（带交易所后缀）。

    规则：
    - 沪市：6xxxxx（主板/科创板）、9xxxxx（B 股，900xxx） -> .SH
    - 深市：0xxxxx、2xxxxx、3xxxxx（主板/中小板/创业板/B 股） -> .SZ
    - 北交所：92xxxx 及历史号段（见 is_bse_code） -> .BJ
    - 非 6 位纯数字代码（港股/美股等）返回 None，表示不支持
    """
    code = normalize_stock_code(stock_code or "")
    if len(code) != 6 or not code.isdigit():
        return None
    if is_bse_code(code):
        return f"{code}.BJ"
    if code[0] in ("6", "9"):
        return f"{code}.SH"
    if code[0] in ("0", "2", "3"):
        return f"{code}.SZ"
    return None


def _date_to_start_ms(date_str: str) -> int:
    """'YYYY-MM-DD' -> 当日北京时间 00:00 的毫秒时间戳。"""
    dt = datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=_CST)
    return int(dt.timestamp() * 1000)


def _date_to_end_ms(date_str: str) -> int:
    """'YYYY-MM-DD' -> 次日北京时间 00:00 的毫秒时间戳（覆盖当日整根日 K）。"""
    dt = datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=_CST) + timedelta(days=1)
    return int(dt.timestamp() * 1000)


class HithinkFetcher(BaseFetcher):
    """同花顺 Financial-API 数据源（A 股实时快照 + 前复权日线）"""

    name = "HithinkFetcher"
    # 与 EfinanceFetcher 同为 0 级；管理器初始化时排在列表最前，
    # 同优先级按初始化顺序，因此 A 股日线/实时都先走同花顺官方 API，
    # 失败再降级到东财类接口。可通过 HITHINK_PRIORITY 调整。
    priority = 0

    def __init__(
        self,
        api_key: Optional[str] = None,
        priority: Optional[int] = None,
        timeout: int = DEFAULT_TIMEOUT_SECONDS,
        base_url: Optional[str] = None,
    ) -> None:
        self.api_key = (api_key if api_key is not None else os.getenv("HITHINK_FINANCE_API_KEY", "")).strip()
        if priority is not None:
            self.priority = int(priority)
        self.timeout = int(timeout)
        self.base_url = (base_url or os.getenv("HITHINK_FINANCE_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")

    def is_available_for_request(self, capability: str = "") -> bool:
        """无 Key 时对所有能力不可用，管理器会静默跳过本源。"""
        return bool(self.api_key)

    # ------------------------------------------------------------------
    # HTTP 客户端
    # ------------------------------------------------------------------

    def _get(self, path: str, params: Dict[str, Any]) -> Dict[str, Any]:
        """
        发起 GET 请求并解包统一响应信封。

        成功条件：HTTP 200 且业务 code == 0，返回 data 字典；
        其余情况抛 DataFetchError，由管理器降级到下一数据源。
        """
        if not self.api_key:
            raise DataFetchError("[HithinkFetcher] HITHINK_FINANCE_API_KEY 未配置")
        url = f"{self.base_url}{path}"
        try:
            resp = requests.get(
                url,
                params=params,
                headers={"X-api-key": self.api_key},
                timeout=self.timeout,
            )
        except requests.RequestException as exc:
            raise DataFetchError(f"[HithinkFetcher] 请求失败 {path}: {exc}") from exc
        if resp.status_code != 200:
            raise DataFetchError(
                f"[HithinkFetcher] HTTP {resp.status_code} {path}: {resp.text[:200]}"
            )
        try:
            payload = resp.json()
        except ValueError as exc:
            raise DataFetchError(f"[HithinkFetcher] 响应非 JSON {path}") from exc
        code = payload.get("code")
        if code != 0:
            raise DataFetchError(
                f"[HithinkFetcher] 业务错误 code={code} {path}: {payload.get('message', '')}"
            )
        data = payload.get("data")
        if not isinstance(data, dict):
            raise DataFetchError(f"[HithinkFetcher] 响应缺少 data {path}")
        return data

    # ------------------------------------------------------------------
    # 日线数据
    # ------------------------------------------------------------------

    def _fetch_raw_data(self, stock_code: str, start_date: str, end_date: str) -> pd.DataFrame:
        thscode = to_thscode(stock_code)
        if thscode is None:
            raise DataFetchError(f"[HithinkFetcher] 不支持的代码（仅 A 股）: {stock_code}")
        data = self._get(
            "/api/a-share/prices/historical",
            {
                "thscode": thscode,
                "interval": "1d",
                "start": _date_to_start_ms(start_date),
                "end": _date_to_end_ms(end_date),
                "adjust": "forward",
            },
        )
        items = data.get("item") or []
        if not items:
            raise DataFetchError(f"[HithinkFetcher] {thscode} 历史 K 线为空")
        return pd.DataFrame(items)

    def _normalize_data(self, df: pd.DataFrame, stock_code: str) -> pd.DataFrame:
        """
        同花顺 PriceBarItem -> 标准列：
        date_ms -> date（北京时间日期），open_price/high_price/low_price/
        close_price -> open/high/low/close，volume（股），turnover -> amount（元），
        pct_chg 由收盘价序列计算（接口不返回涨跌幅）。
        """
        out = pd.DataFrame()
        out["date"] = (
            pd.to_datetime(df["date_ms"], unit="ms", utc=True)
            .dt.tz_convert("Asia/Shanghai")
            .dt.tz_localize(None)
            .dt.normalize()
        )
        out["open"] = pd.to_numeric(df["open_price"], errors="coerce")
        out["high"] = pd.to_numeric(df["high_price"], errors="coerce")
        out["low"] = pd.to_numeric(df["low_price"], errors="coerce")
        out["close"] = pd.to_numeric(df["close_price"], errors="coerce")
        out["volume"] = pd.to_numeric(df["volume"], errors="coerce")
        out["amount"] = pd.to_numeric(df["turnover"], errors="coerce")
        out = out.sort_values("date").reset_index(drop=True)
        out["pct_chg"] = out["close"].pct_change() * 100
        out["pct_chg"] = out["pct_chg"].fillna(0.0)
        out.attrs["price_adjustment"] = "forward"
        return out

    # ------------------------------------------------------------------
    # 实时行情快照
    # ------------------------------------------------------------------

    def get_realtime_quote(self, stock_code: str) -> Optional[UnifiedRealtimeQuote]:
        thscode = to_thscode(stock_code)
        if thscode is None or not self.api_key:
            return None
        try:
            data = self._get(
                "/api/a-share/prices/snapshot",
                {"thscodes": thscode},
            )
        except DataFetchError as exc:
            logger.info("[HithinkFetcher] %s snapshot failed: %s", thscode, exc)
            return None
        items = data.get("item") or []
        if not items:
            return None
        item = items[0]
        price = safe_float(item.get("last_price"))
        if price is None or price <= 0:
            return None

        open_price = safe_float(item.get("open_price"))
        high = safe_float(item.get("high_price"))
        low = safe_float(item.get("low_price"))
        pre_close = safe_float(item.get("prev_price"))
        amplitude = None
        if high is not None and low is not None and pre_close:
            amplitude = (high - low) / pre_close * 100

        provider_timestamp = None
        ts_ms = data.get("timestamp")
        if isinstance(ts_ms, (int, float)) and ts_ms > 0:
            provider_timestamp = datetime.fromtimestamp(
                ts_ms / 1000, tz=_CST
            ).isoformat()

        return UnifiedRealtimeQuote(
            code=normalize_stock_code(stock_code),
            # 快照接口不返回中文名，名称由管理器其他路径补齐
            name="",
            source=RealtimeSource.HITHINK,
            provider_timestamp=provider_timestamp,
            market="cn",
            currency="CNY",
            price=price,
            change_pct=safe_float(item.get("price_change_ratio_pct")),
            change_amount=safe_float(item.get("price_change")),
            volume=safe_int(item.get("volume")),
            amount=safe_float(item.get("turnover")),
            amplitude=amplitude,
            open_price=open_price,
            high=high,
            low=low,
            pre_close=pre_close,
        )

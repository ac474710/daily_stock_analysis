# -*- coding: utf-8 -*-
"""Miaoxiang market-stats parsing tests (fixtures from 2026-12-22 live shape)."""

from data_provider.miaoxiang_fetcher import MiaoxiangFetcher

BREADTH_TABLES = [
    {
        "entityName": "全部A股(板块)",
        "nameMap": {"330018": "下跌家数", "326256": "成交额(合计)", "329915": "上涨家数"},
        "rawTable": {
            "330018": ["4404"],
            "326256": ["1443168633557.89"],
            "329915": ["1081"],
            "headName": ["2026-12-22"],
        },
        "table": {
            "330018": ["4404家"],
            "326256": ["1.44万亿"],
            "329915": ["1081家"],
            "headName": ["2026-12-22(日)"],
        },
    }
]

LIMIT_TABLES = [
    {
        "nameMap": {"100000000020846": "跌停家数", "100000000020845": "涨停家数"},
        "rawTable": {
            "100000000020846": ["10", "1", "0", "29"],
            "100000000020845": ["12", "0", "0", "36"],
            "headName": [
                "上证指数(000001.SH)(指数)",
                "深证成指(399001.SZ)(指数)",
                "创业板指(399006.SZ)(指数)",
                "东方财富全A(沪深京)(800004.EI)(指数)",
            ],
        },
        "table": {},
    },
    {
        "nameMap": {"330584": "平盘家数"},
        "rawTable": {
            "上证指数(000001.SH)(指数)": ["37"],
            "东方财富全A(沪深京)(800004.EI)(指数)": ["90"],
            "headName": ["2026-12-22"],
        },
        "table": {},
    },
]


def test_parse_market_stats_tables() -> None:
    stats = MiaoxiangFetcher._parse_market_stats_tables(BREADTH_TABLES, LIMIT_TABLES)
    assert stats is not None
    assert stats["up_count"] == 1081
    assert stats["down_count"] == 4404
    assert stats["flat_count"] == 90
    assert stats["limit_up_count"] == 36
    assert stats["limit_down_count"] == 29
    assert abs(stats["total_amount"] - 14431.69) < 1


def test_parse_market_stats_missing_core_returns_none() -> None:
    assert MiaoxiangFetcher._parse_market_stats_tables([], LIMIT_TABLES) is None
    assert MiaoxiangFetcher._parse_market_stats_tables(BREADTH_TABLES[:0], []) is None


def _breadth_table(entity, heads, ups, downs, amounts):
    return {
        "entityName": entity,
        "nameMap": {"u": "上涨家数", "d": "下跌家数", "a": "成交额(合计)"},
        "rawTable": {"u": ups, "d": downs, "a": amounts, "headName": heads},
        "table": {},
    }


def test_shanghai_row_first_still_picks_full_market() -> None:
    """回归：上海行排第一时不得把沪市单边当全市场（2026-12-22 验证轮）。"""
    tables = [_breadth_table(
        "A股市场",
        ["上证指数(000001.SH)(指数)", "东方财富全A(沪深京)(800004.EI)(指数)"],
        ["498", "1081"], ["1706", "4404"],
        ["644200000000", "1443168633557.89"],
    )]
    stats = MiaoxiangFetcher._parse_market_stats_tables(tables, LIMIT_TABLES)
    assert stats is not None
    assert stats["up_count"] == 1081
    assert stats["down_count"] == 4404
    assert abs(stats["total_amount"] - 14431.69) < 1


def test_split_markets_summed() -> None:
    tables = [
        _breadth_table("上证指数(000001.SH)(指数)", ["2026-12-22"],
                       ["498"], ["1706"], ["644200000000"]),
        _breadth_table("深证成指(399001.SZ)(指数)", ["2026-12-22"],
                       ["583"], ["2698"], ["789800000000"]),
    ]
    stats = MiaoxiangFetcher._parse_market_stats_tables(tables, LIMIT_TABLES)
    assert stats is not None
    assert stats["up_count"] == 1081
    assert stats["down_count"] == 4404
    assert abs(stats["total_amount"] - 14340) < 1


def test_single_market_only_returns_none() -> None:
    tables = [_breadth_table("上证指数(000001.SH)(指数)", ["2026-12-22"],
                             ["498"], ["1706"], ["644200000000"])]
    assert MiaoxiangFetcher._parse_market_stats_tables(tables, LIMIT_TABLES) is None

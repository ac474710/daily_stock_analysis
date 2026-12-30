# -*- coding: utf-8 -*-
"""Tests for the delayed schedule-run dedup gate (fork-local)."""

import sqlite3
from datetime import datetime, timedelta, timezone

from src.core.delayed_schedule_dedup import should_skip_delayed_schedule_run

CODES = ["HK09926", "HK09992", "RKLB", "GOOGL", "000568"]
# 2026-12-30 01:51 Asia/Shanghai == 2026-12-29 17:51 UTC (delayed run).
DELAYED_NOW = datetime(2026, 12, 29, 17, 51, tzinfo=timezone.utc)
# 2026-12-30 18:10 Asia/Shanghai == 10:10 UTC (on-time run).
ONTIME_NOW = datetime(2026, 12, 30, 10, 10, tzinfo=timezone.utc)


def _make_db(tmp_path, records):
    db = tmp_path / "stock_analysis.db"
    conn = sqlite3.connect(db)
    conn.execute(
        "CREATE TABLE analysis_history "
        "(id INTEGER PRIMARY KEY, code TEXT, created_at DATETIME)"
    )
    conn.executemany(
        "INSERT INTO analysis_history (code, created_at) VALUES (?, ?)",
        records,
    )
    conn.commit()
    conn.close()
    return str(db)


def _recent(code, hours_ago=7):
    ts = (DELAYED_NOW - timedelta(hours=hours_ago)).replace(tzinfo=None)
    return (code, ts.isoformat(sep=" "))


def test_delayed_schedule_all_covered_skips(tmp_path):
    db = _make_db(tmp_path, [_recent(c) for c in
                             ["09926.HK", "09992.HK", "RKLB", "GOOGL", "000568"]])
    assert should_skip_delayed_schedule_run(
        db, CODES, event_name="schedule", now_utc=DELAYED_NOW) is True


def test_dispatch_never_gated(tmp_path):
    db = _make_db(tmp_path, [_recent(c) for c in CODES])
    assert should_skip_delayed_schedule_run(
        db, CODES, event_name="workflow_dispatch", now_utc=DELAYED_NOW) is False


def test_ontime_schedule_not_gated(tmp_path):
    db = _make_db(tmp_path, [_recent(c) for c in CODES])
    assert should_skip_delayed_schedule_run(
        db, CODES, event_name="schedule", now_utc=ONTIME_NOW) is False


def test_partial_coverage_runs(tmp_path):
    db = _make_db(tmp_path, [_recent(c) for c in CODES[:4]])
    assert should_skip_delayed_schedule_run(
        db, CODES, event_name="schedule", now_utc=DELAYED_NOW) is False


def test_stale_records_run(tmp_path):
    db = _make_db(tmp_path, [_recent(c, hours_ago=24) for c in CODES])
    assert should_skip_delayed_schedule_run(
        db, CODES, event_name="schedule", now_utc=DELAYED_NOW) is False


def test_missing_db_fails_open(tmp_path):
    assert should_skip_delayed_schedule_run(
        str(tmp_path / "nope.db"), CODES,
        event_name="schedule", now_utc=DELAYED_NOW) is False


def test_empty_expected_fails_open(tmp_path):
    db = _make_db(tmp_path, [_recent(c) for c in CODES])
    assert should_skip_delayed_schedule_run(
        db, [], event_name="schedule", now_utc=DELAYED_NOW) is False

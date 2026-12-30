# -*- coding: utf-8 -*-
"""Dedup gate for delayed GitHub Actions ``schedule`` runs (fork-local).

The fork's 18:08 (Asia/Shanghai) cron is frequently created many hours
late by GitHub's schedule queue, after the 18:30 workflow_dispatch
fallback already analyzed and pushed the same day's data.  This gate
lets such a delayed schedule run skip analysis + notification when the
restored analysis database already holds a recent record for every
stock this run would analyze.

All three conditions must hold to skip (fail-open otherwise):

1. Trigger is ``schedule`` (``GITHUB_EVENT_NAME``); workflow_dispatch
   (the 18:30 fallback and manual reruns) is never gated.
2. Current Asia/Shanghai time is outside the normal evening window
   (17:30-20:30), i.e. the run started clearly later than scheduled.
3. ``analysis_history`` has a record within the last 18 hours for
   every expected stock code (after trading-day filtering).

Any error (missing/corrupt DB, unknown schema, empty code list)
returns ``skip=False`` so a run is never lost to this gate.
"""

import logging
import os
import re
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable, Optional

logger = logging.getLogger(__name__)

# Normal window around the 18:08 Asia/Shanghai cron, in minutes of day.
_WINDOW_START_MIN = 17 * 60 + 30
_WINDOW_END_MIN = 20 * 60 + 30
_LOOKBACK = timedelta(hours=18)
_SHANGHAI = timezone(timedelta(hours=8))


def _normalize_code(code: str) -> str:
    text = str(code or "").strip().upper()
    text = re.sub(r"\.(HK|SH|SZ|SS)$", "", text)
    text = re.sub(r"^(HK|SH|SZ)(?=\d)", "", text)
    if text.isdigit():
        text = text.lstrip("0") or "0"
    return text


def _outside_normal_window(now_utc: datetime) -> bool:
    local = now_utc.astimezone(_SHANGHAI)
    minute = local.hour * 60 + local.minute
    return not (_WINDOW_START_MIN <= minute <= _WINDOW_END_MIN)


def should_skip_delayed_schedule_run(
    database_path: str,
    expected_codes: Iterable[str],
    *,
    event_name: Optional[str] = None,
    now_utc: Optional[datetime] = None,
) -> bool:
    """Return True only when all three dedup conditions hold."""
    try:
        if event_name is None:
            event_name = os.environ.get("GITHUB_EVENT_NAME", "")
        if event_name != "schedule":
            return False

        expected = {_normalize_code(c) for c in expected_codes}
        expected.discard("")
        if not expected:
            return False

        now = now_utc or datetime.now(timezone.utc)
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        if not _outside_normal_window(now):
            return False

        db_file = Path(database_path)
        if not db_file.is_file():
            return False

        # analysis_history.created_at is written with naive local time;
        # on the Actions runner that is UTC, matching this cutoff.
        cutoff = (now - _LOOKBACK).replace(tzinfo=None).isoformat(sep=" ")
        uri = f"file:{db_file.resolve()}?mode=ro"
        with sqlite3.connect(uri, uri=True, timeout=5) as conn:
            rows = conn.execute(
                "SELECT DISTINCT code FROM analysis_history "
                "WHERE created_at >= ?",
                (cutoff,),
            ).fetchall()
        covered = {_normalize_code(row[0]) for row in rows}
        if expected.issubset(covered):
            logger.info(
                "Delayed schedule run dedup: all %d expected stocks "
                "already analyzed within 18h (%s); skipping analysis "
                "and notification.",
                len(expected),
                ", ".join(sorted(expected)),
            )
            return True
        logger.info(
            "Delayed schedule run dedup: only %d/%d expected stocks "
            "have recent records; running to fill the gap.",
            len(expected & covered),
            len(expected),
        )
        return False
    except Exception as exc:  # fail-open: never lose a run to the gate
        logger.warning("Delayed schedule dedup check failed open: %s", exc)
        return False

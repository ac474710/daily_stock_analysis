# -*- coding: utf-8 -*-
"""Regression: abandoned fundamental fetch must not hang process exit.

2026-12-28 CI run 52275673222 finished analysis at 18:54 but the
process stayed alive until the 60-minute job timeout cancelled it:
fundamental candidates abandoned after their hard timeout ran on
non-daemon ThreadPoolExecutor threads, which concurrent.futures joins
at interpreter shutdown.
"""
import sys
import threading
import time
import types

import pytest

from data_provider.fundamental_adapter import AkshareFundamentalAdapter


def test_timed_out_candidate_worker_is_daemon(monkeypatch):
    fake_ak = types.ModuleType("akshare")

    def _hang():
        time.sleep(30)

    fake_ak.stock_hang = _hang
    monkeypatch.setitem(sys.modules, "akshare", fake_ak)

    adapter = AkshareFundamentalAdapter()
    started = time.time()
    df, func_name, errors = adapter._call_df_candidates(
        [("stock_hang", {})],
        candidate_timeout_seconds=0.2,
    )
    assert time.time() - started < 5
    assert df is None and func_name is None
    assert errors == ["stock_hang:Timeout"]
    lingering = [
        t for t in threading.enumerate()
        if t.name == "fundamental-fetch:stock_hang" and t.is_alive()
    ]
    assert lingering and all(t.daemon for t in lingering)


def test_exit_after_main_graceful_outside_github_actions(monkeypatch):
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    import main as main_module

    with pytest.raises(SystemExit) as excinfo:
        main_module._exit_after_main(3)
    assert excinfo.value.code == 3

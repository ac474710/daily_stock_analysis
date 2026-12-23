# -*- coding: utf-8 -*-
"""SERPAPI_ENABLED 开关：false 时临时移出搜索链，默认保持启用。"""
from unittest.mock import patch

from src.config import Config


def _load(env):
    with patch("src.config.setup_env"), patch.object(
        Config, "_parse_litellm_yaml", return_value=[]
    ), patch.dict("os.environ", env, clear=True):
        return Config._load_from_env()


def test_serpapi_enabled_by_default():
    cfg = _load({"SERPAPI_API_KEYS": "key1,key2"})
    assert cfg.serpapi_keys == ["key1", "key2"]


def test_serpapi_disabled_clears_keys():
    cfg = _load({"SERPAPI_API_KEYS": "key1,key2", "SERPAPI_ENABLED": "false"})
    assert cfg.serpapi_keys == []


def test_serpapi_explicit_true_keeps_keys():
    cfg = _load({"SERPAPI_API_KEYS": "key1", "SERPAPI_ENABLED": "true"})
    assert cfg.serpapi_keys == ["key1"]

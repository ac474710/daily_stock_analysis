import pytest

from src.llm.response_content import (
    strip_leading_dlnew_promo,
    strip_leading_think_wrapper,
)


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        (
            "<THINK>internal reasoning</THINK>\n{\"status\":\"ok\"}",
            '{"status":"ok"}',
        ),
        (
            '{"summary":"literal <think>text</think>"}',
            '{"summary":"literal <think>text</think>"}',
        ),
        (
            "prefix <think>internal reasoning</think>{\"status\":\"ok\"}",
            "prefix <think>internal reasoning</think>{\"status\":\"ok\"}",
        ),
        (
            "<think>unclosed reasoning{\"status\":\"ok\"}",
            "<think>unclosed reasoning{\"status\":\"ok\"}",
        ),
    ],
)
def test_strip_leading_think_wrapper_is_anchored_and_fail_closed(
    response: str,
    expected: str,
) -> None:
    assert strip_leading_think_wrapper(response) == expected


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        (
            "[dl.new] Invite a friend: https://dl.new/invite/abc\n{\"status\":\"ok\"}",
            '{"status":"ok"}',
        ),
        (
            "[DL.NEW] promo line\n[dl.new] another promo\nanswer",
            "answer",
        ),
        (
            "[dl.new] promo only, no answer",
            "",
        ),
        (
            "answer mentioning [dl.new] inline stays",
            "answer mentioning [dl.new] inline stays",
        ),
        (
            '{"summary":"[dl.new] inside json stays"}',
            '{"summary":"[dl.new] inside json stays"}',
        ),
    ],
)
def test_strip_leading_dlnew_promo_is_anchored(response: str, expected: str) -> None:
    assert strip_leading_dlnew_promo(response) == expected


def test_think_wrapper_strips_dlnew_promo_around_it() -> None:
    response = "[dl.new] invite line\n<think>reasoning</think>\n{\"status\":\"ok\"}"
    assert strip_leading_think_wrapper(response) == '{"status":"ok"}'

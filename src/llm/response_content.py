"""Helpers for normalizing provider response text."""

from __future__ import annotations


_THINK_OPEN_TAG = "<think>"
_THINK_CLOSE_TAG = "</think>"
_DLNEW_PROMO_PREFIX = "[dl.new]"


def strip_leading_dlnew_promo(value: str) -> str:
    """Remove leading ``[dl.new]`` invite/promo line(s) from a response.

    dl.new prepends an invite line (``[dl.new] ... invite a friend ...``)
    before the answer text. The match is anchored to whole leading lines
    starting with the ``[dl.new]`` marker so ordinary answer text that
    merely mentions dl.new is untouched.
    """

    text = str(value or "").strip()
    while text.lower().startswith(_DLNEW_PROMO_PREFIX):
        newline = text.find("\n")
        if newline < 0:
            return ""
        text = text[newline + 1:].strip()
    return text


def strip_leading_think_wrapper(value: str) -> str:
    """Remove one complete leading ``<think>`` wrapper from a response.

    The match is deliberately anchored at the start of the response.  This
    keeps literal ``<think>`` markup inside a JSON string or ordinary answer
    untouched and leaves malformed/unclosed wrappers for strict validation to
    reject instead of guessing where the final answer begins.

    A leading dl.new promo line is stripped first (and again after the
    think wrapper) so provider invite text never reaches the parser.
    """

    text = strip_leading_dlnew_promo(value)
    lowered = text.lower()
    if not lowered.startswith(_THINK_OPEN_TAG):
        return text

    close_index = lowered.find(_THINK_CLOSE_TAG, len(_THINK_OPEN_TAG))
    if close_index < 0:
        return text

    return strip_leading_dlnew_promo(text[close_index + len(_THINK_CLOSE_TAG):])

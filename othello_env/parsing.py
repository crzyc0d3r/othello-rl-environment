"""Parsing helpers for the policy's turn format.

The policy must respond with a `<think>` section followed by a `<move>` tag,
which forces it to reason through the position before committing to a move,
e.g.:

    <think>The corner at h1 is open and taking it secures a stable disc...</think>
    <move>h1</move>

These helpers are pure functions (no framework dependency) so they're easy to
unit test and reuse from both the environment loop and the reward functions.
"""

from __future__ import annotations

import re

_MOVE_RE = re.compile(r"<move>\s*(.*?)\s*</move>", re.IGNORECASE | re.DOTALL)
_THINK_RE = re.compile(r"<think>\s*(.*?)\s*</think>", re.IGNORECASE | re.DOTALL)


def extract_move(text: str) -> str | None:
    """Return the raw contents of the last <move>...</move> tag, or None."""
    matches = _MOVE_RE.findall(text or "")
    if not matches:
        return None
    return matches[-1].strip()


def has_think_tag(text: str) -> bool:
    return bool(_THINK_RE.search(text or ""))


def has_move_tag(text: str) -> bool:
    return bool(_MOVE_RE.search(text or ""))


def is_well_formatted(text: str) -> bool:
    """True if the response has both a <think> and a <move> section, with
    <think> appearing before <move> (the format the policy is instructed to
    follow)."""
    think_match = _THINK_RE.search(text or "")
    move_match = _MOVE_RE.search(text or "")
    if not think_match or not move_match:
        return False
    return think_match.start() < move_match.start()

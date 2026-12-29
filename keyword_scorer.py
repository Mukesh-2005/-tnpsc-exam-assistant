#!/usr/bin/env python3
"""
Free, deterministic evaluation scorer — no LLM call, no API cost.

Checks a generated answer against the curated "required facts" for its
question (see answer_keys.py). A fact is a list of acceptable alternative
substrings; the answer is correct only if every fact has at least one
alternative present.

Pure-numeric facts (e.g. "90", "26.5", "8%") are matched with digit-boundary
checks rather than plain substring search — every generated answer in this
project ends with a source citation like "(Source: 04_2024_GRP1_ENG_.pdf)",
and a bare "4" or "2" would otherwise false-match against those citation
digits regardless of whether the actual content answered correctly.
"""

import re

_NUMERIC_RE = re.compile(r'^[\d.%]+$')


def _normalize(text: str) -> str:
    return re.sub(r'\s+', ' ', text.lower()).strip()


def _contains(haystack_norm: str, needle: str) -> bool:
    needle_norm = needle.lower().strip()
    if _NUMERIC_RE.match(needle_norm):
        pattern = r'(?<!\d)' + re.escape(needle_norm) + r'(?!\d)'
        return re.search(pattern, haystack_norm) is not None
    return needle_norm in haystack_norm


def is_correct(generated: str, required_facts: list) -> bool:
    """required_facts: list of facts, each a list of acceptable alternatives.
    Correct iff every fact has at least one alternative present in `generated`."""
    norm = _normalize(generated)
    return all(any(_contains(norm, alt) for alt in fact) for fact in required_facts)


def score(q_id: int, generated: str, answer_keys: dict):
    """Returns (is_correct: bool, ocr_gated: bool) for a question's generated answer."""
    entry = answer_keys.get(q_id)
    if entry is None:
        raise KeyError(f"No curated answer key for Q_ID {q_id}")
    return is_correct(generated, entry["required"]), entry["ocr_gated"]

"""Citation parsing and grounding checks on generated answers (pure Python, no deps)."""
from __future__ import annotations

import re

NOT_FOUND_MESSAGE = "I could not find this information in the provided documents."

_CITATION_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")  # [1]  [2, 3]
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def extract_citation_numbers(answer: str) -> list[int]:
    """Unique citation numbers in order of first appearance: '[2] ... [1, 2]' -> [2, 1]."""
    seen: list[int] = []
    for match in _CITATION_RE.finditer(answer):
        for part in match.group(1).split(","):
            n = int(part.strip())
            if n not in seen:
                seen.append(n)
    return seen


def is_abstention(answer: str) -> bool:
    """True if the model declined to answer (the prompt asks for an exact sentence)."""
    return NOT_FOUND_MESSAGE.lower().rstrip(".") in answer.lower()


def citation_coverage(answer: str) -> float:
    """Share of factual sentences that carry at least one [n] citation.

    Short fragments (headings, list labels under 4 words) are ignored.
    Returns 1.0 for an abstention or an empty answer.
    """
    if is_abstention(answer):
        return 1.0
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(answer) if len(s.split()) >= 4]
    if not sentences:
        return 1.0
    cited = sum(1 for s in sentences if _CITATION_RE.search(s))
    return cited / len(sentences)

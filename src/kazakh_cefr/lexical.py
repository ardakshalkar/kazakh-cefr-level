"""Word-level CEFR lookup and vocabulary-based sentence difficulty."""

from __future__ import annotations

import re
from typing import Any

from .data import LEVEL_ORDER, ORDER_TO_LEVEL, frequency_dictionary, lexicon

WORD_RE = re.compile(r"[a-zA-Zа-яА-ЯёЁәғқңөұүһіӘҒҚҢӨҰҮҺІ\-]+")


def tokenize(text: str) -> list[str]:
    """Lower-cased word tokens (Cyrillic Kazakh + Latin letters and hyphens)."""
    return [w.lower().strip("-") for w in WORD_RE.findall(text) if w.strip("-")]


def word_info(word: str) -> dict[str, Any] | None:
    """Everything known about a word form.

    Combines the curated lexicon (lemma, Kazakh POS) with the multi-domain
    frequency list (rank, ppm, per-domain usage counts). Returns None if the
    form occurs in neither.
    """
    w = word.lower()
    lex = lexicon().get(w)
    freq = frequency_dictionary().get(w)
    if lex is None and freq is None:
        return None
    info: dict[str, Any] = {"word": w}
    if freq is not None:
        info.update(freq)
    if lex is not None:
        info["lemma"] = lex.get("lemma")
        info["pos"] = lex.get("pos")
        info["lexicon_level"] = lex.get("level")
        info["level_rule"] = lex.get("rule")
        info.setdefault("level", lex.get("level"))
    return info


def word_level(word: str, unknown: str = "C1") -> str:
    """CEFR level of a word form; `unknown` is returned for unseen forms.

    Uses the multi-domain frequency list (the same source used to label the
    sentence dataset), falling back to the curated lexicon.
    """
    w = word.lower()
    freq = frequency_dictionary().get(w)
    if freq is not None:
        return freq["level"]
    lex = lexicon().get(w)
    if lex is not None:
        return lex["level"]
    return unknown


def lexical_level(text: str) -> dict[str, Any]:
    """Vocabulary-driven level of a sentence or passage.

    A single C1/C2 word sets the floor at that level; otherwise the mean word
    level is banded (A2 > 1.4, B1 > 2.2, B2 > 3.2).
    """
    words = tokenize(text)
    if not words:
        return {"level": "A1", "max_word_level": "A1", "avg_level_score": 0.0, "words": []}
    detail = [{"word": w, "level": word_level(w)} for w in words]
    scores = [LEVEL_ORDER[d["level"]] for d in detail]
    max_score = max(scores)
    avg = sum(scores) / len(scores)
    if max_score >= 5:
        level = ORDER_TO_LEVEL[max_score]
    elif avg > 3.2:
        level = "B2"
    elif avg > 2.2:
        level = "B1"
    elif avg > 1.4:
        level = "A2"
    else:
        level = "A1"
    return {
        "level": level,
        "max_word_level": ORDER_TO_LEVEL[max_score],
        "avg_level_score": round(avg, 2),
        "words": detail,
    }

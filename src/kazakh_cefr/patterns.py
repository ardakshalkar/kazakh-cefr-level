"""Query the corpus-derived POS pattern profile.

The profile was computed from 5,458,872 UD-parsed sentences (57.3M content
tokens) and contains sentence-start/end UPOS distributions, the most common
whole-sentence UPOS patterns, UPOS bigrams and transition probabilities, and
morphology-aware bigrams.
"""

from __future__ import annotations

import math
from typing import Any, Iterable

from .data import grammar_profile


def top_patterns(n: int = 20, short_only: bool = False) -> list[dict[str, Any]]:
    """Most frequent whole-sentence UPOS patterns, e.g. "NOUN + NOUN + VERB"."""
    key = "top_short_upos_patterns_len_le_6" if short_only else "top_sentence_upos_patterns"
    return grammar_profile()[key][:n]


def pattern_frequency(pattern: str | Iterable[str]) -> dict[str, Any] | None:
    """Count and % of sentences with exactly this UPOS pattern, if it is in the profile."""
    if not isinstance(pattern, str):
        pattern = " + ".join(pattern)
    for entry in grammar_profile()["top_sentence_upos_patterns"]:
        if entry["pattern"] == pattern:
            return entry
    return None


def start_distribution() -> dict[str, float]:
    """UPOS -> share of sentences starting with it (0..1)."""
    return {x["tag"]: x["pct"] / 100 for x in grammar_profile()["sentence_starts"]["upos"]}


def end_distribution() -> dict[str, float]:
    """UPOS -> share of sentences ending with it (0..1)."""
    return {x["tag"]: x["pct"] / 100 for x in grammar_profile()["sentence_ends"]["upos"]}


def transition_prob(prev_upos: str, next_upos: str) -> float:
    """P(next UPOS | previous UPOS) within a sentence (punctuation excluded)."""
    return grammar_profile()["upos_transition_probabilities"].get(prev_upos, {}).get(next_upos, {}).get("prob", 0.0)


def score_upos_sequence(upos: list[str]) -> dict[str, Any]:
    """How typical a UPOS sequence is: start/end probability and mean bigram log-prob."""
    if not upos:
        return {"start_prob": 0.0, "end_prob": 0.0, "mean_bigram_logp": None, "rare_bigrams": []}
    starts, ends = start_distribution(), end_distribution()
    logps, rare = [], []
    for a, b in zip(upos, upos[1:]):
        p = transition_prob(a, b)
        logps.append(math.log(max(p, 1e-6)))
        if p < 0.002:
            rare.append((a, b, p))
    return {
        "pattern": " + ".join(upos),
        "start_prob": starts.get(upos[0], 0.0),
        "end_prob": ends.get(upos[-1], 0.0),
        "mean_bigram_logp": round(sum(logps) / len(logps), 3) if logps else None,
        "rare_bigrams": rare,
        "pattern_frequency": pattern_frequency(upos),
    }

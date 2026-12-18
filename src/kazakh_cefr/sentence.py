"""Sentence-level CEFR detection: morphological complexity moderated by vocabulary.

This is the exact scoring used to label `data/sentence_levels_features.csv.gz`.
"""

from __future__ import annotations

import re
from typing import Any

from .data import LEVEL_ORDER, frequency_dictionary

PLURALS = ("лар", "лер", "дар", "дер", "тар", "тер")
SIMPLE_PAST = (
    "ды", "ді", "ты", "ті",
    "дым", "дім", "тың", "тің",
    "дық", "дік", "тық", "тік",
    "дыңыз", "діңіз", "тыңыз", "тіңіз",
    "дымыз", "діміз", "тымыз", "тіміз",
)
BASIC_CASE = (
    "ны", "ні", "ды", "ді", "ты", "ті",
    "ға", "ге", "қа", "ке",
    "на", "не", "да", "де", "та", "те",
)
CONDITIONAL = ("са", "се", "сам", "сем", "саң", "сең", "сақ", "сек", "саңыз", "сеңіз")
CONVERB_P = ("ып", "іп", "п")
ABSTRACT_NOUN = ("лық", "лік", "дық", "дік", "тық", "тік")
COMPLEX_CONVERB = ("ғандықтан", "гендіктен", "қандықтан", "кендіктен", "атындықтан", "етіндіктен")

# Morphological score -> level cut-offs (upper bounds, exclusive).
THRESHOLDS = ((13, "A1"), (20, "A2"), (30, "B1"), (42, "B2"), (55, "C1"))

# Domains in which short sentences of basic words are capped at A1/A2.
SPOKEN_DOMAINS = ("subtitles", "a1_a2_readers", "conversational")


def _is_participle(w: str) -> bool:
    for p in ("ған", "ген", "қан", "кен"):
        pos = w.find(p)
        if pos != -1 and len(w) - pos <= 8:
            return True
    return False


def _is_nominalization(w: str) -> bool:
    pos = w.find("у")
    if pos != -1 and len(w) - pos <= 8:
        rem = w[pos + 1:]
        if not rem or rem in ("ы", "і", "ын", "ін", "ына", "іне", "ында", "інде", "ынан", "інен", "шылық", "шілік"):
            return True
    return False


def _words(sentence: str) -> list[str]:
    out = []
    for w in sentence.split():
        w = re.sub(r"^[^\w]+|[^\w]+$", "", w)
        if w:
            out.append(w)
    return out


def analyze_sentence(sentence: str, domain: str | None = None) -> dict[str, Any] | None:
    """Score one Kazakh sentence.

    Args:
        sentence: raw sentence text.
        domain: optional register. Pass "conversational", "subtitles" or
            "a1_a2_readers" for spoken/learner text: short sentences (<= 6 words)
            made only of A1/A2 words are then capped at A1/A2.

    Returns:
        dict with `level`, `score` and the morphological feature ratios, or
        None for sentences shorter than 3 words.
    """
    words = _words(sentence)
    n = len(words)
    if n < 3:
        return None

    vocab = frequency_dictionary()
    avg_word_len = sum(len(w) for w in words) / n
    stats = dict.fromkeys(
        ("plural", "simple_past", "basic_case", "conditional", "converb_p",
         "participle_gan", "abstract_noun", "nominalization_u", "complex_converb"), 0)
    lex_scores: list[int] = []

    for w in words:
        wl = w.lower()
        if wl.endswith(PLURALS): stats["plural"] += 1
        if wl.endswith(SIMPLE_PAST): stats["simple_past"] += 1
        if wl.endswith(BASIC_CASE): stats["basic_case"] += 1
        if wl.endswith(CONDITIONAL): stats["conditional"] += 1
        if wl.endswith(CONVERB_P): stats["converb_p"] += 1
        if wl.endswith(ABSTRACT_NOUN): stats["abstract_noun"] += 1
        if wl.endswith(COMPLEX_CONVERB): stats["complex_converb"] += 1
        if _is_participle(wl): stats["participle_gan"] += 1
        if _is_nominalization(wl): stats["nominalization_u"] += 1
        entry = vocab.get(wl)
        lex_scores.append(LEVEL_ORDER.get(entry["level"], 3) if entry else 5)  # unknown word ~ C1

    r = {k: v / n for k, v in stats.items()}
    score = (
        n * 1.1
        + avg_word_len * 2.0
        + r["participle_gan"] * 25.0
        + r["converb_p"] * 15.0
        + r["abstract_noun"] * 20.0
        + r["nominalization_u"] * 20.0
        + r["complex_converb"] * 30.0
        + r["conditional"] * 10.0
        - r["simple_past"] * 2.0
    )
    morph_level = next((lvl for cut, lvl in THRESHOLDS if score < cut), "C2")

    avg_lex = sum(lex_scores) / len(lex_scores)
    max_lex = max(lex_scores)
    if domain in SPOKEN_DOMAINS and n <= 6 and max_lex <= 2:
        level = "A1" if LEVEL_ORDER[morph_level] == 1 or avg_lex <= 1.5 else "A2"
    else:
        level = morph_level

    return {
        "level": level,
        "morph_level": morph_level,
        "score": round(score, 2),
        "word_count": n,
        "char_count": len(sentence),
        "avg_word_len": round(avg_word_len, 2),
        "avg_lexical_level": round(avg_lex, 2),
        "plural_ratio": round(r["plural"], 3),
        "case_ratio": round(r["basic_case"], 3),
        "past_ratio": round(r["simple_past"], 3),
        "converb_ratio": round(r["converb_p"], 3),
        "participle_ratio": round(r["participle_gan"], 3),
        "abstract_ratio": round(r["abstract_noun"], 3),
        "nominalization_ratio": round(r["nominalization_u"], 3),
        "complex_converb_ratio": round(r["complex_converb"], 3),
        "conditional_ratio": round(r["conditional"], 3),
    }


def split_sentences(text: str) -> list[str]:
    """Naive sentence splitter on . ! ? … followed by whitespace."""
    parts = re.split(r"(?<=[.!?…])\s+", text.strip())
    return [p for p in parts if p.strip()]


def detect_level(text: str, domain: str | None = None) -> dict[str, Any]:
    """Level of a passage: per-sentence levels plus the 75th-percentile level overall."""
    sents = []
    for s in split_sentences(text):
        res = analyze_sentence(s, domain)
        if res is not None:
            res["sentence"] = s
            sents.append(res)
    if not sents:
        return {"level": "A1", "sentences": []}
    ordered = sorted(LEVEL_ORDER[s["level"]] for s in sents)
    p75 = ordered[min(len(ordered) - 1, int(0.75 * len(ordered)))]
    level = next(lvl for lvl, i in LEVEL_ORDER.items() if i == p75)
    return {"level": level, "sentences": sents}

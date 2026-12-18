"""Loaders for the data files bundled with the package (cached after first use)."""

from __future__ import annotations

import csv
import gzip
import io
import json
import os
from functools import lru_cache
from typing import Any

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

LEVELS = ("A1", "A2", "B1", "B2", "C1", "C2")
LEVEL_ORDER = {lvl: i for i, lvl in enumerate(LEVELS, start=1)}
ORDER_TO_LEVEL = {i: lvl for lvl, i in LEVEL_ORDER.items()}


@lru_cache(maxsize=1)
def frequency_dictionary() -> dict[str, dict[str, Any]]:
    """Word form -> frequency entry from the multi-domain frequency list (~824k forms).

    Each entry has: rank, count, ppm, level, domain_dispersion, and per-domain counts.
    """
    path = os.path.join(DATA_DIR, "frequency_multidomain.csv.gz")
    vocab: dict[str, dict[str, Any]] = {}
    with gzip.open(path, "rt", encoding="utf-8", newline="") as fp:
        for row in csv.DictReader(fp):
            vocab[row["word"]] = {
                "rank": int(row["rank"]),
                "count": int(row["count"]),
                "ppm": float(row["ppm"]),
                "level": row["cefr_level"],
                "domain_dispersion": int(row["domain_dispersion"]),
                "books_count": int(row["books_count"]),
                "tv_news_count": int(row["tv_news_count"]),
                "subtitles_count": int(row["subtitles_count"]),
                "conversational_count": int(row["conversational_count"]),
                "spoken_audio_count": int(row["spoken_audio_count"]),
            }
    return vocab


@lru_cache(maxsize=1)
def lexicon() -> dict[str, dict[str, Any]]:
    """Curated lexicon of ~30k word forms -> lemma, Kazakh POS, CEFR level, rank, rule."""
    path = os.path.join(DATA_DIR, "lexicon.json.gz")
    with gzip.open(path, "rb") as fp:
        return json.load(io.TextIOWrapper(fp, encoding="utf-8"))


@lru_cache(maxsize=1)
def grammar_profile() -> dict[str, Any]:
    """Corpus-derived POS / morphology pattern profile (5.4M parsed sentences)."""
    path = os.path.join(DATA_DIR, "grammar_profile.json")
    with open(path, "r", encoding="utf-8") as fp:
        return json.load(fp)

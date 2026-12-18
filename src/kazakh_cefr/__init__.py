"""Kazakh CEFR level detection: word levels, sentence levels and POS patterns."""

from .data import LEVELS, frequency_dictionary, grammar_profile, lexicon
from .lexical import lexical_level, word_info, word_level
from .patterns import score_upos_sequence, top_patterns, transition_prob
from .sentence import analyze_sentence, detect_level

__version__ = "0.1.0"

__all__ = [
    "LEVELS",
    "analyze_sentence",
    "detect_level",
    "frequency_dictionary",
    "grammar_profile",
    "lexical_level",
    "lexicon",
    "score_upos_sequence",
    "top_patterns",
    "transition_prob",
    "word_info",
    "word_level",
]

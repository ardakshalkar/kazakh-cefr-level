import csv
import gzip
import os

from kazakh_cefr import (
    analyze_sentence,
    detect_level,
    lexical_level,
    score_upos_sequence,
    top_patterns,
    word_info,
    word_level,
)
from kazakh_cefr import grammar

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_word_level_and_info():
    assert word_level("бір") == "A1"
    info = word_info("деп")
    assert info["lemma"] == "де"
    assert info["rank"] == 3
    assert word_level("жоқсөзқазақшаемес") == "C1"  # unknown -> default


def test_sentence_levels_ordered():
    easy = analyze_sentence("Бала үйге келді.")
    hard = analyze_sentence(
        "Экономикалық дағдарыстың салдарынан кәсіпорындардың басым бөлігі "
        "өндірістік қуаттылықтарын қысқартуға мәжбүр болғандықтан, жұмыссыздық деңгейі айтарлықтай өсті."
    )
    assert easy["level"] in ("A1", "A2")
    assert hard["level"] in ("B2", "C1", "C2")
    assert hard["score"] > easy["score"]
    assert analyze_sentence("Сәлем!") is None  # < 3 words


def test_detect_level_passage():
    out = detect_level("Мен мектепке барамын. Анам үйде отыр. Біз бірге тамақ ішеміз.")
    assert out["level"] in ("A1", "A2")
    assert len(out["sentences"]) == 3


def test_lexical_level():
    assert lexical_level("Бала үйге келді.")["level"] in ("A1", "A2")


def test_patterns():
    assert top_patterns(1)[0]["pattern"] == "NOUN + VERB"
    s = score_upos_sequence(["NOUN", "NOUN", "VERB"])
    assert s["end_prob"] > 0.4 and s["pattern_frequency"]["count"] > 0


def test_grammar_check_tokens_without_parser():
    tokens = [
        {"id": 1, "form": "Бала", "lemma": "бала", "upos": "NOUN", "feats": "Case=Nom", "head": 3, "deprel": "nsubj"},
        {"id": 2, "form": "үйге", "lemma": "үй", "upos": "NOUN", "feats": "Case=Dat", "head": 3, "deprel": "obl"},
        {"id": 3, "form": "келді", "lemma": "кел", "upos": "VERB", "feats": "Mood=Ind|Tense=Past|VerbForm=Fin", "head": 0, "deprel": "root"},
        {"id": 4, "form": ".", "lemma": ".", "upos": "PUNCT", "feats": "", "head": 3, "deprel": "punct"},
    ]
    res = grammar.check_tokens(tokens, grammar.load_profile())
    assert res["is_cut"] is False
    cut = grammar.check_tokens(tokens[:2], grammar.load_profile())
    assert cut["is_valid"] is False


def test_dataset_levels_match_features():
    path = os.path.join(ROOT, "data", "sentence_levels_features.csv.gz")
    with gzip.open(path, "rt", encoding="utf-8") as fp:
        rows = list(csv.DictReader(fp))
    assert len(rows) == 35974
    assert {r["level"] for r in rows} == {"A1", "A2", "B1", "B2", "C1", "C2"}
    assert "sentence" not in rows[0]

"""Kazakh sentence completeness (truncation) and structural correctness checker.

Uses the corpus-derived grammar profile (bundled as `kazakh_cefr/data/grammar_profile.json`)
alongside Kazakh head-final (SOV) morphosyntactic rules.

Supports both:
  1. Pre-parsed CoNLL-U tokens (`check_tokens`)
  2. Raw Kazakh text via TurkicNLP (`build_pipeline`, `check_text`, CLI `--text` or `--file`)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from typing import Any


DEFAULT_PROFILE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "grammar_profile.json")

DANGLING_VERB_FORMS = {"Conv", "Inf", "Ger"}
DANGLING_CASES_NON_GEN = {"Acc", "Dat", "Abl", "Ins"}
DANGLING_UPOS = {"DET", "CCONJ", "SCONJ"}

PRON_1_2_GEN = {
    "біздің", "менің", "сенің", "сіздің", "сендердің", "сіздердің",
    "өзімнің", "өзіңнің", "өзіміздің", "өздеріңнің", "өздеріңіздің",
}
GEN_2SG_HOMONYMS = {"мұның", "бұның", "соның", "осының", "оның"}
PREDICATIVE_WORDS_2SG = {
    "не", "қалай", "кім", "қайсы", "дұрыс", "жөн", "бекер",
    "бәрібір", "рас", "қате", "ұят", "жақсы", "жаман",
}
AUX_SPATIAL_OR_POST = {
    "үшін", "туралы", "арқылы", "бойынша", "сайын", "сияқты", "секілді",
    "тәрізді", "қатар", "бірге", "кейін", "соң", "дейін", "шейін", "бері",
    "гөрі", "қарсы", "жуық", "таман", "орнына", "алдымен", "алдында",
    "алдына", "алдынан", "артында", "артына", "артынан", "ішінде", "ішіне",
    "ішінен", "үстінде", "үстіне", "үстінен", "астында", "астына", "астынан",
    "жанында", "жанына", "қасында", "қасына", "арасында", "арасына",
    "бойында", "бойымен", "маңында", "жөнінде", "жайлы", "жайында",
    "арқасында", "салдарынан",
}
POSS_DERIVED_OR_GERUND_RE = re.compile(
    r"(?:"
    r"(?:сы|сі|ым|ім|ымыз|іміз|мыз|міз|ыңыз|іңіз|ңыз|ңіз)"
    r"(?:дағы|дегі|тағы|тегі|дай|дей|тай|тей|ндай|ндей|"
    r"мен|бен|пен|нан|нен|дан|ден|тан|тен|ға|ге|қа|ке|"
    r"на|не|нда|нде|да|де|та|те|ды|ді|ты|ті|ны|ні|н|ның|нің|дың|дің|тың|тің)?"
    r"|(?:уы|уі|ғаны|гені|қаны|кені|атыны|етіні|йтыны|йтіні|ары|ері)"
    r"(?:дай|дей|ндай|ндей|нда|нде|на|не|н|нан|нен|мен|бен|пен)?"
    r"|(?:ым|ім|мыз|міз|ың|ің|ңыз|ңіз|сы|сі)(?:дағы|дегі|тағы|тегі)"
    r")$"
)
QUOTED_POSS_SUFFIX_RE = re.compile(r"[»\"”]-?(?:сы|сі|ы|і)(?:н|на|не|нда|нде|нан|нен)?$")
POSS_COPULA_RE = re.compile(r"(?:ы|і|сы|сі)(?:сыз|сіз|сың|сің|мын|мін|мыз|міз)$")
NOUN_BARE_POSS_RE = re.compile(r"(?:ы|і)(?:нда|нде|на|не|нан|нен|мен)?$")
NOUN_ADJ_EXCL_RE = re.compile(r"(?:дағы|дегі|тағы|тегі|лы|лі)(?:нда|нде|на|не|нан|нен|мен)?$")
COMMON_ADJ_ENDING_GI = {
    "соңғы", "алғашқы", "ішкі", "сыртқы", "жоғарғы",
    "төменгі", "кешкі", "күзгі", "қысқы", "жазғы", "көктемгі",
}

CLAUSE_BOUNDARY_PUNCT = set(",;:–—-«»\"“”()!?…")
SPEECH_VERBS_LEMMAS = {
    "де", "айт", "сұра", "қайыр", "үнде", "сыбырла",
    "айқайла", "айғайла", "дауыста", "күл", "жыла", "күрсін", "жауап",
    "ойла", "баста", "жалғастыр", "қос", "ескерт", "түсіндір",
}
DE_FORMS_PREFIX = (
    "деп", "деді", "дейді", "деген", "десе", "демек",
    "дей", "депті", "дедім", "дедің", "деуші", "десті",
)
POST_VERB_PARTICLES_MODALS = {
    "да", "де", "та", "те", "ма", "ме", "ба", "бе", "па", "пе", "ше",
    "ғой", "қой", "ау", "ай", "ші", "шы", "жоқ", "емес", "екен", "екем",
    "екенмін", "екенсің", "еді", "едім", "едің", "шығар", "болар", "керек",
    "тиіс", "мүмкін", "сияқты", "секілді", "тәрізді", "білем", "дейсің",
    "деймін", "боп", "болып", "мейлі",
}
VALID_INITIAL_ADV_MISTAGGED_ADP = {
    "кейін", "сосын", "бұрын", "әрі", "бері", "қарсы", "қатар", "бірге", "алдымен",
}
CND_ENDINGS = ("са", "се", "сам", "сем", "саң", "сең", "сақ", "сек", "саңыз", "сеңіз")
PART_FINITE_NOMINAL_ENDINGS = ("ған", "ген", "қан", "кен", "атын", "етін", "йтын", "йтін", "ушы", "уші")
CLITIC_PARTICLE_FORMS = {"ау", "ай", "ды", "ді", "ты", "ті", "ақ"}
PREDICATIVE_NONVERB_WORDS = {"керек", "бар", "жоқ", "екен", "тиіс", "мүмкін", "жөн", "дұрыс", "ем"}
DANGLING_POSTPOSITIONS = {
    "үшін", "дейін", "шейін", "арқылы", "қарай",
    "таман", "гөрі", "сайын", "кейін", "соң", "бері",
}
CLAUSE_RESET_CONNECTORS = {"да", "де", "та", "те", "және", "бірақ", "ал", "алайда", "немесе"}
SINGLE_UPPER_INITIAL_RE = re.compile(r"^[А-ЯӘІҢҒҮҰҚӨҺ]$")
DESIDERATIVE_STEM_RE = re.compile(r"(?:ғы|гі|қы|кі)(?:м|ң|сы|сі|мыз|міз|ңыз|ңіз)$")
EVIDENTIAL_PAST_ENDINGS = ("ыпты", "іпті", "пты", "пті")
MIS_INF_FINITE_ENDINGS = (
    "мын", "мін", "бын", "бін", "пын", "пін",
    "сың", "сің", "мыз", "міз", "быз", "біз", "пыз", "піз",
    "сыз", "сіз", "ды", "ді", "ты", "ті",
)
MIS_FIN_COND_PART_ENDINGS = (
    "са", "се", "сам", "сем", "саң", "сең", "сақ", "сек",
    "ған", "ген", "қан", "кен", "атын", "етін", "йтын", "йтін",
    "ар", "ер", "мас", "мес",
)
SUBCLAUSE_DEPRELS = {"acl", "acl:relcl", "amod", "advcl", "csubj", "ccomp", "parataxis"}
VALID_ADV_ENDINGS = {
    "ғана", "қана", "қалай", "қайда", "қашан", "қайдан", "неге",
    "әлі", "ерте", "кеш", "алыс", "жақын", "бекер", "бірге", "солай", "осылай",
}


def load_profile(profile_path: str = DEFAULT_PROFILE_PATH) -> dict[str, Any]:
    """Load the precomputed Kazakh sentence grammar profile JSON."""
    with open(profile_path, "r", encoding="utf-8") as fp:
        return json.load(fp)


def parse_feats(feats_str: str | None) -> dict[str, str]:
    """Parse a CoNLL-U FEATS string into a key->value dict."""
    if not feats_str or feats_str == "_":
        return {}
    result: dict[str, str] = {}
    for item in feats_str.split("|"):
        if "=" in item:
            k, v = item.split("=", 1)
            result[k] = v
    return result


def _has_poss_feat(tok: dict[str, Any]) -> bool:
    feats = parse_feats(tok.get("feats"))
    return ("Number[psor]" in feats) or ("Person[psor]" in feats)


def _is_3rd_person_poss(tok: dict[str, Any]) -> bool:
    feats = parse_feats(tok.get("feats"))
    if feats.get("Person[psor]") == "3":
        return True
    if "Number[psor]" in feats and feats.get("Person[psor]") not in {"1", "2"}:
        return True
    return False


def _looks_surface_poss_or_post(tok: dict[str, Any]) -> bool:
    if _has_poss_feat(tok) or tok.get("upos") == "ADP":
        return True
    form = tok.get("form", "")
    fl = form.lower()
    if " " in fl:
        # Merged multiword token (e.g., "баласы екенсің")
        return True
    if fl in AUX_SPATIAL_OR_POST or fl in {"ы", "і"}:
        return True
    if QUOTED_POSS_SUFFIX_RE.search(fl):
        return True
    clean = fl.strip("«»\"'()-–—")
    if len(clean) >= 4 and tok.get("upos") in {"NOUN", "PROPN", "ADJ", "VERB", "AUX", "PRON", "NUM"}:
        if POSS_DERIVED_OR_GERUND_RE.search(clean) or POSS_COPULA_RE.search(clean):
            return True
    if tok.get("upos") == "NOUN" and len(clean) >= 3 and clean not in COMMON_ADJ_ENDING_GI:
        if NOUN_BARE_POSS_RE.search(clean) and not NOUN_ADJ_EXCL_RE.search(clean):
            return True
    return False


def _has_unclosed_quote(tokens_slice: list[dict[str, Any]]) -> bool:
    text = " ".join(t.get("form", "") for t in tokens_slice)
    if text.count("«") > text.count("»"):
        return True
    if text.count("“") > text.count("”"):
        return True
    if text.count('"') % 2 == 1:
        return True
    return False


def _is_finite_predicate(tok: dict[str, Any]) -> bool:
    upos = tok.get("upos", "X")
    feats = parse_feats(tok.get("feats"))
    fl = tok.get("form", "").lower()
    if upos in {"VERB", "AUX"} and feats.get("VerbForm") == "Fin":
        return True
    if feats.get("VerbForm") == "Ger" and (
        feats.get("Case") == "Nom" or (feats.get("Case") == "Loc" and fl.endswith(("уда", "уде")))
    ):
        return True
    if fl in PREDICATIVE_NONVERB_WORDS or fl in {"дейді", "деді"}:
        return True
    return False


def _is_speech_verb(tok: dict[str, Any]) -> bool:
    lemma = tok.get("lemma", "").lower()
    fl = tok.get("form", "").lower()
    return lemma in SPEECH_VERBS_LEMMAS or fl.startswith(DE_FORMS_PREFIX)


def _find_raw_index(tok: dict[str, Any], all_tokens: list[dict[str, Any]]) -> int:
    tok_id = tok.get("id")
    for idx, rt in enumerate(all_tokens):
        if rt is tok or (tok_id is not None and rt.get("id") == tok_id):
            return idx
    return -1


def _has_unclosed_quote_split(
    raw_before: list[dict[str, Any]],
    raw_after: list[dict[str, Any]],
    raw_tokens: list[dict[str, Any]],
) -> bool:
    """Return True if a colon or opening quote immediately follows Genitive and stays unclosed."""
    if not _has_unclosed_quote(raw_tokens):
        return False

    near_punct: list[dict[str, Any]] = []
    for rt in raw_after[:3]:
        if rt.get("upos") == "PUNCT" or any(q in rt.get("form", "") for q in ("«", "“", '"', ":")):
            near_punct.append(rt)
        else:
            break
    if not near_punct:
        return False

    near_forms = [rt.get("form", "") for rt in near_punct]
    all_after_text = " ".join(rt.get("form", "") for rt in raw_after)
    before_text = " ".join(rt.get("form", "") for rt in raw_before)

    has_open_guillemet = any("«" in f for f in near_forms)
    if has_open_guillemet and "»" not in all_after_text:
        return True

    has_open_curly = any("“" in f for f in near_forms)
    if has_open_curly and "”" not in all_after_text:
        return True

    has_straight_q = any('"' in f for f in near_forms) and (before_text.count('"') % 2 == 0)
    if has_straight_q and (all_after_text.count('"') % 2 == 1):
        return True

    if ":" in near_forms and not ("»" in all_after_text or "”" in all_after_text):
        if has_open_guillemet or has_open_curly or len(raw_after) <= 4:
            return True

    return False


def classify_genitive(
    tok_content_idx: int,
    content_tokens: list[dict[str, Any]],
    all_tokens: list[dict[str, Any]] | None = None,
) -> str | None:
    """Classify a Case=Gen token as valid (None) or one of 3 specific Genitive problem subtypes."""
    tok = content_tokens[tok_content_idx]
    fl = tok.get("form", "").lower()
    following = content_tokens[tok_content_idx + 1 :]
    preceding = content_tokens[:tok_content_idx]
    raw_tokens = all_tokens if all_tokens is not None else content_tokens
    raw_idx = _find_raw_index(tok, raw_tokens)
    raw_before = raw_tokens[:raw_idx] if raw_idx >= 0 else preceding
    raw_after = raw_tokens[raw_idx + 1 :] if raw_idx >= 0 else following

    # Check quote-split BEFORE scanning tokens inside an unclosed quote
    if raw_after and _has_unclosed_quote_split(raw_before, raw_after, raw_tokens):
        return "Genitive split by quote"

    # Valid 1 & 4: explicit Person[psor]/Number[psor], ADP, surface possessive, spatial noun, merged token
    if any(_looks_surface_poss_or_post(nxt) for nxt in following):
        return None

    # Valid 2: 1st/2nd-person pronoun possessive suffix omission (e.g. "біздің взводта")
    if fl in PRON_1_2_GEN and tok_content_idx < len(content_tokens) - 1:
        return None

    # Valid 3: 2nd-person singular possessed demonstrative homonym (e.g. "мұның қалай?")
    if fl in GEN_2SG_HOMONYMS and any(
        nxt.get("form", "").lower() in PREDICATIVE_WORDS_2SG for nxt in following[:3]
    ):
        return None

    # Valid 5: Inverted (postposed) 3rd-person Genitive in the same clause
    if fl not in PRON_1_2_GEN:
        for prev in reversed(preceding):
            if _is_3rd_person_poss(prev):
                prev_raw_idx = _find_raw_index(prev, raw_tokens)
                between = raw_tokens[prev_raw_idx + 1 : raw_idx] if (prev_raw_idx >= 0 and raw_idx >= 0) else []
                between_text = " ".join(bt.get("form", "") for bt in between)
                if not any(ch in between_text for ch in ("«", "“", ":")):
                    return None
                break

    if tok_content_idx == len(content_tokens) - 1:
        return "Genitive cut at sentence end"

    return "Genitive unresolved in clause"


def detect_truncation(
    content_tokens: list[dict[str, Any]],
    all_tokens: list[dict[str, Any]] | None = None,
) -> tuple[bool, list[str]]:
    """Detect if a sentence appears cut off mid-sentence."""
    if not content_tokens:
        return True, ["Empty sentence (no content tokens)"]

    raw_tokens = all_tokens if all_tokens is not None else content_tokens
    reasons: list[str] = []
    last = content_tokens[-1]
    last_upos = last.get("upos", "X")
    last_feats = parse_feats(last.get("feats"))
    last_form = last.get("form", "")
    last_fl = last_form.lower()

    verb_form = last_feats.get("VerbForm")
    mood = last_feats.get("Mood")
    case = last_feats.get("Case")

    # Single uppercase Cyrillic letter at end of multi-word sentence -> abbreviation split (e.g. "Жоғарыда айтылған Е")
    is_all_caps = len(content_tokens) >= 2 and all(t.get("form", "").isupper() for t in content_tokens[:-1])
    last_raw_form = raw_tokens[-1].get("form", "").strip() if raw_tokens else ""
    has_initial_split = False
    if len(content_tokens) >= 2 and not is_all_caps and SINGLE_UPPER_INITIAL_RE.match(last_form.strip()):
        reasons.append(f"Abbreviation split at initial '{last_form}'")
        has_initial_split = True
    elif len(raw_tokens) >= 3 and not is_all_caps and raw_tokens[-1] is not last and SINGLE_UPPER_INITIAL_RE.match(last_raw_form):
        reasons.append(f"Abbreviation split at initial '{last_raw_form}'")
        has_initial_split = True

    unclosed_quote = _has_unclosed_quote(raw_tokens)
    ends_with_colon = last_raw_form == ":" and not unclosed_quote
    ends_with_terminal = last_raw_form in {".", "!", "?", "…", "..."}
    starts_with_dash = bool(raw_tokens) and raw_tokens[0].get("form", "").strip() in {"–", "—", "-"}
    short_dialogue_reply = starts_with_dash and ends_with_terminal and len(content_tokens) <= 4 and not unclosed_quote

    # Check if an earlier finite predicate governs a short post-verbal inversion
    last_pred_idx = -1
    for idx in range(len(content_tokens) - 1):
        if _is_finite_predicate(content_tokens[idx]):
            last_pred_idx = idx
    has_recent_pred = False
    if last_pred_idx >= 0 and not unclosed_quote:
        dist = (len(content_tokens) - 1) - last_pred_idx
        pred_tok = content_tokens[last_pred_idx]
        pred_raw_idx = _find_raw_index(pred_tok, raw_tokens)
        after_pred_raw = raw_tokens[pred_raw_idx + 1 :] if pred_raw_idx >= 0 else []
        dash_idx = next((idx for idx, rt in enumerate(after_pred_raw) if rt.get("form", "").strip() in {"–", "—"}), -1)
        if dash_idx < 0:
            if dist <= 4 or _is_speech_verb(pred_tok):
                has_recent_pred = True
            elif last_fl == "деп" and dist <= 6 and any(q in " ".join(rt.get("form", "") for rt in after_pred_raw) for q in ("»", "”", '"')):
                has_recent_pred = True
        else:
            after_dash_content = [rt for rt in after_pred_raw[dash_idx + 1 :] if rt.get("upos") != "PUNCT"]
            if last_fl.startswith("деп") or (len(after_dash_content) <= 2 and not any(_is_finite_predicate(rt) for rt in after_dash_content)):
                has_recent_pred = True

    skip_dangling_end = ends_with_colon or short_dialogue_reply

    if not skip_dangling_end:
        is_surface_finite = (
            last_fl.endswith(EVIDENTIAL_PAST_ENDINGS)
            or (verb_form == "Inf" and last_fl.endswith(MIS_INF_FINITE_ENDINGS))
        )
        is_nominal_gerund = (
            verb_form == "Ger"
            and len(content_tokens) >= 2
            and (case == "Nom" or _has_poss_feat(last) or (case == "Loc" and last_fl.endswith(("уда", "уде"))))
        )
        post_verbal_converb = has_recent_pred and last_raw_form not in {",", "–", "—", "...", "…"}

        if verb_form in DANGLING_VERB_FORMS and not is_surface_finite and not is_nominal_gerund and not post_verbal_converb:
            reasons.append(f"Ends on non-finite verb '{last_form}' (VerbForm={verb_form})")
        elif verb_form == "Part" and case != "Nom" and not post_verbal_converb:
            is_valid_final_part = (
                last_fl.endswith(PART_FINITE_NOMINAL_ENDINGS)
                and last_raw_form not in {",", "–", "—", "...", "…"}
                and not has_initial_split
            )
            if not is_valid_final_part:
                reasons.append(f"Ends on participial modifier '{last_form}' (VerbForm=Part)")

        prev_fl = content_tokens[-2].get("form", "").lower() if len(content_tokens) >= 2 else ""
        is_fixed_cnd_idiom = prev_fl in {"тым", "ең", "керек"} and last_fl in {"құрымаса", "болмаса", "болса"}
        if mood == "Cnd" and last_fl.endswith(CND_ENDINGS) and not is_fixed_cnd_idiom and not post_verbal_converb:
            reasons.append(f"Ends on conditional clause '{last_form}' (Mood=Cnd)")

        if last_upos in {"NOUN", "PROPN", "PRON", "NUM"}:
            if case == "Gen":
                gen_issue = classify_genitive(len(content_tokens) - 1, content_tokens, all_tokens)
                if gen_issue == "Genitive cut at sentence end":
                    reasons.append(f"Genitive cut at sentence end '{last_form}' ({last_upos}, Case=Gen)")
            elif case in DANGLING_CASES_NON_GEN and not has_recent_pred:
                reasons.append(f"Ends on dependent case '{last_form}' ({last_upos}, Case={case})")

        if last_upos in DANGLING_UPOS:
            is_postposed_men = last_fl == "мен" and any(_is_finite_predicate(t) for t in content_tokens[:-1])
            is_final_da_de = last_fl in {"да", "де", "та", "те"} and last_raw_form != ","
            is_final_alde_q = last_fl == "әлде" and last_raw_form == "?"
            if not (is_postposed_men or is_final_da_de or is_final_alde_q):
                reasons.append(f"Ends on forward-looking word '{last_form}' ({last_upos})")

        if _is_dangling_final_postposition(content_tokens, raw_tokens):
            reasons.append(f"Ends on dangling postposition '{last_form}' (ADP)")

    # Check non-final Genitive split by an unclosed quote
    for i, tok in enumerate(content_tokens[:-1]):
        if tok.get("upos") in {"NOUN", "PROPN", "PRON"} and parse_feats(tok.get("feats")).get("Case") == "Gen":
            if classify_genitive(i, content_tokens, all_tokens) == "Genitive split by quote":
                reasons.append(f"Genitive split by quote '{tok.get('form', '')}'")

    # Check dependency root if deprel is available (ignore PUNCT-root mis-attachment when finite predicate exists unless ending on ',')
    roots = [t for t in content_tokens if t.get("deprel") == "root"]
    if any("deprel" in t for t in content_tokens) and not roots:
        if last_raw_form == "," or not any(_is_finite_predicate(t) for t in content_tokens):
            reasons.append("No syntactic root found in sentence")

    return len(reasons) > 0, reasons


def _has_clause_punct_between(tok: dict[str, Any], nxt: dict[str, Any], raw_tokens: list[dict[str, Any]]) -> bool:
    r1 = _find_raw_index(tok, raw_tokens)
    r2 = _find_raw_index(nxt, raw_tokens)
    if r1 >= 0 and r2 > r1:
        for rt in raw_tokens[r1 + 1 : r2]:
            rf = rt.get("form", "")
            if any(ch in CLAUSE_BOUNDARY_PUNCT for ch in rf):
                return True
    f1 = tok.get("form", "")
    f2 = nxt.get("form", "")
    if f1 and f1[-1] in CLAUSE_BOUNDARY_PUNCT:
        return True
    if f2 and f2[0] in CLAUSE_BOUNDARY_PUNCT:
        return True
    return False


def check_morph_rules(
    content_tokens: list[dict[str, Any]],
    all_tokens: list[dict[str, Any]] | None = None,
) -> list[str]:
    """Check Kazakh-specific morphosyntactic agreement and word-order rules."""
    warnings: list[str] = []
    if not content_tokens:
        return warnings

    raw_tokens = all_tokens if all_tokens is not None else content_tokens
    first_form = content_tokens[0].get("form", "")
    first_upos = content_tokens[0].get("upos", "X")
    valid_initial_adp = (
        first_upos == "ADP"
        and first_form[:1].isupper()
        and first_form.lower() in VALID_INITIAL_ADV_MISTAGGED_ADP
    )
    if (first_upos == "AUX" or (first_upos == "ADP" and not valid_initial_adp)):
        warnings.append(f"Unusual sentence start '{first_form}' ({first_upos})")

    for i, tok in enumerate(content_tokens):
        upos = tok.get("upos", "X")
        feats = parse_feats(tok.get("feats"))
        form = tok.get("form", "")
        fl = form.lower()

        if upos in {"NOUN", "PROPN", "PRON"} and feats.get("Case") == "Gen":
            gen_issue = classify_genitive(i, content_tokens, all_tokens)
            if gen_issue == "Genitive unresolved in clause":
                warnings.append(f"Genitive unresolved in clause '{form}'")

        # Finite verb in the middle without a clause boundary, speech attribution, or linker
        if i < len(content_tokens) - 1 and upos in {"VERB", "AUX"} and feats.get("VerbForm") == "Fin":
            nxt = content_tokens[i + 1]
            nxt_upos = nxt.get("upos", "X")
            nxt_fl = nxt.get("form", "").lower()
            nxt_lemma = nxt.get("lemma", "").lower()

            if nxt_upos in {"CCONJ", "SCONJ", "PART", "AUX"}:
                continue
            if _has_clause_punct_between(tok, nxt, raw_tokens):
                continue
            if nxt_lemma == "де" or nxt_fl.startswith(DE_FORMS_PREFIX):
                continue
            if nxt_fl in POST_VERB_PARTICLES_MODALS:
                continue
            if DESIDERATIVE_STEM_RE.search(fl) and nxt_fl.startswith("кел"):
                continue
            if fl.endswith(("ып", "іп", "п")) or fl == "себепті":
                continue
            if fl.endswith(MIS_FIN_COND_PART_ENDINGS) or tok.get("deprel") in SUBCLAUSE_DEPRELS:
                continue

            # Check whether another unpunctuated finite verb follows in the SAME clause
            trailing = content_tokens[i + 1 :]
            has_unpunct_second_fin = False
            for j, tr in enumerate(trailing):
                prev_tok = content_tokens[i + j]
                if _has_clause_punct_between(prev_tok, tr, raw_tokens):
                    break
                tr_feats = parse_feats(tr.get("feats"))
                tr_fl = tr.get("form", "").lower()
                if tr.get("upos") in {"VERB", "AUX"} and tr_feats.get("VerbForm") == "Fin":
                    if tr_fl.endswith(("ып", "іп", "п")) or tr_fl == "себепті":
                        continue
                    has_unpunct_second_fin = True
                    break

            # Dialogue attribution inversion (e.g., "— деп сұрады Консель")
            prev_content_fl = content_tokens[i - 1].get("form", "").lower() if i > 0 else ""
            raw_idx = _find_raw_index(tok, raw_tokens)
            prev_raw_form = raw_tokens[raw_idx - 1].get("form", "") if raw_idx > 0 else ""
            is_dialogue_attrib = (
                _is_speech_verb(tok)
                or prev_content_fl == "деп"
                or any(ch in prev_raw_form for ch in ("»", "”", "–", "—"))
            )
            if is_dialogue_attrib and not has_unpunct_second_fin:
                continue

            # Short rightward post-verbal inversion (1-3 trailing words, or 2-word imperative/question)
            if not has_unpunct_second_fin and ((i >= 1 and len(trailing) <= 3) or len(content_tokens) == 2):
                continue

            warnings.append(
                f"Mid-sentence finite verb '{form}' followed by {nxt_upos} (possible merged sentences or word-order error)"
            )

    return warnings


def _is_dangling_final_postposition(
    content_tokens: list[dict[str, Any]],
    raw_tokens: list[dict[str, Any]],
) -> bool:
    """Return True if sentence ends on a subordinating postposition with no governing predicate in its clause."""
    if len(content_tokens) < 2:
        return True
    last = content_tokens[-1]
    if last.get("upos") not in {"ADP", "ADV"}:
        return False
    if last.get("form", "").lower() not in DANGLING_POSTPOSITIONS:
        return False
    # Nominal definition with copula dash ("... танысып-білісуіміз – ... келгеннен кейін")
    if any(rt.get("form", "").strip() in {"–", "—"} for rt in raw_tokens):
        return False

    for idx in range(len(content_tokens) - 2, -1, -1):
        tok = content_tokens[idx]
        nxt = content_tokens[idx + 1]
        if _has_clause_punct_between(tok, nxt, raw_tokens):
            break
        if tok.get("form", "").lower() in CLAUSE_RESET_CONNECTORS:
            break
        tok_feats = parse_feats(tok.get("feats"))
        if (tok.get("upos") in {"VERB", "AUX"} and tok_feats.get("VerbForm") == "Fin") or (
            tok.get("form", "").lower() in PREDICATIVE_NONVERB_WORDS
        ):
            return False
    return True


def _has_valid_end_override(content_tokens: list[dict[str, Any]], raw_tokens: list[dict[str, Any]]) -> bool:
    if _has_unclosed_quote(raw_tokens):
        return False
    last = content_tokens[-1]
    last_upos = last.get("upos", "X")
    last_feats = parse_feats(last.get("feats"))
    last_form = last.get("form", "").strip()
    last_fl = last_form.lower()
    last_raw_form = raw_tokens[-1].get("form", "").strip() if raw_tokens else ""

    if len(content_tokens) >= 2 and all(t.get("form", "").isupper() for t in content_tokens):
        return True
    if last_upos == "CCONJ":
        if last_fl == "мен" and any(_is_finite_predicate(t) for t in content_tokens[:-1]):
            return True
        if last_fl in {"да", "де", "та", "те"} and last_raw_form != ",":
            return True
        if last_fl == "әлде" and last_raw_form == "?":
            return True
    if last_upos == "NUM" and (_has_poss_feat(last) or last_feats.get("NumType") == "Ord"):
        return True
    if last_upos == "ADV":
        if last_fl in VALID_ADV_ENDINGS or last_feats.get("PronType") == "Int":
            return True
        if any(_is_finite_predicate(t) for t in content_tokens[:-1]):
            return True
    if last_upos == "ADP" and len(content_tokens) >= 2 and not _is_dangling_final_postposition(content_tokens, raw_tokens):
        return True
    if last_upos == "INTJ" and len(last_form) >= 2 and not SINGLE_UPPER_INITIAL_RE.match(last_form):
        return True
    return False


def check_tokens(tokens: list[dict[str, Any]], profile: dict[str, Any]) -> dict[str, Any]:
    """Evaluate completeness and structural correctness of a tokenized sentence."""
    content = [t for t in tokens if t.get("upos") != "PUNCT"]
    if not content:
        return {
            "is_valid": False,
            "is_cut": True,
            "cut_reasons": ["Empty sentence"],
            "rule_warnings": [],
            "scores": {"start_prob": 0.0, "end_prob": 0.0, "mean_bigram_logp": -99.0, "rare_bigrams": []},
        }

    start_map = {x["tag"]: x["pct"] / 100.0 for x in profile["sentence_starts"]["upos"]}
    end_map = {x["tag"]: x["pct"] / 100.0 for x in profile["sentence_ends"]["upos"]}
    trans = profile["upos_transition_probabilities"]

    start_prob = start_map.get(content[0].get("upos", "X"), 1e-6)
    end_prob = end_map.get(content[-1].get("upos", "X"), 1e-6)

    log_probs: list[float] = []
    rare_bigrams: list[dict[str, Any]] = []
    for a, b in zip(content, content[1:]):
        ua = a.get("upos", "X")
        ub = b.get("upos", "X")
        prob = trans.get(ua, {}).get(ub, {}).get("prob", 0.0)
        b_fl = b.get("form", "").lower()
        if ub == "PART" or b_fl in CLITIC_PARTICLE_FORMS:
            prob = max(prob, 0.02)
        elif prob < 0.002:
            rare_bigrams.append({"pair": f"{a.get('form')}({ua}) -> {b.get('form')}({ub})", "prob": prob})
        log_probs.append(math.log(max(prob, 1e-6)))

    mean_bigram_logp = sum(log_probs) / len(log_probs) if log_probs else math.log(max(start_prob, 1e-6))

    is_cut, cut_reasons = detect_truncation(content, tokens)
    rule_warnings = check_morph_rules(content, tokens)
    valid_end_override = _has_valid_end_override(content, tokens)
    first_form = content[0].get("form", "")
    valid_start_override = (
        content[0].get("upos") == "ADP"
        and first_form[:1].isupper()
        and first_form.lower() in VALID_INITIAL_ADV_MISTAGGED_ADP
    )

    is_valid = (
        not is_cut
        and len(rule_warnings) == 0
        and (start_prob >= 0.005 or valid_start_override)
        and (end_prob >= 0.005 or valid_end_override)
        and mean_bigram_logp > -4.5
    )

    return {
        "is_valid": is_valid,
        "is_cut": is_cut,
        "cut_reasons": cut_reasons,
        "rule_warnings": rule_warnings,
        "scores": {
            "start_prob": round(start_prob, 4),
            "valid_start_override": valid_start_override,
            "end_prob": round(end_prob, 4),
            "valid_end_override": valid_end_override,
            "mean_bigram_logp": round(mean_bigram_logp, 3),
            "rare_bigrams": rare_bigrams,
        },
    }


def build_pipeline(lang: str = "kaz") -> Any:
    """Build a TurkicNLP pipeline for Kazakh (with Stanza fallback only if turkicnlp is unavailable).

    Requires the optional parser dependency: ``pip install "kazakh-cefr-level[parser]"``.
    """
    try:
        import turkicnlp

        return turkicnlp.Pipeline(lang, processors=["tokenize", "pos", "lemma", "depparse"])
    except ImportError:
        import stanza

        stanza_lang = "kk" if lang == "kaz" else lang
        return stanza.Pipeline(stanza_lang, processors="tokenize,pos,lemma,depparse", verbose=False)


def turkicnlp_to_tokens(sent: Any) -> list[dict[str, Any]]:
    """Convert a TurkicNLP (or Stanza) Sentence object into CoNLL-U token dicts."""
    return [
        {
            "id": w.id,
            "form": w.text,
            "lemma": w.lemma or w.text,
            "upos": w.upos or "X",
            "feats": w.feats or "",
            "head": w.head,
            "deprel": w.deprel or "",
        }
        for w in sent.words
    ]


stanza_to_tokens = turkicnlp_to_tokens


def check_text(text: str, nlp: Any, profile: dict[str, Any]) -> list[dict[str, Any]]:
    """Parse raw Kazakh text with TurkicNLP and check each sentence."""
    doc = nlp(text)
    results = []
    pending_punct: list[dict[str, Any]] = []
    for sent in doc.sentences:
        tokens = turkicnlp_to_tokens(sent)
        if not any(t.get("upos") != "PUNCT" for t in tokens):
            pending_punct.extend(tokens)
            continue
        merged_tokens = pending_punct + tokens if pending_punct else tokens
        pending_punct = []
        res = check_tokens(merged_tokens, profile)
        res["sentence_text"] = sent.text
        results.append(res)
    if not results and pending_punct:
        res = check_tokens(pending_punct, profile)
        res["sentence_text"] = text
        results.append(res)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Check Kazakh sentence completeness and correctness.")
    parser.add_argument("--profile", default=DEFAULT_PROFILE_PATH, help="Path to kazakh_sentence_grammar_profile.json")
    parser.add_argument("--text", help="Raw Kazakh text to analyze")
    parser.add_argument("--file", help="Text file with one sentence per line")
    args = parser.parse_args()

    if not args.text and not args.file:
        parser.error("Provide --text or --file")

    profile = load_profile(args.profile)
    nlp = build_pipeline("kaz")

    if args.text:
        out = check_text(args.text, nlp, profile)
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return

    with open(args.file, "r", encoding="utf-8") as fp:
        lines = [line.strip() for line in fp if line.strip()]
    all_out = []
    for line in lines:
        all_out.extend(check_text(line, nlp, profile))
    print(json.dumps(all_out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

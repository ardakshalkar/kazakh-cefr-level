"""Command line: `kazakh-cefr level|word|patterns|check`."""

from __future__ import annotations

import argparse
import json
import sys


def _print(obj) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=2))


def main(argv: list[str] | None = None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(prog="kazakh-cefr", description="Kazakh CEFR level detection")
    sub = p.add_subparsers(dest="cmd", required=True)

    lv = sub.add_parser("level", help="CEFR level of a sentence or passage")
    lv.add_argument("text")
    lv.add_argument("--domain", choices=["conversational", "subtitles", "a1_a2_readers", "books", "tv_news"])
    lv.add_argument("--lexical", action="store_true", help="also report vocabulary-only level")

    wd = sub.add_parser("word", help="level, lemma, POS and usage counts of word forms")
    wd.add_argument("words", nargs="+")

    pt = sub.add_parser("patterns", help="most common sentence POS patterns")
    pt.add_argument("-n", type=int, default=20)
    pt.add_argument("--short", action="store_true", help="only patterns of <= 6 tokens")

    ck = sub.add_parser("check", help="grammar/completeness check (needs the [parser] extra)")
    ck.add_argument("text")

    a = p.parse_args(argv)
    if a.cmd == "level":
        from .sentence import detect_level
        out = detect_level(a.text, a.domain)
        if a.lexical:
            from .lexical import lexical_level
            out["lexical"] = lexical_level(a.text)
        _print(out)
    elif a.cmd == "word":
        from .lexical import word_info
        _print({w: word_info(w) for w in a.words})
    elif a.cmd == "patterns":
        from .patterns import top_patterns
        _print(top_patterns(a.n, a.short))
    elif a.cmd == "check":
        from . import grammar
        _print(grammar.check_text(a.text, grammar.build_pipeline("kaz"), grammar.load_profile()))


if __name__ == "__main__":
    main()

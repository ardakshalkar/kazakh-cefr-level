# kazakh-cefr-level

Estimate the CEFR level (A1–C2) of Kazakh words, sentences and texts. The repository has three parts:

- **A frequency-based CEFR dictionary** of 824,325 Kazakh word forms, built from a 70.6M-token multi-domain corpus (books, TV news, subtitles, conversational reviews, spoken transcripts). It includes per-domain usage counts. A curated 30k-form lexicon adds the lemma and part of speech.
- **A sentence-level level detector** that combines morphological complexity (participles, converbs, nominalisations, abstract nouns, conditionals, sentence and word length) with vocabulary difficulty.
- **A POS pattern profile** computed from 5.46M UD-parsed sentences: sentence-start and sentence-end POS, the most common sentence patterns, and POS transition probabilities. It also comes with a sentence completeness and grammar checker built on that profile.

> ⚠️ The levels are **heuristic**: frequency-rank bands plus a weighted morphological score. No human annotators assigned them. Treat them as a strong baseline and a source of features, not as gold CEFR labels. See [DATA_CARD.md](DATA_CARD.md).

## Install

```bash
pip install git+https://github.com/ardakshalkar/kazakh-cefr-level.git
```

The core package uses only the Python standard library (Python ≥ 3.9).

## Usage

### Words: level, lemma, POS, usage

```python
from kazakh_cefr import word_level, word_info

word_level("кітап")        # 'A1'
word_info("деп")
# {'word': 'деп', 'rank': 3, 'count': 594224, 'ppm': 8300.28, 'level': 'A1',
#  'domain_dispersion': 5, 'books_count': 545696, 'tv_news_count': 3203, ...,
#  'lemma': 'де', 'pos': 'Шылау (Жалғаулық)', 'lexicon_level': 'A2', ...}
```

`domain_dispersion` (1–5) is the number of domains the word occurs in. The `*_count` fields show how the word is used in each register.

### Sentences and texts

```python
from kazakh_cefr import analyze_sentence, detect_level, lexical_level

analyze_sentence("Бала үйге келді.")
# {'level': 'A1', 'score': 11.3, 'word_count': 3, 'participle_ratio': 0.0, ...}

detect_level("Мен мектепке барамын. Анам үйде отыр.")   # passage: 75th-percentile sentence level
lexical_level("Бұл мәселе — дүдәмал.")                  # vocabulary-only level
```

For spoken or learner text, pass `domain="conversational"` (or `"subtitles"` / `"a1_a2_readers"`). Short sentences that use only A1/A2 words are then capped at A1/A2.

### POS patterns

```python
from kazakh_cefr import top_patterns, transition_prob, score_upos_sequence

top_patterns(5)                    # [{'pattern': 'NOUN + VERB', 'count': 28342, 'pct': 0.519}, ...]
transition_prob("ADJ", "NOUN")     # 0.6042
score_upos_sequence(["NOUN", "NOUN", "VERB"])
```

### Grammar and completeness check (experimental)

```python
from kazakh_cefr import grammar
# tokens: CoNLL-U style dicts with id, form, lemma, upos, feats, head, deprel
grammar.check_tokens(tokens, grammar.load_profile())
```

The checker works on sentences that have already been parsed with UD (Universal Dependencies). Use whatever Kazakh UD parser you prefer, such as UDPipe or Stanza. `grammar.build_pipeline()` and `kazakh-cefr check` try to call TurkicNLP or Stanza on raw text, but this path is **not tested yet**. Stanza's Kazakh model currently fails to load with PyTorch ≥ 2.6.

The checker flags truncated sentences (dangling converbs, cases or postpositions, unclosed quotes), genitive–possessive agreement problems and improbable POS transitions.

### CLI

```bash
kazakh-cefr level "Бала үйге келді." --lexical
kazakh-cefr word кітап деп
kazakh-cefr patterns -n 10 --short
kazakh-cefr check "Бала үйге келді."    # experimental, needs a working UD parser
```

## How levels are assigned

**Words.** Forms are ranked by corpus frequency, and each rank band maps to a level:

| Level | Rank |
|---|---|
| A1 | 1–800 |
| A2 | 801–2,500 |
| B1 | 2,501–6,000 |
| B2 | 6,001–14,000 |
| C1 | 14,001–30,000 |
| C2 | > 30,000 |

The curated lexicon (`lexicon.json.gz`) adds lemma-based and suffix-rule levels and a few pedagogical overrides (`level_rule` says which one applied). `word_level` uses the frequency band and falls back to the lexicon. Unknown forms count as C1.

**Sentences.** The morphological score is:

```
score = 1.1·words + 2·avg_word_len
      + 25·participle + 15·converb(-ып/-іп/-п) + 20·abstract(-лық/-лік) + 20·nominalisation(-у)
      + 30·complex_converb(-ғандықтан) + 10·conditional(-са/-се) − 2·simple_past     (ratios per word)
```

Bands: A1 < 13 ≤ A2 < 20 ≤ B1 < 30 ≤ B2 < 42 ≤ C1 < 55 ≤ C2. The levels in the sentence dataset were computed with this exact function (`kazakh_cefr.sentence.analyze_sentence`) and the bundled dictionary at release time.

## Data

| File | Contents |
|---|---|
| `src/kazakh_cefr/data/frequency_multidomain.csv.gz` | 824,325 word forms: rank, count, ppm, CEFR level, domain dispersion, per-domain counts |
| `src/kazakh_cefr/data/lexicon.json.gz` | 30,460 word forms → lemma, Kazakh POS, level, rank, rule |
| `src/kazakh_cefr/data/grammar_profile.json` | POS start/end distributions, top sentence patterns, UPOS bigrams and transitions, morphology bigrams |
| `data/lemmas_pos_top30000.csv.gz` | Top 30,000 forms with lemma, UPOS, Kazakh POS, particle (шылау) type and level |
| `data/sentence_levels_features.csv.gz` | 35,974 sentences: source, domain, level, score and all morphological features. **Sentence text is not included** (see the data card) |

## License

- Code: [MIT](LICENSE)
- Data: [CC BY 4.0](LICENSE-DATA). Please cite this repository and the upstream sources listed in [DATA_CARD.md](DATA_CARD.md).

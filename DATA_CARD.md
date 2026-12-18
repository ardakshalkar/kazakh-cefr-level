# Data card

## Summary

This release contains derived statistics about Kazakh: word frequencies, CEFR level bands, lemma and POS annotations, POS pattern statistics, and per-sentence morphological features with heuristic CEFR levels. It contains **no running text** from the source corpora.

## Source corpora

Only derived counts were released from these corpora. Their texts were not redistributed.

| Domain | Source | Tokens in frequency list |
|---|---|---|
| books | Kazakh fiction and non-fiction books (OCR/extracted, cleaned) | 65.2M |
| spoken_audio | Transcripts of Kazakh-language video and audio (speech-to-text, cleaned) | 4.3M |
| tv_news | ISSAI KazNERD TV-news sentences (CC BY 4.0) – https://github.com/IS2AI/KazNERD | 1.04M |
| conversational | KazSAnDRA Mapping/2GIS reviews (CC BY 4.0) – https://huggingface.co/datasets/issai/kazsandra | 92k |
| subtitles | Kazakh OpenSubtitles (https://www.opensubtitles.org) | 14k |

The POS profile comes from 1,612 parsed book files: 5,458,872 sentences and 57,267,377 content tokens, tagged with a UD Kazakh pipeline.

## Files

### `frequency_multidomain.csv.gz`
Columns: `rank, word, count, ppm, cefr_level, domain_dispersion, books_count, tv_news_count, subtitles_count, conversational_count, spoken_audio_count`.

Tokens are lower-cased Kazakh Cyrillic word forms. Inflected forms are counted separately, not merged into lemmas. `cefr_level` is a rank band (A1 ≤ 800, A2 ≤ 2.5k, B1 ≤ 6k, B2 ≤ 14k, C1 ≤ 30k, C2 beyond). Because Kazakh is agglutinative, most of the 824k forms are rare inflections that fall into C2.

### `lexicon.json.gz`
`{form: {lemma, pos, level, rank, count, ppm, rule}}` for 30,460 forms. The `rule` field records how `level` was set:

- `Root Lemma`: from the lemma's frequency
- `Rule: …`: a suffix rule, e.g. converb `-ып` raises the level to A2
- `Corpus Lexicon`
- `Base Lemma Inherited`
- `Pedagogical Override`: 9 manual corrections
- Thematic rules such as `A1 Core Family` or `A2 Clothing`: core learner vocabulary pinned to a level

Level counts: A1 950, A2 11,522, B1 9,590, B2 4,651, C1 3,747.

### `lemmas_pos_top30000.csv.gz`
Columns: `rank, word, lemma, upos, kazakh_pos, is_shylau, shylau_type, count, ppm, cefr_level`. These are the top 30k forms with automatic lemma and UPOS tags. The Kazakh grammatical POS label covers шылау (particles, conjunctions and postpositions) and its subtype.

### `grammar_profile.json`
Contains:

- `sentence_starts` and `sentence_ends`: UPOS distributions
- `top_sentence_upos_patterns` and `top_short_upos_patterns_len_le_6`
- `upos_bigrams_top60` and `upos_transition_probabilities`: P(next | prev)
- `morph_bigrams_top100`: UPOS with Case/VerbForm features

### `sentence_levels_features.csv.gz`
There are 35,974 sentences, each with `id, source, domain, level, morph_level, score, word_count, char_count, avg_word_len, avg_lexical_level` and nine morphological ratios.

`source` is a corpus or book title. `level` was computed with `kazakh_cefr.sentence.analyze_sentence` and the bundled dictionary at release time (see README). Sentence text is withheld because several sources do not permit redistribution.

| Domain | Sentences |
|---|---|
| conversational | 12,490 |
| tv_news | 10,000 |
| books | 8,169 |
| a1_a2_readers | 2,883 |
| subtitles | 2,432 |

| Level | Sentences |
|---|---|
| A1 | 1,911 |
| A2 | 8,658 |
| B1 | 17,586 |
| B2 | 6,801 |
| C1 | 893 |
| C2 | 125 |

## Limitations

- **Heuristic labels.** No level was assigned or validated by human CEFR raters. The word level is a frequency proxy. The sentence level is a hand-weighted formula over surface suffix matches, so it can misfire on homographs: `-ды/-ді` can be past tense or accusative, and `-да/-де` can be locative or a particle.
- **Corpus skew.** Books make up 92% of tokens, so frequencies lean literary. Spoken and conversational registers are small.
- **Automatic annotation.** Lemmas, POS tags and transcripts come from automatic tools (OCR, speech-to-text, UD taggers) and contain errors.
- **Sentence features are not suitable for training a text model on their own**, because the text is withheld. Use them for calibration, analysis, and comparison with your own scorer.

## License

CC BY 4.0. Attribute this repository and, where relevant, ISSAI (KazNERD, KazSAnDRA).

# 07. Linguistic, Editorial, and Computational Foundations of Redline

This document surveys the published computational linguistics research, psycholinguistic theories, and authoritative editorial style manuals that power Redline's architecture. Every rule family and neural engine in Redline traces back to an explicit scholarly or editorial source rather than ad-hoc heuristics.

Related docs:
- [00. Complete Project Guide & Code Map](00-project-guide.md)
- [01. GEC & Lexical Foundations](01-gec-and-lexical-foundations.md)
- [05. Blog Post Material](05-blog-post-material.md)
- [06. Redline Suite Master Blueprint](06-redline-suite-master-blueprint.md)

---

## 1. How Modern Writing Assistants Work (The Four-Pillar Hybrid Paradigm)

Writing assistants like Grammarly do not rely solely on a monolithic large language model (LLM), nor solely on hand-written regexes. Across Grammarly's published engineering and ACL/EMNLP literature, production writing assistance combines **analytical linguistics** (syntax trees, morphology, usage rules, discourse constraints) with **compact specialized neural models** organized around four communicative pillars:

1. **Correctness:** Grammar, spelling, context-sensitive real-word errors, punctuation, and capitalization.
2. **Clarity:** Cognitive load, active characters and actions, nominalization removal, conciseness, and sentence complexity.
3. **Engagement:** Lexical precision, avoiding weak intensifiers and distracting word echoes, parallel phrasing, and sentence variety.
4. **Delivery:** Pragmatic tone, formality calibration, confidence hedging vs. academic calibration, and bias-free inclusive language.

---

## 2. Core Literature Survey & Exact Sources

### Pillar A: Correctness (Computational GEC, Confusion Sets, and Mechanics)

| Source | Core Contribution | How Redline Integrates It |
|---|---|---|
| **Omelianchuk et al. (2020, BEA-2020, Grammarly)** — *GECToR – Grammatical Error Correction: Tag, Not Rewrite* | Replaced slow autoregressive seq2seq decoding with non-autoregressive token-level sequence tagging (`$KEEP`, `$DELETE`, `$APPEND_t`, `$REPLACE_t`, and morphological transforms) over an encoder Transformer. | **Engine 2** ([`src/gector_codec.py`](../src/gector_codec.py), [`src/suite_pipeline.py`](../src/suite_pipeline.py)): Custom 4,213-tag `RoBERTa-base` INT8 ONNX tagger (`redline_gector_roberta_int8.onnx`) with per-tag keep-bias calibration (`0.80` word, `0.30` capitalization, `0.25` punctuation). |
| **Bryant, Felice & Briscoe (2017, ACL-2017)** — *Automatic Annotation and Evaluation of Error Types for GEC (ERRANT)* | Standardized GEC into 25 linguistic error categories (`VERB:SVA`, `VERB:FORM`, `VERB:TENSE`, `DET`, `ADP`, `NOUN:NUM`, `NOUN:POSS`, `ADJ:FORM`, `PUNCT`, `ORTH`, `SPELL`, `PRON`, `CONJ`, `PART`, `WO`, etc.) with `M`/`U`/`R` operations and precision-weighted $F_{0.5}$ scoring. | Evaluation harness ([`eval/score.py`](../eval/score.py)) and dependency-tree grammar checks in [`src/syntax_engine.py`](../src/syntax_engine.py) (`VERB:SVA` across intervening prepositional phrases, `VERB:FORM` after modals/`do`/`have`, phonetic `DET` `a`/`an`). |
| **Mays, Damerau & Mercer (1991); Golding & Roth (1996, 1999); Rozovskaya & Roth (2010–2016)** — *Context-Sensitive Spelling Correction & Confusion Sets*; **Salazar et al. (2020, ACL)** & **Kauf & Ivanova (2023, ACL)** — *Within-Word Masked Language Model Scoring (`PLL-word-l2r`)* | Defined real-word spelling correction over **confusion sets** (e.g., `{affect, effect}`, `{principal, principle}`, `{complement, compliment}`, `{cite, site, sight}`). Kauf & Ivanova (2023) solved multi-subword leakage in standard PLL by masking all remaining subwords of a target word left-to-right simultaneously. | **MLM Confusion-Set Engine** ([`src/confusion_engine.py`](../src/confusion_engine.py)): Reuses our already-loaded INT8 `RoBERTa-base` Masked LM (`redline_mlm_int8.onnx`, 0 extra RAM) to compute exact `PLL-word-l2r` joint log-probability ratios across **100+ canonical English confusion sets**. |
| **The Chicago Manual of Style (CMOS 17th/18th ed.)** & **Quirk et al. (1985)** — *A Comprehensive Grammar of the English Language* | Formalized English punctuation mechanics: commas after introductory dependent adverbial clauses (`advcl` + `SCONJ`), independent-clause comma splices (requiring a semicolon, period, or FANBOYS conjunction), serial commas, and restrictive vs. non-restrictive relative clauses. | Dependency-tree punctuation engine in [`src/syntax_engine.py`](../src/syntax_engine.py) and [`src/rules_engine.py`](../src/rules_engine.py): detects introductory dependent clauses (`advcl`), independent-clause comma splices, conjunctive-adverb splices, greeting commas, and missing commas before `and which`. |
| **Bryan A. Garner (2022, 5th ed.)** — *Garner's Modern English Usage (GMEU)* | Bridges descriptive corpus frequency and consensus standard English usage: eggcorns, idioms, double comparatives/superlatives, countable quantifiers (`fewer` vs. `less`, `number of` vs. `amount of`), and common usage lapses. | Curated usage and idiom rules in [`src/rules_engine.py`](../src/rules_engine.py) plus probabilistic disambiguation in [`src/confusion_engine.py`](../src/confusion_engine.py). |

---

### Pillar B: Clarity (Psycholinguistics, Characters & Actions, and Plain Language)

| Source | Core Contribution | How Redline Integrates It |
|---|---|---|
| **Joseph M. Williams & Joseph Bizup (13th ed.)** — *Style: Lessons in Clarity and Grace* | Established the diagnostic clarity framework: (1) put **characters** in subject slots, (2) express core **actions** as active verbs rather than buried **nominalizations** (`conduct an analysis of` -> `analyze`), and (3) treat **passive voice** strategically (convert default agent-passives in everyday prose, preserve strategic passive voice in academic methods/results). | [`src/syntax_engine.py`](../src/syntax_engine.py): General dependency-tree **nominalization unburier** (`light_verb + dobj(nominalization) + prep(of)`) using Princeton WordNet `derivationally_related_forms()` + `lemminflect` tense matching; generalized **passive-to-active** converter (simple, modal, and perfect passives) disabled in `academic` mode. |
| **Steven Pinker (2014)** — *The Sense of Style* & **Edward Gibson (1998, Cognition)** — *Linguistic Complexity: Locality of Syntactic Dependencies (DLT)* | Proved that human working memory degrades linearly with syntactic dependency distance. Long separations between grammatical subject (`nsubj`) and main verb (`ROOT`), deep left-branching **"noun piles"** (4+ pre-nominal modifiers stacked before a head noun), and multi-clause run-on sentences overload comprehension. | [`src/syntax_engine.py`](../src/syntax_engine.py): Computes real `spaCy` dependency distances and clause counts, offering surgical split points on overloaded multi-clause run-ons (38+ words) and flagging heavy left-branching clutter. |
| **U.S. Federal Plain Language Guidelines (PlainLanguage.gov, Plain Writing Act of 2010)**; **Strunk & White** (*The Elements of Style*, Rules 15 & 17); **William Zinsser** (*On Writing Well*); **proselint** | Operationalized concise prose: replace compound prepositions (`due to the fact that` -> `because`, `in order to` -> `to`), cut pleonasms/tautologies (`past history`, `free gift`, `end result`, `basic fundamentals`), convert indirect **litotes / double negatives** into affirmative statements (Rule 15: `not uncommon` -> `common`, `did not remember` -> `forgot`), and trim filler openers (`It is important to note that`). | [`src/rules_engine.py`](../src/rules_engine.py) (PlainLanguage, pleonasm, and Strunk & White Rule 15 litotes layers) + **Engine 3** (`redline_compress_int8.onnx`, learned token-deletion tagger trained on 180k human sentence compressions). |
| **Raheja et al. (2023, EMNLP-2023, Grammarly)** — *CoEdIT*; **Du et al. (2022, ACL-2022)** — *IteraTeR* | Demonstrated task-specific text editing on compact encoder-decoder models (`Flan-T5`) trained on human iterative revisions. | **Engine 5** (`redline_triage_int8.onnx` + `Flan-T5-Base` CTranslate2 INT8 rewriter in [`src/suite_pipeline.py`](../src/suite_pipeline.py)), guarded by sentence-by-sentence execution and content-retention checks. |

---

### Pillar C: Engagement (Lexical Substitution, Repetition, and Sentence Rhythm)

| Source | Core Contribution | How Redline Integrates It |
|---|---|---|
| **McCarthy & Navigli (2007, SemEval)** — *English Lexical Substitution Task*; **Fellbaum (1998, MIT Press)** — *WordNet: An Electronic Lexical Database*; **Strunk & White Rule 17** (*Omit Needless Qualifiers*) | Defined contextual synonym selection: a substitute must preserve meaning in the exact syntactic context. Fellbaum (1998) formalized how English verbs organize close substitutes via troponyms (hyponyms), hypernyms, and co-hyponyms rather than flat adjective synonym clusters. | **Engine 4B** ([`src/lexsub_engine.py`](../src/lexsub_engine.py)): Masks weak intensifiers (`very good`, `really nice`), vague words (`stuff`, `things`), and close content-word echoes, gathers Princeton WordNet synonyms + verb troponyms/co-hyponyms, filters by `wordfreq` naturalness and an AI-slop blocklist, and ranks candidates in one 15 ms pass of `RoBERTa-base` MLM. |
| **Editorial Copy-Editing Craft (Zinsser; Garner; Provost)** — *Word Echoes, Parallel Compression, and Sentence Variety* | Identifies three flow killers missed by pure grammar checkers: (1) distracting close repetition of content words (**word echoes**), (2) repeated head nouns in parallel lists (`clear prose, engaging prose, professional prose`), and (3) monotonous consecutive sentence openers (`The ... The ... The ...`). | [`src/lexsub_engine.py`](../src/lexsub_engine.py) (general MLM-backed content-word echo detector for verbs, nouns, and adjectives using WordNet + RoBERTa MLM, skipping domain terms and compound noun modifiers like `writing assistant`) + [`src/rules_engine.py`](../src/rules_engine.py) (repeated-noun list collapse and monotonous opener check). |

---

### Pillar D: Delivery & Academic Register (EAP, Metadiscourse, Formality, and Inclusive Language)

| Source | Core Contribution | How Redline Integrates It |
|---|---|---|
| **John M. Swales & Christine B. Feak (3rd ed., 2012)** — *Academic Writing for Graduate Students* | Foundational English for Academic Purposes (EAP) text. Demonstrates that formal academic register strongly favors single-word Latinate verbs over conversational two-word phrasal verbs (`look into` -> `investigate`, `carry out` -> `conduct`, `point out` -> `note`, `find out` -> `determine`, `put forward` -> `propose`, `set up` -> `establish`). | [`src/rules_engine.py`](../src/rules_engine.py): Systematic Swales & Feak phrasal-verb-to-single-verb elevation layer active in `academic` mode (25+ high-frequency academic verb pairs across inflections). |
| **Ken Hyland (1998, 2005)** — *Hedging in Scientific Research Articles*; *Metadiscourse* | Distinguished **hedges** (cautious stance: *suggest*, *indicate*, *may*) from **boosters** (overclaiming certainty: *obviously*, *undoubtedly*, *prove without a doubt*) and mapped **interactive metadiscourse** (logical transitions) vs. **interactional metadiscourse** (stance and confidence). | [`src/rules_engine.py`](../src/rules_engine.py): In `academic` mode, calibrates unhedged boosters (`prove without a doubt` -> `strongly indicate`, `obviously` -> `evidently`, `100% certain` -> `highly probable`); in `standard`/`concise` modes, trims self-undermining confidence hedges (`just` before imperatives, `I just wanted to`, `sorry to bother you`). |
| **Averil Coxhead (2000, TESOL Quarterly)** — *A New Academic Word List (AWL)* | Corpus-derived list of 570 academic word families occurring across disciplines outside the 2,000 most common general words (*analyze, establish, demonstrate, substantial, significant, indicate, examine, factor, method*). | [`src/lexsub_engine.py`](../src/lexsub_engine.py): Boosts Coxhead AWL vocabulary candidates when ranking contextual synonyms in `academic` mode. |
| **Pavlick & Tetreault (2016, TACL)** — *An Empirical Analysis of Formality in Online Communication* | Annotated continuous formality ratings across emails, news, blogs, and answers, proving formality is a smooth continuum rather than a binary label. | **Engine 4A** (`redline_formality_int8.onnx` in [`src/suite_pipeline.py`](../src/suite_pipeline.py)): Continuous formality regressor (`Pearson r = 0.8324` on held-out 2,000-row Pavlick test set) powering the live Tone badge and register-mismatch triage. |
| **APA Publication Manual (7th ed., 2020)** — *Bias-Free Language Guidelines* | Recommends specific, respectful, gender-neutral language in professional and academic writing: singular `they` instead of `he or she`, gender-neutral role titles (`chair`, `firefighter`, `spokesperson`, `workforce`, `humanity`), and specific age terms (`older adults` instead of `the elderly`). | [`src/rules_engine.py`](../src/rules_engine.py): Optional, clearly labeled **Inclusive language** suggestions under `Delivery` (`tone`) in `standard` and `academic` modes, avoiding over-prescriptive flags where community preferences vary. |

---

## 3. Architecture Mapping: Principle -> Code

Every suggestion in Redline passes through a strict priority hierarchy (`correctness > conciseness > clarity > tone`) with non-overlapping span resolution and protected-span guards (URLs, code spans, citations, numbers, domain terms):

```
Input Draft
  │
  ├──► Engine 1A: Mechanics, Spelling, Idioms, PlainLanguage, Swales/Feak, Hyland, APA 7
  │      (src/rules_engine.py — SymSpell + wordfreq + curated scholarly rules)
  │
  ├──► Engine 1B: Dependency-Tree Syntax, Clarity & Psycholinguistics
  │      (src/syntax_engine.py — spaCy dep tree + WordNet + lemminflect:
  │       SVA across PPs, modal/aux verb forms, Williams nominalizations,
  │       generalized passive-to-active, CMOS intro-clause commas,
  │       comma splices, Pinker/Gibson run-on splits, monotonous openers)
  │
  ├──► Engine 2: Redline-GECToR Sequence Tagger (128 MB INT8 ONNX)
  │      (src/suite_pipeline.py + src/gector_codec.py — 4,213 tags,
  │       per-tag keep bias: 0.80 word / 0.30 cap / 0.25 punct)
  │
  ├──► Engine 3: Redline-Compress Token-Deletion Tagger (125 MB INT8 ONNX)
  │      (src/suite_pipeline.py — learned filler trimming)
  │
  ├──► Engine 4A: Pavlick Continuous Formality Regressor (125 MB INT8 ONNX)
  │      (src/suite_pipeline.py — live tone score & register triage)
  │
  ├──► Engine 4B + Confusion Engine: Shared RoBERTa-base MLM (164 MB INT8 ONNX)
  │      ├── src/confusion_engine.py — 65+ Mays/Golding/Rozovskaya confusion sets
  │      └── src/lexsub_engine.py    — WordNet + Coxhead AWL + MLM synonyms & general word echoes
  │
  └──► Engine 5A + 5B: Triage Classifier (125 MB ONNX) + Flan-T5-Base Rewriter (252 MB CT2 INT8)
         (src/suite_pipeline.py — selective structural rewrites with content guardrails)
```

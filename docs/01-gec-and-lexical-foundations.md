# 01. Grammar, Lexical Editing, and GEC Foundations

> Navigation: [00. Project Guide](00-project-guide.md) | Next: [02. Architecture & Roadmap](02-architecture-and-roadmap.md) | Full Literature Survey: [07. Linguistic & Editorial Foundations](07-linguistic-and-editorial-foundations.md)

This guide explains the linguistic and evaluation concepts used in **Grammatical Error Correction (GEC)** and objective writing assistants.

## 1. Two Layers of Writing Edits

A Grammarly-style system separates edits into two distinct layers:

### A. Grammatical and Mechanical Edits (Objective)
These fix clear rule violations where nearly all fluent readers agree a change is needed:
- **Orthography and spelling**: typos, misspelled words, wrong homophones (`their` vs `there`).
- **Morphology**: word-form errors such as verb tense (`he go` -> `he went`), subject-verb agreement (`the list of items are` -> `is`), and pluralization (`two book` -> `two books`).
- **Syntax**: sentence structure errors such as missing determiners (`I bought car` -> `I bought a car`), wrong prepositions (`interested on` -> `interested in`), and broken word order.
- **Punctuation**: missing commas in clauses, comma splices, or misplaced apostrophes.

### B. Lexical and Stylistic Edits (Fluency and Tone)
These improve how naturally or clearly a sentence reads while keeping the original meaning:
- **Lexical choice (collocations)**: replacing unnatural word pairings with natural ones (`make a research` -> `conduct research`, `strong rain` -> `heavy rain`). A **collocation** is a pair or group of words that native speakers habitually use together.
- **Conciseness**: removing filler or redundant phrases (`due to the fact that` -> `because`, `in order to` -> `to`).
- **Clarity and flow**: untangling awkward clause structures or ambiguous pronouns without rewriting the author's vocabulary.
- **Register (tone)**: shifting formality level (`academic`, `formal`, `direct`). **Register** is the level of formality and word choice appropriate for a specific audience or setting.

Keeping these layers separate via control tags lets the user choose strict error fixing (`<grammar>`) without triggering stylistic rewrites.

## 2. Minimal Edits vs. Fluency Edits

In GEC research, annotators follow two different editing standards:

- **Minimal editing**: Fix only what is grammatically wrong. If a sentence is awkward but grammatical, leave it alone.
- **Fluency editing**: Make the sentence sound natural and idiomatic while keeping the original meaning and structure as close as possible.

Standard LLMs go past fluency editing into **paraphrasing** (replacing valid words with synonyms and restructuring whole sentences). Our goal is to stay strictly inside minimal editing (for `<grammar>`) and controlled fluency editing (for `<clarity>`, `<fluency>`, and `<academic>`).

## 3. ERRANT: Automated Edit Alignment and Classification

**ERRANT (ERRor ANnotation Toolkit)** is the standard open-source tool in GEC research.

Given an original sentence and a corrected sentence, ERRANT does two things:
1. **Aligns** the two sentences token by token using linguistic rules (part-of-speech tags and lemmas, not just raw character diff).
2. **Classifies** each minimal edit into a structured tag with two parts:
   - **Operation**: `M` (Missing / insert), `U` (Unnecessary / delete), `R` (Replacement).
   - **Linguistic category**: 25+ categories such as `DET` (determiner), `PREP` (preposition), `VERB:SVA` (subject-verb agreement), `VERB:TENSE`, `SPELL`, `PUNCT`, `WO` (word order), `NOUN`, `ORTH`.

Example:
- Original: `She go to school at Monday.`
- Corrected: `She goes to school on Monday.`
- ERRANT edits:
  - `go` -> `goes` labeled `R:VERB:SVA` (Replacement: Verb Subject-Verb Agreement)
  - `at` -> `on` labeled `R:PREP` (Replacement: Preposition)

Why ERRANT matters for our project:
- **Data filtering**: We can filter training datasets by edit type (for example, separating pure grammar pairs from heavy rewrites).
- **Explainable UI**: We can turn ERRANT tags into readable user-facing labels (such as "Subject-verb agreement" or "Preposition").
- **Standardized evaluation**: We can measure model accuracy by exact error category, so we see if our model is strong on spelling but weak on prepositions.

## 4. The M2 File Format

GEC datasets commonly use the **M2 format** (originally from the MaxMatch scorer) instead of plain parallel text.

An M2 block contains one source sentence (`S`) followed by zero or more edit annotations (`A`):

```text
S She go to school at Monday .
A 1 2|||R:VERB:SVA|||goes|||REQUIRED|||-NONE-|||0
A 5 6|||R:PREP|||on|||REQUIRED|||-NONE-|||0
```

Each `A` line has fields separated by `|||`:
1. Token span (`start end`, 0-indexed). If `start == end`, the edit is an insertion.
2. Error type (`R:VERB:SVA`).
3. Correction text (`goes`). Empty string means deletion.
4. Required flag and comment (legacy fields).
5. Annotator ID (`0`, `1`, ...). Multiple annotators can provide different valid corrections for the same sentence.

A sentence with no errors has a single `noop` line (`A -1 -1|||noop|||-NONE-|||REQUIRED|||-NONE-|||0`).

## 5. How GEC Models Are Evaluated

Standard text generation metrics (BLEU, ROUGE) fail for GEC because 90%+ of the tokens in a sentence do not change. A model that outputs the input unchanged gets a very high BLEU score while fixing zero errors.

Instead, GEC uses **edit-level Precision, Recall, and F0.5**:
- **Precision**: Of all the edits the model made, what fraction were valid?
- **Recall**: Of all the real errors in the text, what fraction did the model fix?
- **F0.5**: A weighted harmonic mean that values **precision twice as much as recall**:

$$F_{0.5} = \frac{(1 + 0.5^2) \cdot \text{Precision} \cdot \text{Recall}}{0.5^2 \cdot \text{Precision} + \text{Recall}} = \frac{1.25 \cdot P \cdot R}{0.25 \cdot P + R}$$

Why F0.5 instead of F1? Because in a writing assistant, a **false positive** (changing correct text or nagging the user) destroys trust much faster than a missed subtle error.

### Additional Metrics for Voice Preservation

For our project, we will track three extra metrics alongside F0.5:
1. **Identity-pair preservation rate**: On clean, already-correct sentences, how often does the model make zero edits? (Target: >95% in `<grammar>` mode.)
2. **Edit distance ratio**: Fraction of tokens changed on edited sentences. Helps catch unwanted paraphrasing.
3. **Semantic similarity**: Embedding similarity between input and output to catch accidental meaning changes.

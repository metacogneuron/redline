# 00. Redline Project Guide: Reading Map, Concepts & Code Architecture

Welcome to **Redline**. This guide is your complete navigation map for understanding every linguistic concept, neural architecture, training run, evaluation script, and production code file in this repository.

---

## 1. Recommended Reading Order (Concept -> Research -> Code)

Start here and read in order if you want to understand the full story from linguistics and early experiments to the final CPU-native architecture:

1. **[01. Grammar, Lexical Editing & GEC Foundations](01-gec-and-lexical-foundations.md)** — What separates mechanical grammar edits from stylistic edits, why BLEU fails for GEC, how ERRANT aligns edits into 25 linguistic tags, and why $F_{0.5}$ weights precision 2x over recall.
2. **[07. Linguistic, Editorial & Computational Foundations](07-linguistic-and-editorial-foundations.md)** — The full scholarly and editorial literature survey behind Redline: Grammarly's GECToR & CoEdIT, Bryant et al. ERRANT, Mays/Golding/Rozovskaya confusion sets, Williams & Bizup (*Style: Lessons in Clarity and Grace*), Pinker & Gibson's Dependency Locality Theory, Swales & Feak EAP, Hyland's hedging/boosters, Coxhead's Academic Word List, PlainLanguage.gov, Garner's GMEU, CMOS punctuation, and APA 7 bias-free guidelines.
3. **[02. Architecture & Phased Roadmap](02-architecture-and-roadmap.md)** — The original Phase 1–6 LLM plan and hardware split (laptop CPU vs. Kaggle T4 GPUs).
4. **[03. Dataset Design & Minimal-Edit Filtering](03-dataset-design.md)** — How we curated `grammarly/coedit` (excluding `paraphrase`), added 25%–30% identity pairs, and built edit-ratio filters.
5. **[04. Stage 2: RLVR (GRPO) on Top of SFT v2](04-stage2-rlvr-grpo.md)** — How single-T4 dual-adapter GRPO works, why tie starvation happened, and how explicit identity SFT replay fixed it.
6. **[06. Redline Suite Master Blueprint](06-redline-suite-master-blueprint.md)** — Why a single 3B LLM hit a latency and domain ceiling on CPU, the complete 100% human / non-LLM dataset catalog, and the 5-engine CPU-native redesign.
7. **[05. Blog Post Material (Full Chronological Story)](05-blog-post-material.md)** — Every experiment, leaderboard table, failure diagnosis, Grammarly Pro 7-day trial comparison, UI engineering lesson, and literature-grounded hardening milestone ready to write from.

---

## 2. How a Draft Flows Through the Production Pipeline

When you type or paste text in the web desk, browser extension, LibreOffice macro, or Microsoft Word add-in, it hits `POST /api/check` in [`app/server_suite.py`](../app/server_suite.py), which runs [`RedlineSuite.check_instant()`](../src/suite_pipeline.py):

```
Raw Draft Text
  │
  ├─► 1. Protected Span Masking (URLs, code `...`, citations [12]/(Smith, 2024), numbers, metrics)
  │      └─ src/rules_engine.py :: _find_protected_spans()
  │
  ├─► 2. Engine 1A — Mechanics, Spelling & Scholarly Usage Rules (< 15 ms)
  │      └─ src/rules_engine.py :: RulesEngine
  │         • SymSpell + wordfreq domain-term protection (protects AfriNORM, Yorùbá, deontic)
  │         • Contractions, fused words, doubled words, misplaced apostrophes, proper-noun brands
  │         • PlainLanguage.gov compound prepositions, pleonasms, Strunk & White Rule 15 litotes
  │         • Swales & Feak academic single-verb elevations, Hyland booster calibration, APA 7 inclusive language
  │
  ├─► 3. Engine 1B — Dependency-Tree Grammar, Clarity & Psycholinguistics (< 10 ms, shared spaCy Doc)
  │      └─ src/syntax_engine.py :: SyntaxEngine
  │         • ERRANT VERB:SVA across intervening prepositional phrases & VERB:FORM after modals/do/have
  │         • Williams & Bizup nominalization unburier via WordNet derivationally_related_forms() + lemminflect
  │         • Generalized passive-to-active (simple, modal, perfect; preserved strategically in academic mode)
  │         • CMOS 6.24 introductory adverbial clause commas & Pinker/Gibson DLT run-on sentence splitting
  │
  ├─► 4. Engine 2 — Redline-GECToR Sequence Tagger (~35–55 ms/sent, 128 MB INT8 ONNX)
  │      └─ src/suite_pipeline.py :: OnnxGectorEngine + src/gector_codec.py
  │         • Non-autoregressive 4,213-tag RoBERTa-base encoder
  │         • Per-tag keep bias: 0.80 word edits, 0.30 proper-noun capitalization, 0.25 punctuation
  │         • Punctuation inserts attached to preceding word for visible editor underlines
  │
  ├─► 5. Engine 4C — Probabilistic MLM Confusion-Set Disambiguator (~15 ms/hit, 0 extra RAM)
  │      └─ src/confusion_engine.py :: ConfusionSetEngine
  │         • Reuses Engine 4B's RoBERTa-base MLM ONNX session
  │         • Chain-rule log-probability ratio across 100+ canonical English confusion sets
  │
  ├─► 6. Engine 3 — Redline-Compress Token-Deletion Tagger (~15–30 ms/sent, 125 MB INT8 ONNX)
  │      └─ src/suite_pipeline.py :: OnnxCompressEngine
  │
  ├─► 7. Engine 4A & 4B — Formality Regressor + Contextual Synonyms & Echoes (~35 ms/sent)
  │      ├─ src/suite_pipeline.py :: OnnxFormalityEngine (125 MB INT8 ONNX, Pavlick score -> Tone badge)
  │      └─ src/lexsub_engine.py :: LexSubEngine (164 MB RoBERTa MLM + WordNet + Coxhead AWL + AI-slop filter)
  │         • Upgrades weak intensifiers ('very good') & vague nouns ('stuff')
  │         • Detects general close content-word echoes and suggests contextual WordNet synonyms
  │
  └─► 8. Engine 5A & 5B — Triage Classifier + Optional Selective Rewriter
         ├─ src/suite_pipeline.py :: OnnxTriageEngine (125 MB INT8 ONNX) flags tangled sentences
         └─ POST /api/rewrite -> CT2RewriterEngine (252 MB Flan-T5-Base CTranslate2 INT8) with retention guards
```

---

## 3. Complete Codebase File Map

### Core Production Engines (`src/`)
| File | Role | Key Classes / Functions |
|---|---|---|
| [`src/suite_pipeline.py`](../src/suite_pipeline.py) | Master 5-engine CPU orchestrator, model auto-downloader, span conflict resolver, and Writing Quality score | `RedlineSuite`, `OnnxGectorEngine`, `OnnxCompressEngine`, `OnnxFormalityEngine`, `OnnxTriageEngine`, `CT2RewriterEngine` |
| [`src/rules_engine.py`](../src/rules_engine.py) | Engine 1A: spelling, punctuation, contractions, proper-noun casing, PlainLanguage, Strunk & White litotes, Swales & Feak EAP, Hyland hedging, APA 7 inclusive rules | `RulesEngine`, `PHRASE_RULES`, `PROPER_NOUN_CASE`, `_find_protected_spans` |
| [`src/syntax_engine.py`](../src/syntax_engine.py) | Engine 1B: `spaCy` dependency-tree SVA, auxiliary verb forms, WordNet nominalization unburier, generalized passive-to-active, CMOS intro commas, Pinker/Gibson run-on splits | `SyntaxEngine`, `_derive_verb_from_noun`, `_conjugate_like` |
| [`src/confusion_engine.py`](../src/confusion_engine.py) | Probabilistic RoBERTa MLM context-sensitive disambiguator across 100+ English homophone/real-word confusion sets | `ConfusionSetEngine`, `CONTENT_CONFUSION_SETS`, `STRICT_CONFUSION_SETS` |
| [`src/lexsub_engine.py`](../src/lexsub_engine.py) | Engine 4B: RoBERTa MLM + Princeton WordNet + Coxhead AWL synonym ranker and general content-word echo detector | `LexSubEngine`, `WEAK_WORD_TARGETS`, `AI_SLOP_BLOCKLIST`, `suggest_echoes` |
| [`src/gector_codec.py`](../src/gector_codec.py) | Shared reversible tokenizer, `lemminflect` morphological transforms, gold tag aligner, and multi-pass tag applier (identical across Kaggle training and CPU inference) | `tokenize_with_spans`, `align_pair_to_tags`, `apply_tags`, `apply_transform` |
| [`src/postprocess.py`](../src/postprocess.py) | Earlier v1 ERRANT diffing and LLM guardrails (kept for the legacy v1 server) | `postprocess_edit`, `extract_edits` |

### Web Server, Writing Desk UI & Integrations (`app/`, `integrations/`)
| File | Role |
|---|---|
| [`app/server_suite.py`](../app/server_suite.py) | Production FastAPI backend (`/api/health`, `/api/check`, `/api/rewrite`), `/word` static mount for Microsoft Word, CORS middleware, `REDLINE_AUTO_DOWNLOAD=1` |
| [`app/static/index_suite.html`](../app/static/index_suite.html) | Single-file editorial web desk: live Grammar & style and always-on Clarity & flow status bar with Stop button, granular per-edit clarity cards, pixel-aligned underline backdrop (`#backdrop`), instant 0 ms offset-shifting `spliceSuggestion()`, session-persistent Ignore, Writing Quality bar, Tone badge |
| [`integrations/browser-extension/`](../integrations/browser-extension/README.md) | Manifest V3 Chrome/Edge/Brave extension (`manifest.json`, `background.js` HTTPS-to-localhost proxy, Shadow DOM `content.js` with formatting-preserving `Range` edits, `popup.html`, `popup.js`, `icons/`) |
| [`integrations/word-addin/`](../integrations/word-addin/README.md) | Microsoft Word Office Add-in (`manifest.xml`, `taskpane.html`, `assets/icon-*.png`): Home ribbon button, selection and full-document checking, occurrence-accurate & >255-char-safe replacement, transparent 2-stage status |
| [`integrations/libreoffice/`](../integrations/libreoffice/README.md) | LibreOffice Writer UNO extension (`RedlineWriter.oxt`, `redline_writer.py`, `build_oxt.py`): top-level `Redline` Writer menu (`XJobExecutor`), native UNO review panel, formatting-preserving `XTextCursor` edits, single-step Undo |

### Kaggle Training Notebooks (`kaggle/`)
| Folder | Stage | Model & Purpose |
|---|---|---|
| [`kaggle/01_strong_baselines/run_strong_baselines.py`](../kaggle/01_strong_baselines/run_strong_baselines.py) | Phase 2 | Evaluated `coedit-large`, `coedit-xl`, `Qwen2.5-3B`, `Qwen2.5-7B` |
| [`kaggle/02_sft_qwen25_3b_lora/train_sft_lora.py`](../kaggle/02_sft_qwen25_3b_lora/train_sft_lora.py) | Iteration 1 | SFT v1 on `Qwen2.5-3B` (2 epochs, proved 1 epoch beats 2) |
| [`kaggle/03_sft_v2_qwen25_3b/train_sft_v2.py`](../kaggle/03_sft_v2_qwen25_3b/train_sft_v2.py) | Iteration 2 | SFT v2 fixing `<clarity>` and tightening `<grammar>` |
| [`kaggle/04_rlvr_grpo_qwen25_3b/train_rlvr_grpo.py`](../kaggle/04_rlvr_grpo_qwen25_3b/train_rlvr_grpo.py) | Iteration 3 | RLVR v1 dual-adapter GRPO (uncovered tie starvation) |
| [`kaggle/05_rlvr_v2_qwen25_3b/train_rlvr_v2.py`](../kaggle/05_rlvr_v2_qwen25_3b/train_rlvr_v2.py) | Iteration 4 | RLVR v2 GRPO + explicit identity SFT replay |
| [`kaggle/06_sft_v3_human_iterater/train_sft_v3.py`](../kaggle/06_sft_v3_human_iterater/train_sft_v3.py) | Iteration 5 | SFT v3 100% real human data (`CoEdIT` + `IteraTeR`) |
| [`kaggle/07_merge_eval/eval_merged_lora.py`](../kaggle/07_merge_eval/eval_merged_lora.py) | Ablation | Proved linear LoRA merging degrades unseen F0.5 (`0.606 -> 0.312`) |
| [`kaggle/08_sft_v4_redline_v2_polish/train_redline_v2.py`](../kaggle/08_sft_v4_redline_v2_polish/train_redline_v2.py) | Iteration 6 | Redline v2.0 multi-sentence polish experiment |
| [`kaggle/09_sft_v5_redline_v2_1_assertive/train_redline_v2_1.py`](../kaggle/09_sft_v5_redline_v2_1_assertive/train_redline_v2_1.py) | Iteration 7 | Redline v2.1 assertive human polish (proved single-LLM CPU ceiling) |
| [`kaggle/10_engine2_redline_gector/train_gector.py`](../kaggle/10_engine2_redline_gector/train_gector.py) | **Production E2** | Trained `Redline-GECToR` (`RoBERTa-base`, 254k non-LLM rows -> INT8 ONNX) |
| [`kaggle/11_engine3_4_compress_formality/train_compress_and_formality.py`](../kaggle/11_engine3_4_compress_formality/train_compress_and_formality.py) | **Production E3 & E4** | Trained `Redline-Compress`, `Pavlick Formality`, and exported `RoBERTa MLM` INT8 ONNX |
| [`kaggle/12_engine5_flan_t5_rewriter/train_rewriter_and_triage.py`](../kaggle/12_engine5_flan_t5_rewriter/train_rewriter_and_triage.py) | **Production E5** | Trained `Triage` INT8 ONNX + `Flan-T5-Base` CTranslate2 INT8 rewriter |

### Evaluation Benchmarks & Verification Scripts (`data/`, `eval/`, `scripts/`)
- [`data/diagnostic_v1.jsonl`](../data/diagnostic_v1.jsonl) — 60-sentence 4-mode benchmark (12 clean identity)
- [`data/heldout_v2.jsonl`](../data/heldout_v2.jsonl) — 40-sentence strictly unseen zero-overlap benchmark (8 clean identity)
- [`data/polish_v2.jsonl`](../data/polish_v2.jsonl) — 40-paragraph multi-sentence polishing benchmark (8 clean identity)
- [`eval/score.py`](../eval/score.py) — Official ERRANT 3.0.2 precision, recall, $F_{0.5}$, identity preservation, and edit-ratio scorer
- [`scripts/01_errant_walkthrough.py`](../scripts/01_errant_walkthrough.py) through [`scripts/07_verify_live_suite.py`](../scripts/07_verify_live_suite.py) — Step-by-step walkthrough, CPU benchmarking, and live endpoint verification scripts

---

## 4. Glossary of Key Linguistic & NLP Concepts Used in Redline

- **Non-autoregressive sequence tagging (GECToR):** Predicting an edit tag for every word in parallel in a single encoder pass (~50 ms) instead of generating tokens left-to-right one by one.
- **Keep bias:** A scalar bonus added to the `$KEEP` logit during GECToR inference. Higher keep bias increases precision (fewer false edits); lower per-tag keep bias unlocks subtle capitalization (`0.30`) and punctuation (`0.25`) edits without harming word precision.
- **Confusion set & chain-rule MLM scoring:** A set of commonly confused real words (e.g., `{stationary, stationery}`). By masking the slot and comparing $\log P(\text{candidate} \mid \text{context}) - \log P(\text{original} \mid \text{context})$ using a bidirectional Masked Language Model (with chain-rule decomposition for multi-subword words), Redline catches real-word typos without fragile keyword lists.
- **Nominalization:** Turning an action verb into an abstract noun (`analyze` -> `analysis`, `demonstrate` -> `demonstration`), forcing a weak light verb (`conduct`, `give`, `perform`) to carry the sentence. Unburying nominalizations restores clear actors and actions (Williams & Bizup).
- **Dependency Locality Theory (DLT):** Gibson's (1998) psycholinguistic model (popularized by Pinker) showing that comprehension cost grows with linear distance between syntactically linked words (like subject and verb) and with deeply stacked clauses.
- **Litotes:** An indirect affirmative formed by negating a negative (`not uncommon`, `not unlikely`, `did not remember`), which Strunk & White (Rule 15) advise tightening into direct affirmative phrasing (`common`, `likely`, `forgot`).
- **Metadiscourse (Hedges vs. Boosters):** Hyland's (2005) framework for how writers signal stance. Academic prose tempers absolute boosters (`prove without a doubt`, `obviously`) with calibrated hedges (`strongly indicate`, `evidently`), while everyday business writing trims apologetic hedges (`just`, `I just wanted to`) for confident delivery.
- **Identity preservation rate:** The percentage of already-clean sentences left 100% untouched. High identity preservation is the defining difference between a trustworthy writing assistant and an over-editing LLM.

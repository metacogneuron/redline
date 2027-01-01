# 06. Redline Suite: CPU-Native Modular Architecture & Complete Dataset Blueprint

> Navigation: [00. Project Guide](00-project-guide.md) | Prev: [05. Blog Post Material](05-blog-post-material.md) | Next: [07. Linguistic & Editorial Foundations](07-linguistic-and-editorial-foundations.md)

## Why We Are Moving Beyond a Single 3B Autoregressive LLM

Two hard facts from our v1 and v2 experiments proved that one 3B autoregressive LLM cannot match Grammarly Pro on CPU:

1. **Speed:** `Qwen2.5-3B-Instruct` generates one token per forward pass. On a 2-vCPU ARM64 VM, a 255-word paragraph took **231.8 seconds** (~4 minutes). In contrast, our real CPU benchmark of an Apache-2.0 non-autoregressive GECToR ONNX tagger (`proofbird/gector-bert-en`, FP32, before INT8 quantization) ran in **62 ms/sentence** (685 MB peak RAM) with **0 false positives** on clean academic prose.
2. **Task Interference & Domain Narrowing:** Asking one 3B model to handle strict grammar, conciseness, stronger synonyms, clause reorganization, and tone simultaneously caused trade-offs. Fine-tuning on Wikipedia/ArXiv revisions improved precision but suppressed everyday business/essay polishing.

Grammarly Pro solved both problems before LLMs by using a **5-engine modular CPU pipeline** where fast non-autoregressive models handle 90% of edits in milliseconds and a compact rewriter runs only on flagged sentences.

---

## Verified Complete Human Dataset Catalog (Zero LLM-Generated Text)

Every dataset below was audited firsthand for availability, splits, columns, and task fit.

### 1. Grammar & Fluency (Engine 2: Redline-GECToR)
| Dataset | Source / HF ID | Verified Size | Role |
|---|---|---:|---|
| **C4_200M (Cleaned)** | `512duncanl/c4_200m_cleaned_365k` | 365,369 rows | Stage A broad grammar pre-adaptation (rule/backtranslation noise on human C4 web text) |
| **CoEdIT (`gec`)** | `grammarly/coedit` (`task == "gec"`) | 19,823 rows | Stage B high-precision human grammar edits |
| **WI+LOCNESS (BEA-2019)** | `512duncanl/wi_locness_detokenized` | Cambridge human essays | Stage B authentic learner + native essay grammar edits |
| **JFLEG** | `jhu-clsp/jfleg` | 755 val / 748 test (4 human refs) | `validation` for fluency GEC training; **`test` strictly held out** for benchmark scoring |
| **IteraTeR Fluency** | `wanyu/IteraTeR_human_sent`, `wanyu/IteraTeR_full_sent` | 1,516 + 47,897 filtered | Real human ArXiv/Wikipedia/Wikinews fluency edits |

### 2. Conciseness & Token Deletion (Engine 3: Redline-Compress + Engine 5)
| Dataset | Source / HF ID | Verified Size | Role |
|---|---|---:|---|
| **Google Sentence Compression** | `sentence-transformers/sentence-compression` | 180,000 rows | Real human deletion-based news sentence compression |
| **CoEdIT (`simplification`, `clarity`)** | `grammarly/coedit` | 12,692 rows | Shortening & wordiness removal |
| **IteraTeR Shortening** | `wanyu/IteraTeR_full_doc`, `IteraTeR_full_sent` | Filtered `<= 0.80` length | Real human academic/editorial tightening |
| **PlainLanguage.gov Lexicon** | US Federal Plain Language Guidelines (Public Domain) | 300+ rules | Deterministic wordy idioms, buried verbs, pleonasms |

### 3. Sentence Reorganization, Fusion, Splitting & Flow (Engine 5: Redline-Rewrite)
| Dataset | Source / HF ID | Verified Size | Role |
|---|---|---:|---|
| **DiscoFuse** | `google-research-datasets/discofuse` | 16.3M Wikipedia / 43.3M Sport | Sampled 25k real human sentence fusions (merges choppy sentences with discourse connectives) |
| **WikiSplit++** | `cl-nagoya/wikisplit-pp` | 504,375 train (with NLI entailment score) | Sampled 20k high-entailment (`>= 0.90`) human sentence splits (breaks tangled run-ons) |
| **PAWS** | `google-research-datasets/paws` | 49,401 labeled (`label == 1`) | Real human meaning-preserving clause/word-order paraphrases |
| **IteraTeR Doc & Sent** | `wanyu/IteraTeR_human_doc`, `wanyu/IteraTeR_full_doc` | 481 + 29,848 paragraphs | Multi-sentence human clarity & coherence edits |
| **CoEdIT (`coherence`, `clarity`, `paraphrase`)** | `grammarly/coedit` | 27,238 rows | Filtered clarity, coherence (minus marker-only spam), and moderate rephrasing |
| **ArgRewrite** | `github.com/omidkashefi/ArgRewrite` | Multi-draft student essays | Authentic essay-level human revisions |

### 4. Formality, Academic & Casual Register (Engine 4: Formality Scorer + Engine 5)
| Dataset | Source / HF ID | Verified Size | Role |
|---|---|---:|---|
| **Pavlick Formality Scores** | `osyvokon/pavlick-formality-scores` | 9,274 train / **2,000 test** | Continuous human formality ratings across News, Emails, Blogs, Answers |
| **WikiAuto + ASSET + Turk** | `GEM/wiki_auto_asset_turk` | 483,801 train | Forward = formal -> `<casual>`; Reverse (high AWL diff) = plain -> `<academic>` |
| **WikiLarge Simplification** | `bogdancazan/wikilarge-text-simplification` | 148,843 train | Additional human plain-English `<casual>` / `<academic>` register pairs |
| **Wiki Neutrality Corpus (WNC)** | `github.com/rpryzant/neutralizing-bias` + `coedit neutralize` | 180k+ / 10,570 rows | Objective, neutral, non-biased editorial tone |

### 5. Stronger Synonyms / Contextual Lexical Substitution (Engine 4: Redline-LexSub)
| Resource | Source / Location | Role |
|---|---|---|
| **SWORDS** | `github.com/p-lambda/swords` | Gold human benchmark for contextual word substitution |
| **WordNet + WordFreq + Coxhead AWL** | Open lexical databases | Meaning-preserving synonym filter + register/strength ranking |

### 6. Strictly Held-Out Standard Benchmarks (Never Used in Training)
- **Grammar:** `jhu-clsp/jfleg` (`test`, 748 sentences, 4 human refs), `data/diagnostic_v1.jsonl`, `data/heldout_v2.jsonl`.
- **Editing / Clarity / Conciseness:** `bzz2/EditEval` (`asset`, `iterater_clarity`, `iterater_coherence`, `iterater_fluency`), `data/polish_v2.jsonl`.
- **Formality:** `osyvokon/pavlick-formality-scores` (`test`, 2,000 sentences).
- **Stronger Synonyms:** `p-lambda/swords` (`test`).

---

## The 5-Engine CPU-Native Redline Suite Architecture

| Engine | Architecture & Size (INT8 ONNX / CT2) | Measured / Target CPU Latency | What It Fixes |
|---|---|---:|---|
| **1. Mechanics & Style Rules** | `spaCy` (`ner` disabled) + `SymSpell` + PlainLanguage/Buried-Verb/Passive/Idiom/Register engine (~150 MB RAM) | **15–25 ms / paragraph** | Spelling typos, capitalization, spacing, wordy idioms (`due to the fact that`), buried verbs (`made a decision`), pleonasms, passive voice, contractions, protected spans |
| **2. Redline-GECToR** | Non-autoregressive `RoBERTa-base` / `DeBERTa-v3-base` 5k-tag sequence tagger (~110 MB INT8 ONNX) | **30–55 ms / sentence** | Always-on objective grammar (SVA, tense, verb form, prepositions, articles, plurals, collocations) in 1–2 parallel passes; zero paraphrasing |
| **3. Redline-Compress** | Non-autoregressive `DeBERTa-v3-small` token-deletion tagger (~65 MB INT8 ONNX) | **20–35 ms / sentence** | Cuts filler clauses and redundant modifiers in 1 pass for `Concise` and `Standard` modes |
| **4. Redline-LexSub & Formality** | `DeBERTa-v3-small` Formality Regressor + 1-pass Masked LM (`RoBERTa-base` / `ModernBERT-base` INT8 ONNX) + WordNet/AWL filter (~180 MB RAM) | **30–50 ms / sentence** | Scores tone (`-1.0` casual to `+1.0` academic), flags weak words (`very good`, `stuff`, `get`), predicts stronger context-fitting synonyms |
| **5. Redline-Rewrite (Selective)** | Compact Encoder-Decoder **`google/flan-t5-base` (250M)** exported to **CTranslate2 INT8** (~250 MB RAM), gated by a 15 ms Triage Classifier | **0 ms on clean sents; 350–700 ms on flagged sents** | Full-sentence / 2-sentence structural reorganization, sentence fusion (`DiscoFuse`), splitting (`WikiSplit++`), and deep register shift (`Standard`, `Academic`, `Concise`, `Casual`) — shown as Grammarly-style clarity rewrite cards |

### Total Footprint & Speed on Your 2-vCPU ARM64 VM
- **Total RAM:** ~850 MB (vs ~2.4 GB for `Qwen2.5-3B` alone; leaves > 6 GB RAM free on your 11 GB VM).
- **Instant pass (Engines 1–4) on a 255-word paragraph:** **~0.4 to 0.7 seconds total** (vs **231.8 seconds** with `Qwen2.5-3B` — over **300x faster**).
- **Selective Clarity Rewrite (Engine 5):** runs asynchronously or only on the 1–3 flagged sentences in ~0.5 seconds each, never blocking instant grammar, spelling, wordiness, or synonym underlines.

---

## Clean Build Order (Verify Every Engine Independently Before Combining)

1. **Phase A — Engine 1 (Instant Mechanics, Spelling, Idioms, Buried Verbs, Passive Voice, Register Rules):**
   - Build locally in `src/rules_engine.py` with `SymSpell` + `spaCy` dependency patterns + PlainLanguage/AWL lexicons.
   - Verify < 25 ms/paragraph and 0 false positives on clean benchmarks.
2. **Phase B — Engine 2 (Redline-GECToR Always-On Grammar Tagger):**
   - Train custom `RoBERTa-base` / `DeBERTa-v3-base` GECToR tagger on Kaggle T4 (Stage A: `C4_200M_cleaned_365k`, Stage B: `CoEdIT gec` + `WI+LOCNESS` + `JFLEG val` + `IteraTeR fluency` + 20% identity).
   - Export to INT8 ONNX; verify F0.5 >= 0.85 on `diagnostic_v1` + `heldout_v2` + `JFLEG test` at < 60 ms/sentence.
3. **Phase C — Engine 3 (Redline-Compress) & Engine 4 (Formality Regressor + Contextual Synonym Engine):**
   - Train `DeBERTa-v3-small` token-deletion tagger on `sentence-compression` + `CoEdIT` + `IteraTeR` (fast ~30 min Kaggle run).
   - Train Apache-2.0 `DeBERTa-v3-small` formality regressor on `pavlick-formality-scores` (~10 min Kaggle run; evaluate Pearson/Spearman correlation on 2,000-row `test` split).
   - Build 1-pass Masked LM + WordNet/AWL synonym ranker; evaluate on **SWORDS**.
4. **Phase D — Engine 5 (Selective `flan-t5-base` Structural Rewriter + Triage Classifier):**
   - Train `flan-t5-base` (250M) on Kaggle T4 using the full multi-dataset structural mix (`DiscoFuse` + `WikiSplit++` + `PAWS` + `IteraTeR doc/sent` + `CoEdIT` + `WikiAuto/WikiLarge` + `WNC` + `ArgRewrite` + `JFLEG` + `Sentence Compression`).
   - Export to CTranslate2 INT8; verify real structural reorganization on `polish_v2.jsonl` + `EditEval` at < 700 ms/sentence.
5. **Phase E — Unified Suite Server, Real-Time Web Desk & VM Deployment:**
   - Replace `llama-server` with the unified 5-engine ONNX/CTranslate2 FastAPI service on the ARM64 VM.
   - Two-stage streaming UI: instant underlines (Engines 1–4) appear in < 0.7s, followed by blue "Clarity Rewrite" cards (Engine 5) for flagged sentences.
   - Benchmark end-to-end latency, accuracy, and voice preservation, then publish clean v2 releases to GitHub and Hugging Face.

# 05. Blog Post Material: Building a Voice-Preserving Writing Assistant from Scratch

> Navigation: [00. Project Guide](00-project-guide.md) | Prev: [04. Stage 2 RLVR](04-stage2-rlvr-grpo.md) | Next: [06. Master Blueprint](06-redline-suite-master-blueprint.md) | Literature Survey: [07. Linguistic & Editorial Foundations](07-linguistic-and-editorial-foundations.md)

This document records every experiment, hypothesis, failure, metric, scholarly source, and engineering lesson from building Redline on Kaggle GPUs and deploying it to an ARM64 CPU VM.

---

## 1. The Motivation (Why General LLMs Fail as Writing Assistants)

- General instruction LLMs (like Qwen, Llama, GPT, Claude) do not edit your writing; they **paraphrase** it into generic prose.
- Example from our own benchmark (`heldout_v2.jsonl`, `hac007`):
  - Original: *"The adapter is tiny; also, it merges cleanly with the base weights."*
  - Base `Qwen2.5-3B-Instruct`: *"The adapter is diminutive; moreover, it integrates seamlessly with the base weights."* (Classic AI-slop over-editing.)
- Goal: Build an objective, general-purpose writing assistant (not personalized to one author) supporting four explicit modes (`<grammar>`, `<clarity>`, `<conciseness>`, `<academic>`) that fixes real flaws while leaving valid phrasing untouched.
- How Grammarly worked before LLMs: layered pipeline of rules, n-gram models, and **GECToR** (2020, Grammarly Research: encoder-only Transformer predicting token-level edit tags like `$KEEP`, `$DELETE`, `$REPLACE` in one non-autoregressive pass) plus small seq2seq models (later **CoEdIT**, built on Flan-T5) for clarity and tone.

---

## 2. Phase 1: Linguistic Foundations and Evaluation Harness

- Standard generation metrics (BLEU, ROUGE) fail for writing correction because 90%+ of tokens do not change.
- Standard GEC tooling:
  - **ERRANT** (`errant 3.0.2` + spaCy `en_core_web_sm`): aligns original and corrected sentences token by token and classifies each edit into operation (`M` missing, `U` unnecessary, `R` replacement) + linguistic category (`R:VERB:SVA`, `R:PREP`, `M:DET`, `R:SPELL`, `R:OTHER`).
  - **M2 format**: `S <source>` followed by `A <start> <end>|||<tag>|||<correction>...` (or `noop` for clean sentences).
  - **F0.5 score**: weights **precision twice as heavily as recall**, because a false positive (changing correct text) destroys writer trust faster than a missed subtle tweak.
- Extra voice-preservation metrics we added in `eval/score.py`:
  1. **Identity preservation rate**: fraction of already-clean sentences left 100% untouched.
  2. **Token edit ratio**: fraction of source tokens touched vs. gold reference (catches paraphrasing immediately).
- Benchmarks built:
  - `data/diagnostic_v1.jsonl`: 60 sentences (15 per mode, 12 clean identity sentences, 65 gold edits). Gold mean edit ratios: `<grammar>` 0.13, `<academic>` 0.23, `<conciseness>` 0.33, `<clarity>` 0.38.
  - `data/heldout_v2.jsonl`: 40 completely unseen sentences (10 per mode, 8 clean identity sentences) with **zero pattern overlap** with any synthetic rule.

---

## 3. Phase 2: Benchmarking the Best Open Models (Why Training Was Justified)

We first ran two small CPU baselines locally (`flan-t5-base` zero-shot and `vennify/t5-base-grammar-correction`), then pushed a Kaggle T4x2 GPU benchmark to test the strongest open-weight editing models (`grammarly/coedit-large`, `grammarly/coedit-xl`, `Qwen2.5-3B-Instruct`, `Qwen2.5-7B-Instruct`).

### 6-Model Baseline Leaderboard (`diagnostic_v1.jsonl`)

| Model | Params | Overall F0.5 | Precision | FP | `<grammar>` | `<clarity>` | `<conciseness>` | `<academic>` | Identity Preserved |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `flan-t5-base` (zero-shot) | 250M | 0.159 | 0.217 | 18 | 0.278 | 0.100 | 0.395 | 0.000 | 9/12 (75%) |
| `grammarly/coedit-xl` | 3B | 0.255 | 0.247 | 58 | 0.857 | 0.000 | 0.060 | 0.217 | 7/12 (58%) |
| `grammarly/coedit-large` | 770M | 0.350 | 0.375 | 30 | 0.857 | 0.000 | 0.203 | 0.165 | 8/12 (67%) |
| `vennify/t5-base-gec` | 250M | 0.367 | 0.727 | 3 | 0.870 | 0.000 | 0.000 | 0.000 | 11/12 (92%) |
| `Qwen2.5-7B-Instruct` | 7B | 0.393 | 0.370 | 58 | 0.857 | 0.532 | **0.377** | 0.123 | 5/12 (42%) |
| **`Qwen2.5-3B-Instruct`** | 3B | **0.398** | 0.370 | 63 | **0.926** | **0.566** | 0.227 | **0.265** | **4/12 (33%)** |

Notable failure modes from baselines:
- `flan-t5-base` zero-shot flipped meaning (`timeout was increased` -> `timeout was reduced`; `not unlikely` -> `not likely`) and hallucinated a summary (`Only a tiny bit of the data contained formatting errors.` -> `The data was readable.`).
- `vennify/t5-base-gec` changed technical jargon (`F0.5 weights precision` -> `F0.5 weighs precision`).
- `grammarly/coedit-xl` changed `precision matters more than recall` to `accuracy is more important than recall`.
- `Qwen2.5-3B-Instruct` and `Qwen2.5-7B-Instruct` understood all 4 modes best, **but even with a strict minimal-edit system prompt, they rewrote 67% and 58% of clean sentences** (33% and 42% identity preservation, 58 to 63 false positives).
- Decision: Select **`Qwen/Qwen2.5-3B-Instruct`** as the base model to fine-tune (strongest base capability, fits Kaggle T4 GPU in FP16, and runs 4-bit quantized on CPU).

---

## 4. Phase 3 & 4: Iterative Training Experiments (SFT -> RLVR -> 100% Human Data)

Every training run used LoRA (`r=16, alpha=32`, ~29.9M trainable params = 0.96% of 3.1B, FP32 adapter weights with FP16 base model + gradient checkpointing on a single Kaggle Tesla T4 15.6 GB) and **exact completion-only loss masking** (cross-entropy computed only on assistant output tokens).

### Practical Kaggle Gotcha Caught Early
- Kaggle ships `torchao==0.10.0`, which crashes `peft`'s `get_peft_model` (`only versions above 0.16.0 are supported`). Uninstalling `torchao` before importing `peft` solved it cleanly.

### Iteration 1: `SFT v1` (2 Epochs, CoEdIT + Regex Reverse-Corruptions + 25% Identity Pairs)
- Data: `grammarly/coedit` (69,071 rows, Apache-2.0) with all **15,370 `paraphrase` rows excluded** (paraphrasing teaches voice erasure), filtered by edit ratio, plus regex reverse-corrupted `<academic>` and `<conciseness>` pairs, plus **25% identity pairs (`clean -> clean`)** in every mode (28,539 total train rows).
- Training: Smooth convergence (`loss 0.3422 -> 0.1143` over Epoch 1, ~2.7h/epoch).
- Result on `diagnostic_v1.jsonl`:
  - **Epoch 1**: **0.622 F0.5** (+22.4 over base!), Precision doubled (`0.370 -> 0.735`), FPs dropped from 63 to 9, Identity jumped `33% -> 83%`.
  - **Epoch 2**: Dropped to **0.578 F0.5** (began overfitting CoEdIT's noisy simplification pairs), proving **1 epoch** is better than 2.
  - **Diagnosed gap**: `<clarity>` collapsed from `0.566` (base) to `0.192` because CoEdIT's `coherence` split (10,616 rows) mostly contains multi-sentence transitions rather than single-sentence clarity edits.

### Iteration 2: `SFT v2` (1 Epoch, Fixed Single-Sentence `<clarity>`, Tighter `<grammar>`, + Unseen `heldout_v2.jsonl`)
- Changes: Dropped multi-sentence `coherence`, tightened `<grammar>` filter to `edit_ratio <= 0.25` with 30% identity pairs, added general buried-verb/vague-subject `<clarity>` reverse-corruptions.
- Fairness audit: Created `heldout_v2.jsonl` (40 sentences, zero pattern overlap with regex rules) to verify true OOD generalization.
- Results:
  - `diagnostic_v1.jsonl`: **0.622 F0.5**, `<clarity>` recovered `0.192 -> 0.595` (P=1.000), `<grammar>` `0.758 -> 0.833`, Identity **11/12 (92%)**.
  - Unseen `heldout_v2.jsonl`: **0.521 F0.5** (vs Base Qwen `0.365`), **8/8 (100%) Identity**, `<academic>` `0.484` (vs Base `0.194`), `<grammar>` 100% recall.
- **Diagnosed subtle bug**: CoEdIT's Wikipedia `simplification` data taught `<conciseness>` to replace opening concrete nouns with pronouns (`The cluster went offline` -> `It was down`; `The two teams collaborated` -> `They worked`).

### Iteration 3: `RLVR v1` (GRPO with Verifiable Rewards)
- Architecture trick (Single-T4 Dual-Adapter GRPO): Loaded `Qwen2.5-3B-Instruct` once in FP16 and attached `lora_adapter_v2` twice via PEFT: `"policy"` (trainable) and `"ref"` (frozen KL anchor, adding only 114 MB instead of a second 6.2 GB base model).
- Verifiable reward (`-1.0` to `+1.0`): Word-span F0.5 + exact identity reward (`+1.0`) - no-op penalty (`-0.25`) - **pronoun-erasure penalty (`-0.40`)** - over-edit penalty - guardrail penalty (`-0.60`) + conciseness length bonus (`+0.10`).
- Training: 2,400 prompts, $G = 4$ rollouts, 111 optimizer steps (~129 min on T4).
- Results:
  - `diagnostic_v1.jsonl`: **0.654 F0.5** (highest single-model main score!), `<clarity>` `0.652`, `<conciseness>` `0.714`.
  - Unseen `heldout_v2.jsonl`: `<grammar>` jumped `0.833 -> 0.909` (100% recall!), `<conciseness>` `0.366 -> 0.405`, pronoun erasure eliminated!
- **Classic GRPO Lesson — Tie Starvation**: 1,510 of 2,400 prompts tied at `std == 0` (mostly identity prompts already scoring `+1.0, +1.0, +1.0, +1.0`), starving identity restraint of gradients while edited prompts kept updating. Identity preservation dropped (`92% -> 67%` main, `100% -> 75%` unseen).

### Iteration 4: `RLVR v2` (GRPO + Explicit Identity SFT Replay)
- Fixes: Added explicit completion-only **identity SFT replay loss (`weight = 0.35`)** on every identity prompt (even on ties), removed the `+0.10` length bonus, raised KL anchor (`beta = 0.04 -> 0.10`), lowered LR (`1.5e-5 -> 8e-6`), added `0.25` span-location partial credit for valid synonyms in `<academic>`/`<clarity>`.
- Training: 1,600 prompts, 104 optimizer steps, 400 identity replays (~93.7 min on T4).
- Results:
  - `diagnostic_v1.jsonl`: **0.633 F0.5**, **11/12 (92%) Identity** — beat or tied `SFT v2` on every column (zero regressions).
  - Unseen `heldout_v2.jsonl`: **8/8 (100%) Identity**, **0.632 Precision** (only 7 FPs), `<grammar>` **0.909**, `<conciseness>` **0.455**.
  - **Remaining bottleneck (data, not algorithm)**: Unseen `<academic>` collapsed to `0.000` (`EditRatio = 0.02`) because `coedit`'s `neutralize` split is Wikipedia bias removal, not academic register transfer.

### Iteration 5: `SFT v3` (100% Real Human Data — Zero LLM Text, Zero Regex Rules)
- Constraint: No LLM-generated training data.
- Found verified 100% human revision corpus on Hugging Face: **`wanyu/IteraTeR_human_sent`** (3,254 gold) + **`wanyu/IteraTeR_full_sent`** (157,579 real human revisions from arXiv papers, Wikipedia, and Wikinews; ACL 2022).
- Filtered out `meaning-changed`, raw LaTeX/wiki markup, and pronoun erasure; combined with `grammarly/coedit` (excluding `paraphrase`) + 23% to 30% identity pairs (31,392 pure human rows, 1 epoch).
- Results:
  - **20/20 (100%) Identity Preservation** across both benchmarks (`12/12` main + `8/8` unseen).
  - Unseen `heldout_v2.jsonl`: **0.580 F0.5** (new single-model record!), **0.765 Precision** (only 4 FPs across 40 sentences!), `<grammar>` **0.938 (P=1.000)**, `<academic>` **0.698**!
  - Quiet on `<clarity>` (`0.000` unseen) because IteraTeR clarity edits are mostly tiny scientific qualifiers rather than structural untangling.

---

## 5. Combining Specialists: Why Linear LoRA Merging Failed and Mode Routing Won

Because `v3_human` and `rlvr_v2` share the exact same frozen `Qwen2.5-3B-Instruct` base model, we tested two ways to combine them:

| Setup | `diagnostic_v1` F0.5 | `diagnostic_v1` ID | **Unseen `heldout_v2` F0.5** | **Unseen `heldout_v2` ID** | Unseen `<grammar>` | Unseen `<academic>` | Unseen `<conciseness>` | Unseen `<clarity>` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base `Qwen2.5-3B-Instruct` | 0.398 | 33% | 0.365 | 50% | 0.972 | 0.194 | 0.204 | 0.417 |
| Linear LoRA Merge `50/50` | 0.570 | 100% | 0.312 | 100% | 0.893 | 0.000 | 0.000 | 0.000 |
| Linear LoRA Merge `60/40` | 0.552 | 100% | 0.312 | 100% | 0.893 | 0.000 | 0.000 | 0.000 |
| **Multi-Adapter Mode Routing** | **0.622** | **92%** | **0.606** | **100%** | **0.938** | **0.698** | **0.455** | **0.208** |

- **Why linear merging failed**: Independently trained LoRA adapters have unaligned low-rank subspaces; averaging them caused **destructive interference** that wiped out all three style modes on unseen text.
- **Why multi-adapter mode routing won**: Routing `<grammar>` + `<academic>` to `v3_human` and `<clarity>` + `<conciseness>` to `rlvr_v2` achieved **0.606 F0.5** on unseen text (**+24.1 points** over base Qwen2.5-3B), **0.727 precision**, and **100% unseen identity preservation** with zero interference.

---

## 6. Phase 5 & 6: Guardrails, ARM64 Deployment, and Real-World Bugs Caught Live

- **Deterministic Post-Processing (`src/postprocess.py`)**:
  - Uses ERRANT to extract atomic edits with exact character offsets and human-readable labels.
  - Guardrails: protected spans (numbers, citations `[12]` / `(Smith, 2024)`, inline code, URLs, metric names like `F0.5`), antonym/negation flip guard, opening-noun pronoun-erasure guard (lifted `diagnostic_v1` identity from 92% to **100%**), and selective edit reconstruction.
- **Production Stack on Oracle Cloud Always Free ARM64 VM** (2 vCPUs, 11 GB RAM, no GPU, Caddy HTTPS):
  - Native ARM64 `llama.cpp` (`llama-server`) loading ONE 2.0 GB `qwen2.5-3b-instruct-q4_k_m.gguf` base model + BOTH 58 MB F16 GGUF LoRA adapters (`--lora-init-without-apply`), hot-swapping adapters per request (`~2.3 GB` total RAM used, `7.6 GB` free).
  - FastAPI backend + editorial two-pane web UI with inline color-coded underlines, Accept/Dismiss cards, and live "Voice kept: X%" meter.
- **Three real-world bugs caught during live dogfooding**:
  1. **Edit-budget bug on short messy sentences**: On `"Hello my name is samuel and i am 24 years old"`, the model fixed all 5 mechanical errors, but `5 / 11 = 0.455 > 0.45` tripped the runaway-rewrite guardrail! Fix: exclude mechanical `*:PUNCT` and `*:ORTH` edits from the rewrite budget.
  2. **Punctuation insertion spacing**: ERRANT places missing commas at the start of the next word, causing `"Hello ,my"`. Fix: attach inserted punctuation cleanly to the preceding word.
  3. **CPU latency UX on long drafts**: At ~1.4 tokens/sec on 2 ARM64 vCPUs, a 255-word AfriNORM academic abstract took 231.8s (though it scored **100% voice kept** with zero false positives on `AfriNORM`, `Yorùbá`, `Igbo`, and `deontic`!). Fix: switched to NDJSON sentence-by-sentence streaming (`/api/check-stream`) with live progress and a Stop button.


---

## 7. Trying to Make a Single 3B LLM Polish Like Grammarly Pro (Redline v2.0 & v2.1)

After deploying v1, live testing revealed a major product gap: v1 was **too conservative**. Because it trained with 25% to 30% identity pairs, strict edit budgets, and single-sentence inputs only, it fixed grammar accurately but returned "No changes needed" on flat, wordy, or awkward drafts that Grammarly Pro would polish.

We redesigned the modes so grammar is **always fixed** in every mode, and the four modes represent four styles of polish (`<standard>`, `<academic>`, `<concise>`, `<casual>`) across multi-sentence paragraphs. We created a new 40-paragraph benchmark (`data/polish_v2.jsonl`, 8 clean identity + 32 rough/wordy/stiff paragraphs).

### Iteration 6: `Redline v2.0` (`SFT v4`, 27,626 100% Human Rows, Multi-Sentence)
- Combined `grammarly/coedit` (including filtered moderate `paraphrase`), `wanyu/IteraTeR_human_doc` + `IteraTeR_full_doc` (8,659 real human paragraph revisions), `IteraTeR_sent`, and `GEM/wiki_auto_asset_turk` (8,000 plain-English rewrites for `<casual>`). Lowered identity pairs from 25–30% down to 10%.
- Results on `polish_v2.jsonl` and unseen grammar:
  - **10/10 (100%)** on unseen grammar under `<standard>` (8/8 fixed, 2/2 clean preserved).
  - Real register shifts in `<casual>` (`EditRatio = 0.24`, 100% identity) and clean multi-sentence merging (`std005`, `con007`).
  - **Still too timid** on `<standard>` (`0.09`), `<concise>` (`0.07`), and `<academic>` (`0.03`).
  - **Root causes discovered**: (1) `IteraTeR_full_doc` included 1-word tweaks inside 100-word paragraphs (effectively acting like 95% copy-through), and (2) `coedit coherence` taught the model to insert `"Therefore,"` and `"As a result,"` mechanically into clean paragraphs (`std009`, `std010`).

### Iteration 7: `Redline v2.1` (`SFT v5`, 20,000 Assertive Human Rows)
- Four targeted data fixes (still 100% human, zero LLM data):
  1. Enforced minimum `edit_ratio >= 0.18` on all polish pairs (keeping `>= 0.02` only on the 15% always-on GEC slice).
  2. Stripped discourse-marker-only insertions (`Therefore,`, `As a result,`, `However,`) from `coedit coherence`.
  3. Used **reversed** `GEM/wiki_auto_asset_turk` (`plain English -> formal Wikipedia prose`) for `<academic>` register elevation.
  4. Required >= 20% word-count reduction (`t_words <= 0.80 * s_words`) for `<concise>`.
- Results (`polish_v2.jsonl`):

| Model | Overall F0.5 | `<standard>` | `<academic>` | `<concise>` | `<casual>` | Identity Kept | Avg Edit Ratio (Gold 0.56) | Unseen Grammar |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base `Qwen2.5-3B-Instruct` | 0.268 | 0.242 | 0.264 | 0.412 | 0.160 | **0/8 (0%)** | 0.55 | (over-edits) |
| Redline v2.0 (27.6k human) | 0.173 | 0.294 | 0.053 | 0.105 | 0.180 | 6/8 (75%) | 0.11 | **10/10** |
| Redline v2.1 (20k assertive) | 0.207 | **0.345** | 0.094 | 0.202 | 0.149 | 6/8 (75%) | 0.13 | 8/10 |

- **The Fundamental Lesson We Proved**:
  - Public human editing corpora (`CoEdIT`, `IteraTeR`, `WikiAuto`) come from Wikipedia, ArXiv, and news copy-editing—not everyday workplace emails or student essays. Fine-tuning a 3B LLM on them narrowed its distribution and suppressed its general-English polishing ability, while keeping autoregressive CPU latency unbearably slow (**231.8 seconds** for a 255-word abstract).
  - Meanwhile, Grammarly Pro existed **before LLMs** and ran **instantaneously on CPU**.

---

## 8. The Architectural Pivot: The 5-Engine CPU-Native Redline Suite

Instead of forcing one slow 3B autoregressive LLM to generate every word sequentially on CPU, we rebuilt Redline the way Grammarly Pro actually worked pre-LLM: a **modular 5-engine pipeline** of non-autoregressive ONNX INT8 encoders, deterministic linguistic parsers, and a compact selective CTranslate2 INT8 rewriter.

### Proof-of-Concept CPU Benchmark That Triggered the Pivot
- `spaCy en_core_web_sm` on a 185-word, 6-sentence paragraph: **40.5 ms** (drops to ~15–25 ms with NER disabled).
- Open Apache-2.0 GECToR ONNX tagger (`proofbird/gector-bert-en`, FP32 before INT8): **62 ms/sentence** (685 MB RAM, 0 false positives on clean prose)—~250x faster than `Qwen2.5-3B`. Because Proofbird trained only on Wikipedia, it scored `0.658` on `diagnostic_v1` and `0.750` on `heldout_v2` (missing spelling typos and several verb/article errors), proving why training our own GECToR tagger on a full GEC curriculum would win.

### Complete 100% Human / Non-LLM Dataset Audit (No More Missing Datasets)
We audited every major open dataset before training a single model:
- **Grammar (Engine 2):** `512duncanl/c4_200m_cleaned_365k` (365k), `512duncanl/wi_locness_detokenized` (38.7k Cambridge essays), `grammarly/coedit` (`gec`, 19.8k), `jhu-clsp/jfleg` (`validation` for training, `test` 748 rows strictly held out), `wanyu/IteraTeR` fluency.
- **Conciseness (Engine 3):** `sentence-transformers/sentence-compression` (180k human news compressions), `coedit` (`simplification`, `clarity`), `IteraTeR` shortening, plus public-domain **PlainLanguage.gov** rules.
- **Formality & Synonyms (Engine 4):** `osyvokon/pavlick-formality-scores` (9,274 train / 2,000 strictly held-out test across news, emails, blogs, answers), Princeton **WordNet**, `wordfreq`, and an AI-slop blocklist.
- **Structural Reorganization & Triage (Engine 5):** `google-research-datasets/discofuse` (59M human sentence fusions), `cl-nagoya/wikisplit-pp` (504k human sentence splits with NLI entailment >= 0.90), `google-research-datasets/paws` (49k meaning-preserving clause reorderings), `coedit`, `IteraTeR`, `GEM/wiki_auto_asset_turk`, `bogdancazan/wikilarge-text-simplification`, `sentence-compression`, and `jfleg val`.

### All Five Trained & Verified Engines

1. **Engine 1 — Instant Mechanics, Spelling, Idioms, Passive Voice & Register (`src/rules_engine.py`)**:
   - `SymSpell` + `wordfreq` domain-term guard (protects `AfriNORM`, `Yorùbá`, `Igbo`, `deontic`, `LLMs`), PlainLanguage idioms, pleonasms, buried verbs, `spaCy` dependency passive-to-active voice, academic and casual register upgrades.
   - Speed: **19.7 ms/paragraph** (`27/32` rough paragraphs edited, `8/8` clean identity preserved, `0` FPs on AfriNORM).
2. **Engine 2 — Redline-GECToR (`redline_gector_roberta_int8.onnx`, 128.1 MB)**:
   - Custom reversible codec (`src/gector_codec.py`) with 4,213 tags (`$KEEP`, `$DELETE`, 11 `lemminflect` morphological/case transforms, top 3,000 `$REPLACE_*`, top 1,200 `$APPEND_*`; OOV edits mapped to `-100` so they never falsely teach `$KEEP`).
   - Staged curriculum on Kaggle T4 (33.3 min total): Stage A (`184k` `C4_200M_cleaned`) -> Stage B (`70.1k` human `WI+LOCNESS` + `CoEdIT gec` + `JFLEG val` + `IteraTeR fluency` + 28% identity), optimal `keep_bias = 0.8`.
   - **Breakthrough result:** Combined with Engine 1 spelling, our **128 MB INT8 ONNX model hit `0.938 F0.5` (`1.000` precision, `100%` identity) on unseen `heldout_v2 <grammar>`—matching our 3-billion-parameter LLM at `52 ms/sentence` (~290x faster and 16x smaller)!**
3. **Engine 3 — Redline-Compress (`redline_compress_int8.onnx`, 124.8 MB)**:
   - Non-autoregressive binary token-deletion tagger (`RoBERTa-base`, **88.5% precision at `0.75`**, **92.5% at `0.85`**, **13.2 ms/pass** on CPU).
4. **Engine 4A & 4B — Formality Regressor (`125.4 MB`) + Contextual Synonym Engine (`164.2 MB`)**:
   - **Engine 4A (Apache-2.0):** Scored **Pearson r = 0.8324, Spearman rho = 0.8198** on the strictly held-out 2,000-sentence Pavlick Formality test set (**18.0 ms/pass**).
   - **Engine 4B:** Single-pass `RoBERTa-base` Masked LM ONNX (**15.0 ms/pass**) filtered through WordNet + `wordfreq` + register scoring + AI-slop blocklist (`very good` -> `strong [skilled, excellent]`, `really nice` -> `engaging`, `stuff` -> `work [writing, articles]`).
5. **Engine 5A & 5B — Triage Classifier (`125.4 MB`) + Selective `Flan-T5-Base` Rewriter (`251.9 MB` CTranslate2 INT8)**:
   - **Engine 5A Triage:** **89.8% validation accuracy** (`1,347 / 1,500`) separating rough/tangled sentences from clean prose.
   - **Engine 5B Rewriter:** **322 ms CPU latency** on Kaggle (CTranslate2 INT8). Inspection caught a real flaw before deployment: `sentence-compression` (news headline truncation) taught it to drop trailing sentences/clauses on some multi-sentence inputs. Fix: enforce sentence-by-sentence rewriting (unless explicit `fuse` mode) + reject any rewrite dropping >35% of words or altering numbers.
- **VM Resource Win:** Replacing `llama-server` (`Qwen2.5-3B`) with the 5-Engine Suite cut VM memory usage by **2.0 GB** (`2.3 GiB used`, `9.4 GiB available` on the 11 GB ARM64 VM) and cut AfriNORM abstract latency from **231.8 seconds** down to **1.6–2.2 seconds** (**>100x faster on ARM64**)!

---

## 9. Live Head-to-Head Against Grammarly Pro (7-Day Trial Comparison)

Testing a real 104-word internship message side-by-side against Grammarly Pro exposed the final gap between academic benchmarks and real everyday writing:

- **What Grammarly Pro actually suggested (6 surgical edits, score 82, zero voice destruction):**
  1. Remove stray comma: `soon, for` -> `soon for`
  2. Parenthetical comma: `one though,` -> `one, though,`
  3. Comma splice semicolon: `fine, just` -> `fine; just`
  4. Embedded adverbial-clause comma: `internship you'll` -> `internship, you'll`
  5. Clarity tightening: `are done with` -> `finish`, contraction consistency `do not` -> `don't`, remove filler `that`
  6. Delivery / Confidence: remove weakening `just` (`just indicate it` -> `indicate it`)
- **What our per-engine diagnostic revealed:**
  - `Redline-GECToR` **already predicted** `one, though,` at `keep_bias = 0.3`, but our uniform `keep_bias = 0.8` suppressed softer punctuation logits.
  - `Engine 5A Triage` **already ranked** the exact two sentences Grammarly Pro flagged (#1 Sentence 2 at `p = 0.296`, #2 Sentence 3 at `p = 0.111`, vs Sentence 1 at `0.020`), but our static `0.65` threshold was too high for everyday prose.
- **General upgrades shipped (zero hardcoding, 0 false positives on AfriNORM and 8/8 clean identity paragraphs):**
  - Per-tag punctuation bias in `OnnxGectorEngine` (`0.25` for punctuation tags vs `0.80` for word edits).
  - General `spaCy` punctuation & clause rules (conjunctive-adverb comma splice `, however` -> `; however,`, imperative comma splice, parenthetical `though`, embedded `when/while/after` clause comma, stray comma before `for ... to`).
  - General **Delivery / Confidence** layer (weakening `just` before action verbs, hedging openers).
  - General **Word Repetition / Echo Detector** (adjacent-sentence duplicate `also` and same-sentence close verb echoes like `share ... share` -> `submit`).
  - **Result on the exact same 104-word paragraph:** Redline Suite matched every single Grammarly Pro edit (quality score `79` vs Grammarly's `82`) **plus** caught both word echoes (`also` and `share`) that Grammarly Pro missed—while still scoring **100 / 0 edits** on the clean AfriNORM abstract!

---

## 10. UI & Editor Engineering Lessons (Making "Redline" Actually Show Red Lines)

Three subtle front-end UX bugs made the difference between a demo and a real writing tool:
1. **Live inline underlines inside a native `<textarea>`:** Plain textareas cannot draw colored underlines. Solution: a pixel-identical transparent backdrop layer (`#backdrop`) behind `<textarea id="draft">` using zero-layout-shift inset shadows (`box-shadow: inset 0 -2.5px 0 ...`), auto-synced height (zero scrollbar width drift), and bidirectional hover/click sync with sidebar cards.
2. **Instant 0 ms card apply without mid-word corruption:** Waiting 1.5s for `/api/check` after clicking `Apply` left stale character offsets on screen; clicking a second card sliced through the wrong word. Solution: a guarded `spliceSuggestion()` helper (verifying `text.slice(start, end) === orig_text` + smart leading/trailing whitespace on insertions/deletions) that shifts all downstream suggestion offsets immediately at 0 ms, cancels any in-flight `/api/check` via `AbortController` + `checkSeq`, and silently re-checks 450 ms later.
3. **Inline word-level diffs inside Clarity rewrite cards:** Rendering red strikethrough + blue insertions (`wordDiffHtml` LCS diff) makes full-sentence suggestions scannable in one glance instead of forcing the writer to compare two walls of text.

---

## 11. Becoming a Linguistic Expert: Literature-Grounded Hardening (Zero Hacks)

After the initial 5-engine release, adversarial dogfooding on messy freehand drafts exposed a deeper truth: small neural models alone still miss systematic linguistic flaws (real-word homophones, agreement across prepositional phrases, repeated nouns in parallel lists, unburied nominalizations, introductory clause commas, and lowercase brands like `grammarly pro`, where RoBERTa mistook `-ly` for an adverb and suggested `needs a grammarly pro`).

Rather than piling on brittle single-sentence patches, we surveyed the primary computational linguistics, psycholinguistics, and editorial literature ([`docs/07-linguistic-and-editorial-foundations.md`](07-linguistic-and-editorial-foundations.md)) and rebuilt Redline's analytical layers around published frameworks:

### Scholarly & Editorial Frameworks Integrated into Code

1. **Probabilistic Context-Sensitive Confusion Sets ([`src/confusion_engine.py`](../src/confusion_engine.py))** — *Mays, Damerau & Mercer (1991); Golding & Roth (1996, 1999); Rozovskaya & Roth (2010–2016); Salazar et al. (2020, ACL); Kauf & Ivanova (2023, ACL)*:
   - Reuses Engine 4B's already-loaded INT8 `RoBERTa-base` Masked Language Model (`redline_mlm_int8.onnx`) at **zero extra RAM** to disambiguate **100+ canonical English confusion sets** (`{affect, effect}`, `{principal, principle}`, `{complement, compliment}`, `{moral, morale}`, `{quiet, quite}`, `{precede, proceed}`, `{personal, personnel}`, `{cite, site, sight}`, `{device, devise}`, `{eminent, imminent}`, `{discreet, discrete}`, `{desert, dessert}`, `{stationary, stationery}`, etc.).
   - **Critical NLP bug caught & fixed during calibration:** Naive per-subword pseudo-log-likelihood (`Salazar 2020`) suffered within-word leakage on 2-subword tokens like `precede` (`['Ġpreced', 'e']`) and `complemented` (`['Ġcomple', 'mented']`), because leaving one half visible inflated the wrong word's probability. Switching to **Kauf & Ivanova's (2023, ACL) `PLL-word-l2r`** (masking all remaining subwords left-to-right simultaneously on raw token IDs) eliminated within-word leakage completely and unlocked `precede -> proceed` and `complemented -> complimented` with zero false positives.
2. **Dependency-Tree Grammar, Clarity & Psycholinguistics ([`src/syntax_engine.py`](../src/syntax_engine.py))**:
   - **Bryant, Felice & Briscoe (2017, ERRANT):** Dependency-tree `VERB:SVA` across arbitrary intervening prepositional phrases (`The durability of those mechanical switches were -> was`) and `VERB:FORM` enforcement after modals/`do`/`have` (`must compiles -> compile`, `has froze -> frozen`) via `lemminflect`.
   - **Williams & Bizup (*Style: Lessons in Clarity and Grace*):** General dependency-tree **nominalization unburier** using Princeton WordNet `derivationally_related_forms()` + `lemminflect` tense matching (`performed an assessment of -> assessed`, `gave a demonstration of -> demonstrated`, `perform an optimization of -> optimize`), generalized modal/perfect **passive-to-active** conversion (intentionally preserving strategic passive voice in `academic` mode), and expletive opener tightening (`There are many engineers who -> Many engineers`).
   - **The Chicago Manual of Style (CMOS 6.24) & Quirk et al. (1985):** General `spaCy` `advcl` introductory dependent-clause comma detection and independent-clause comma splice detection.
   - **Steven Pinker (*The Sense of Style*, 2014) & Edward Gibson (1998, Dependency Locality Theory):** Splits overloaded 34+ word, 3+ finite-clause run-on sentences cleanly at midpoint coordinating boundaries (`, and they -> . They`).
3. **General MLM Lexical Substitution & Content-Word Echoes ([`src/lexsub_engine.py`](../src/lexsub_engine.py))** — *McCarthy & Navigli (2007); Fellbaum (1998, WordNet); Coxhead (2000, Academic Word List)*:
   - Upgraded `ACADEMIC_PREFERRED` with core **Coxhead (2000) AWL** vocabulary.
   - Built a general same-sentence content-word echo detector for arbitrary verbs and adjectives (skipping noun modifiers like `writing assistant` and rare domain terms). Using **Fellbaum (1998)** WordNet verb troponyms and co-hyponyms scored by RoBERTa MLM (`explain ... explained` -> `described`/`outlined`/`clarified`) replaced static verb maps cleanly.
4. **Academic Register, Plain Language, Usage & Inclusive Delivery ([`src/rules_engine.py`](../src/rules_engine.py))**:
   - **Swales & Feak (*Academic Writing for Graduate Students*, 2012):** 25+ informal phrasal-verb-to-single-verb academic upgrades (`looked into -> investigated`, `pointed out -> noted`, `put forward -> propose`).
   - **Ken Hyland (*Hedging in Scientific Research Articles*, 1998; *Metadiscourse*, 2005):** Calibrates unhedged academic boosters (`obviously -> evidently`, `prove without a doubt -> strongly indicate`) while trimming self-undermining confidence hedges (`just`, `I just wanted to`) in everyday prose.
   - **Strunk & White (Rule 15), PlainLanguage.gov, Garner's *Modern English Usage* (5th ed.), & `proselint`:** Litotes-to-affirmative (`not uncommon -> common`, `did not remember -> forgot`), redundant acronyms (`PIN number -> PIN`, `ATM machine -> ATM`), repeated-noun parallel list collapse (`clear prose, engaging prose, awesome prose, professional prose` -> `clear, engaging, awesome, and professional prose`), phonetic `a`/`an`, and unambiguous brand/proper-noun capitalization.
   - **APA 7th Ed. (2020) Bias-Free Language Guidelines:** Optional `Inclusive language` delivery suggestions (`chairman -> chair`, `spokesman -> spokesperson`, singular `they` for `he or she`, `older adults` for `the elderly`).
5. **GECToR Per-Tag Calibration & Safety Guards ([`src/gector_codec.py`](../src/gector_codec.py), [`src/suite_pipeline.py`](../src/suite_pipeline.py))**:
   - Three-tier per-tag keep bias: `0.80` word edits, `0.30` proper-noun capitalization (`python -> Python`, `london -> London`), `0.25` punctuation.
   - Blocked morphological transforms on contractions (`don't -> don'ts`), word-to-punctuation hallucinations, optional `the` before tech acronyms (`on CPU`), and `a`/`an` before Engine-1-capitalized proper nouns (`needs a grammarly pro`).
   - Attached punctuation insertions onto the preceding token so every comma/semicolon edit draws a visible underline and self-explanatory card (`team -> team,`).

### Five-Round Adversarial Verification Results (Live ARM64 CPU Models)

| Benchmark Round | Scope | Error Checks Passed | Clean Identity Preserved | Avg CPU Latency |
|---|---|---:|---:|---:|
| **Baseline (Pre-Hardening)** | Round 1 core + user drafts | 49 / 97 (50.5%) | 9 / 10 (90.0%) | ~380 ms |
| **Round 1 (Hardened)** | Core mechanics, user drafts, punctuation, lists, echoes | **97 / 97 (100.0%)** | **10 / 10 (100.0%)** | ~455–800 ms |
| **Round 2 (Unseen Torture)** | Irregular verbs, spacing, eggcorns, quantifiers, bad-from-scratch prose | **55 / 55 (100.0%)** | **8 / 8 (100.0%)** | ~270–525 ms |
| **Round 3 (Extreme Blind-Spot Hunter)** | Broken auxiliaries, confused pairs, idioms, misplaced apostrophes | **50 / 50 (100.0%)** | **6 / 6 (100.0%)** | ~279–632 ms |
| **Round 5 (Literature Benchmark)** | MLM confusion sets, Williams nominalizations, modal/perfect/strategic passives, tree SVA/aux, CMOS commas, DLT splits, Swales & Feak, Hyland, APA 7, MLM echoes | **39 / 40 (97.5%)** | **11 / 11 (100.0%)** | ~218–510 ms |
| **Grand Total** | **All 4 structured rounds + 5 freehand multi-pass drafts** | **241 / 242 (99.6%)** | **35 / 35 (100.0%)** | **< 0.8s** |

### Honest Architectural Scope (Proofread vs. Deep LLM Rewrite)
- Hardening brought Redline's CPU-native **Proofread** layer to parity with (and in several areas like repeated-noun list collapse, nominalization unburying, and word echoes, ahead of) Grammarly Pro's Proofread tab at **0.2–0.9 seconds** on CPU with **100% identity preservation** on all 35 clean passages.
- One clear boundary remains by design: compact 125M–250M CPU models perform fast, surgical proofreading without hallucinating, whereas reconstructing severely incoherent drafts from scratch (Grammarly Pro's separate "Strengthen writing" tab) remains the domain of a multi-billion-parameter generative LLM.

---

## 12. Harness Transparency, Determinism & Production-Grade Integrations

During live testing, a subtle UX flaw surfaced: after Pass 1 (`POST /api/check`) returned zero inline edits, the web desk immediately displayed *"No changes needed"*, and then several seconds later a helpful Pass 2 clarity rewrite card (splitting a long sentence cleanly) appeared with no prior indication that anything was still running.

### Making the Pipeline Transparent and Deterministic
1. **End-to-End Determinism (`src/lexsub_engine.py`, `src/suite_pipeline.py`):** Eliminated Python `set` iteration order nondeterminism in WordNet synonym candidates and tied-score sorting (`(-score, word)`), enforced deterministic suggestion ordering `(char_start, char_end, id)`, and added structured per-engine telemetry (`deterministic: true`, `engine_timings_ms`, and explicit `reason` strings on every `flagged_for_rewrite` sentence).
2. **Clean Editorial Two-Stage UI (`app/static/index_suite.html`):** Added a calm **Grammar & style** and always-on **Clarity & flow** status bar with a spinner and **Stop** button (`AbortController` + request sequence gating). The UI never claims *"Your text looks clean"* while Clarity & flow is running, keeps developer telemetry (`deterministic`, `engine_timings_ms`) in the API rather than cluttering the writing desk, and decomposes sentence rewrites into **individual granular Apply / Ignore cards** so writers can accept one split while ignoring another without losing paragraph breaks.

### Upgrading All Three Software Integrations to Production Grade
1. **Browser Extension (`integrations/browser-extension/`):** Added a Manifest V3 `background.js` service worker proxy so HTTPS sites (Gmail, X, LinkedIn, GitHub, Notion) can call local `http://127.0.0.1:8130` without Mixed-Content/CORS blocks. Isolated the floating UI inside a **Shadow DOM** root, added native value setters for React/Vue inputs, switched `contenteditable` edits to formatting-preserving DOM `TreeWalker` + `Range` + `execCommand("insertText")`, added a live server-health & per-site toggle popup, and shipped crisp PNG extension icons.
2. **Microsoft Word Add-in (`integrations/word-addin/`):** Shipped a valid Office Add-in `manifest.xml` (`VersionOverrides` 1.0 Home ribbon button), mounted `/word` directly on FastAPI (`app/server_suite.py`), added both **Check selection** and **Check document** modes, transparent Pass 1 + Pass 2 status, and **occurrence-accurate, >255-char-safe** Office.js replacement (including zero-width comma/word insertions and `Locate` highlighting).
3. **LibreOffice Writer Extension (`integrations/libreoffice/`):** Built a packaged **`RedlineWriter.oxt`** extension (`build_oxt.py` + `META-INF/manifest.xml`, `description.xml`, `Addons.xcu`, and `XJobExecutor` component) that installs a top-level **Redline** menu in Writer with a native UNO interactive review dialog, transparent Pass 1/Pass 2 status, single-step Writer Undo, and **formatting-preserving surgical `XTextCursor` edits** that keep bold, italic, hyperlinks, and styles intact.

---

## 13. Open-Source Release & Ecosystem

- **GitHub (Code, Docs, Web Desk & Integrations):** https://github.com/metacogneuron/redline — clean single-commit release with `REDLINE_AUTO_DOWNLOAD=1`, production Chrome/Edge/Brave Manifest V3 extension, installable `RedlineWriter.oxt` LibreOffice extension, sideloadable Microsoft Word `manifest.xml` add-in, and full linked documentation starting at [`docs/00-project-guide.md`](00-project-guide.md).
- **Hugging Face (Compact INT8 CPU Model Bundle):** https://huggingface.co/lazymonster/redline-suite (894.6 MB total across all ONNX INT8 & CTranslate2 INT8 models; earlier LLM prototype archived at https://huggingface.co/lazymonster/redline-3b pointing to `redline-suite`).
- **Community Support:** https://selar.com/showlove/metacogneuron.


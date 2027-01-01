# 02. Architecture and Phased Roadmap

> Navigation: [00. Project Guide](00-project-guide.md) | Prev: [01. GEC Foundations](01-gec-and-lexical-foundations.md) | Next: [03. Dataset Design](03-dataset-design.md) | Production Suite: [06. Master Blueprint](06-redline-suite-master-blueprint.md)

## System Overview

The target system has two main layers:

1. **Minimal-Edit Model**: A compact open model fine-tuned with LoRA and explicit control tags (`<grammar>`, `<clarity>`, `<fluency>`, `<conciseness>`, `<academic>`).
2. **Diff and Filter Layer**: A deterministic post-processing layer that aligns input and output with ERRANT, labels each edit, and suppresses risky or low-value changes.

## Hardware Split

- **Local Windows laptop (CPU, 15.8 GB RAM)**: Data exploration, ERRANT alignment, evaluation scripts, post-processing engine, and quantized local inference testing. Heavy local jobs run under `capped.ps1`.
- **Remote GPU (rented)**: Fine-tuning runs and large-scale synthetic data generation.

## Phased Build Plan

### Phase 1: Foundations and Evaluation Harness (Local)
- Set up a lightweight Python environment for this project.
- Install `errant` and `spacy` (small English model) and walk through real M2 annotations together.
- Build an evaluation harness (`eval/score.py`) that computes:
  - ERRANT Precision, Recall, and F0.5 (overall and by error category).
  - Identity-pair preservation rate.
  - Token edit ratio.
- Create a small, hand-checked **diagnostic benchmark** (for example, 100 sentences spanning grammar errors, lexical/collocation issues, wordy sentences, academic tone, and clean identity sentences).

### Phase 2: Baseline Measurement (Local / API)
- Run a baseline (such as an off-the-shelf small model or prompted LLM) on the diagnostic benchmark.
- Inspect its exact failure modes (false positives, over-editing, missed collocations).
- Decide between two candidate model families based on speed, quality, and deployment target:
  - **Option A**: Sequence-to-sequence encoder-decoder (for example, Flan-T5 Base/Large) or edit-tagger (GECToR style). Very fast on CPU, low hallucination risk, weaker on nuanced tone shifts.
  - **Option B**: Small causal LM (for example, Qwen2.5 3B / Llama 3.2 3B / Gemma 2 2B) fine-tuned with LoRA on minimal-edit pairs with control tags. Strong across both grammar and clarity/academic modes; runs locally when 4-bit quantized.

### Phase 3: Dataset Curation and Minimal-Edit Pipeline
- Inspect and combine public GEC datasets (such as W&I+LOCNESS, FCE, CoNLL-2014, C4_200M subset) for `<grammar>`.
- Curate and filter clarity, conciseness, fluency, and academic tone pairs.
- Mix in 15% to 25% **identity pairs** (clean human text with zero edits) across every mode so the model learns restraint.
- Filter every training pair automatically with ERRANT (reject pairs with excessive rewrites or broken alignments).

### Phase 4: LoRA Fine-Tuning (Remote GPU)
- Train v1 on a rented cloud GPU.
- Evaluate checkpoints against the Phase 1 benchmark (F0.5, identity preservation, per-category breakdown).
- Run error analysis on the worst false positives and refine the training mix.

### Phase 5: Post-Processing and Diff Engine (Local)
- Build the span-level diff and ERRANT-based edit labeler.
- Add guardrails: protect code blocks, citations, proper nouns, and numbers; suppress edits that alter meaning or exceed the mode's edit budget.

### Phase 6: Local Serving and Client Integration
- Quantize the final model (for example, GGUF via `llama.cpp`) for fast local CPU inference, or host it behind a local HTTP endpoint.
- Build the client interface (web playground first, then browser extension or desktop/Word integration).

## Confirmed Decisions

1. **Editing modes for v1**: `<grammar>`, `<clarity>`, `<conciseness>`, and `<academic>`.
2. **Deployment target**: Local CPU laptop first (favoring compact models: 250M to 780M encoder/seq2seq models or quantized 1.5B to 3B models).
3. **Training GPU**: Kaggle (up to 30 hours per week, with checkpoint saving so longer runs can resume cleanly across sessions).
4. **Architecture inspiration**: Hybrid approach inspired by Grammarly's published **GECToR** (encoder-based edit tagging) and compact sequence-to-sequence models, avoiding heavy LLM paraphrasing.

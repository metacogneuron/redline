# 03. Dataset Design and Minimal-Edit Filtering

> Navigation: [00. Project Guide](00-project-guide.md) | Prev: [02. Architecture & Roadmap](02-architecture-and-roadmap.md) | Next: [04. Stage 2 RLVR (GRPO)](04-stage2-rlvr-grpo.md)

## Goal

Build a clean, permissive (Apache-2.0) training dataset that turns `Qwen/Qwen2.5-3B-Instruct` from an over-eager rewriter (33% identity preservation, 0.398 F0.5) into a disciplined, voice-preserving writing assistant across all four modes: `<grammar>`, `<clarity>`, `<conciseness>`, and `<academic>`.

## Verified Base Source: `grammarly/coedit`

`grammarly/coedit` (Apache-2.0, 69,071 training rows) contains human-curated text-editing pairs with explicit `task`, `src`, and `tgt` columns:

| CoEdIT Task | Raw Rows | Our Mode Mapping | Decision |
|---|---:|---|---|
| `gec` | 19,823 | `<grammar>` | Keep, filter for minimal edit ratio |
| `coherence` | 10,616 | `<clarity>` | Keep, filter for minimal edit ratio |
| `clarity` | 1,252 | `<clarity>` | Keep, filter for minimal edit ratio |
| `simplification` | 11,440 | `<conciseness>` | Keep only pairs that shorten the sentence |
| `neutralize` | 10,570 | `<academic>` | Keep, combine with targeted academic register pairs |
| `paraphrase` | 15,370 | None | **Exclude** (teaches unwanted rewriting) |

## Why We Exclude `paraphrase`

Paraphrasing replaces valid wording with synonyms and restructures sentences that did not need changes. Excluding all 15,370 `paraphrase` rows removes the main source of voice erasure.

## Automated Quality Filters

Every raw pair from `grammarly/coedit` passes through four deterministic filters before entering training:

1. **Prompt stripping**: Remove CoEdIT's built-in instruction prefix (everything before the first `: `) from `src` so we store clean source text and apply our own unified mode tags.
2. **Length sanity**: Keep sentences between 5 and 80 words to match realistic sentence-level editing.
3. **Mode-specific edit budget (word-level edit ratio)**:
   - `<grammar>`: token edit ratio <= 0.35 (rejects heavy rewrites disguised as grammar edits).
   - `<clarity>`: token edit ratio <= 0.50.
   - `<conciseness>`: `word_count(tgt) < word_count(src)` and token edit ratio <= 0.50 (keeps real tightening, drops bloated rewrites).
   - `<academic>`: token edit ratio <= 0.40.
4. **Targeted academic register augmentation**: Because `neutralize` focuses on removing bias (Wikipedia NPOV) rather than fixing casual register (contractions, informal quantifiers, colloquial verbs), we add a small rule-based reverse-corruption set built from clean `tgt` sentences:
   - Inject realistic casualisms (such as `do not` -> `don't`, `many` -> `a lot of`, `examines` -> `looks at`, `discarded` -> `threw away`, `substantial` -> `pretty big`) into clean formal sentences, and train the model to restore only those spans.

## Restraint Calibration: 25% Identity Pairs

This is the most important ingredient for fixing Qwen2.5-3B's 33% identity preservation:

- For **each** of the four modes, 25% of training examples are **identity pairs** (`input == output`).
- We construct identity pairs from the clean `tgt` sentences of that same mode (plus clean technical/academic sentences).
- Why this works: If `(wordy, concise)` is a `<conciseness>` pair, then `(concise, concise)` teaches the model what already-concise text looks like. The model cannot cheat by always editing whenever it sees `<conciseness>`.

## Target v1 Training Mix (~32,000 Pairs)

| Mode | Edited Pairs (75%) | Identity Pairs (25%) | Total |
|---|---:|---:|---:|
| `<grammar>` | 7,500 | 2,500 | 10,000 |
| `<clarity>` | 6,000 | 2,000 | 8,000 |
| `<conciseness>` | 5,250 | 1,750 | 7,000 |
| `<academic>` | 5,250 | 1,750 | 7,000 |
| **Total** | **24,000** | **8,000** | **32,000** |

## LoRA Training Plan on Kaggle (Phase 4)

- **Base model**: `Qwen/Qwen2.5-3B-Instruct`
- **Method**: QLoRA / LoRA (`r=16`, `alpha=32`, target `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`)
- **Loss masking**: Compute cross-entropy loss **only on the assistant's output tokens** (not on the system prompt or input sentence), so the model spends 100% of its capacity learning the minimal edit.
- **Schedule**: 2 epochs, cosine learning rate (`2e-4`), effective batch size 16, checkpoint saved every 500 steps.
- **Estimated Kaggle runtime**: ~2 to 3.5 hours on T4 GPU (well inside the 30-hour weekly quota).
- **Evaluation**: Zero-leakage evaluation on `data/diagnostic_v1.jsonl` using `eval/score.py`, directly comparing against our 6 baselines.

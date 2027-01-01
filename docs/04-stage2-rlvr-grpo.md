# 04. Stage 2: RLVR (GRPO) on Top of SFT v2

> Navigation: [00. Project Guide](00-project-guide.md) | Prev: [03. Dataset Design](03-dataset-design.md) | Next: [05. Blog Post Material](05-blog-post-material.md)

## Goal

Use **RLVR (Reinforcement Learning with Verifiable Rewards)** via **GRPO (Group Relative Policy Optimization)** on top of `lora_adapter_v2` to:
1. Directly optimize edit-level **F0.5** and **identity preservation** instead of token cross-entropy alone.
2. Eliminate the `<conciseness>` pronoun-replacement habit (`The cluster` -> `It`) inherited from Wikipedia simplification data.
3. Raise `<clarity>` recall on out-of-distribution phrasing without sacrificing precision.

## How GRPO Works Here (Dual-Adapter Single-T4 Design)

To fit comfortably on a single 15.6 GB Tesla T4 without loading two 3B models:
- Load `Qwen/Qwen2.5-3B-Instruct` once in FP16 (~6.2 GB VRAM).
- Attach `lora_adapter_v2` twice via PEFT:
  - `"policy"`: trainable LoRA weights (FP32) updated by GRPO.
  - `"ref"`: frozen copy of `lora_adapter_v2` used to compute the KL divergence penalty.
- For each training prompt `(mode, src)`:
  1. Sample $G = 4$ candidate edits from `"policy"` (`temperature=0.75, top_p=0.9`).
  2. Score each candidate with our deterministic verifiable reward $R(y_i)$.
  3. Normalize rewards within the group: $A_i = (R_i - \bar{R}) / (\text{std}(R) + 10^{-6})$. Skip prompts where all 4 rollouts tie.
  4. Update `"policy"` with clipped/regularized GRPO loss plus KL anchor ($\beta = 0.04$) toward `"ref"`.

## Verifiable Reward Function $R(y) \in [-1.0, +1.0]$

1. **Format gate**: Empty output, multi-line text, or chat preamble (`"Revised:"`, `"Here is"`) receives `-1.0`.
2. **Identity pairs (`src == tgt`)**:
   - Exact match (`y == src`): `+1.0`.
   - Any unnecessary edit: `-0.5 - edit_ratio(src, y)` (clamped to `[-1.0, -0.5]`).
3. **Edited pairs (`src != tgt`)**:
   - Base reward: word-span **F0.5** between predicted edits and gold edits (`[0.0, 1.0]`).
   - **No-op penalty**: `-0.25` if `y == src` on a sentence that genuinely needed an edit (prevents excessive conservatism in `<clarity>`).
   - **Pronoun-erasure penalty**: `-0.40` if the model replaces an opening concrete noun phrase (`The ...`) with a bare pronoun (`It`, `They`, `He`, `She`) when the reference kept the noun.
   - **Over-editing penalty**: `-0.5 * excess_ratio` when `edit_ratio(src, y) > max(0.35, 1.5 * edit_ratio(src, tgt))`.
   - **Guardrail penalty**: `-0.60` if the edit alters protected numbers/citations/metrics or flips an antonym/negation.
   - **Conciseness bonus**: `+0.10` in `<conciseness>` when the output is genuinely shorter without triggering any penalty.

## Training Budget and Evaluation

- **Prompts**: 2,400 balanced prompts (600 per mode, 75% edited + 25% identity, sampled from our curated CoEdIT + clarity/conciseness/academic pool).
- **Rollouts**: 4 candidates per prompt = 9,600 scored rollouts (~45 to 70 minutes on T4).
- **Evaluation**: Same apples-to-apples scoring on both `data/diagnostic_v1.jsonl` (60 sentences) and unseen `data/heldout_v2.jsonl` (40 sentences).

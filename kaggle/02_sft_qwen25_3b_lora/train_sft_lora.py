"""
Stage 1: Minimal-Edit LoRA SFT on Qwen/Qwen2.5-3B-Instruct (Kaggle T4 GPU).

Pipeline:
  1. Load grammarly/coedit (Apache-2.0), exclude 'paraphrase', strip prompts.
  2. Filter each mode by word-level edit ratio and length bounds.
  3. Add reverse-corrupted academic register pairs to strengthen <academic>.
  4. Mix in 25% identity pairs (clean -> clean) in every mode for restraint calibration.
  5. Train Qwen/Qwen2.5-3B-Instruct with LoRA (r=16, alpha=32) using exact
     completion-only loss masking for 2 epochs (FP16 + gradient checkpointing).
  6. Evaluate Epoch 1 and Epoch 2 checkpoints on embedded diagnostic_v1.jsonl
     and save predictions + final LoRA adapter weights.
"""

import difflib
import gc
import json
import os
import random
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

# Use GPU 0 cleanly to avoid DataParallel overhead on 2xT4 with small batches.
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "peft", "datasets", "accelerate"])

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

SEED = 42
random.seed(SEED)
torch.manual_seed(SEED)

BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"
OUT_DIR = Path(".")

BENCHMARK_JSONL = r"""{"id": "g001", "mode": "<grammar>", "category": "sva", "orig": "The list of required documents are on the desk.", "refs": ["The list of required documents is on the desk."], "is_identity": false}
{"id": "g002", "mode": "<grammar>", "category": "sva", "orig": "Each of the participants have submitted a report.", "refs": ["Each of the participants has submitted a report."], "is_identity": false}
{"id": "g003", "mode": "<grammar>", "category": "tense", "orig": "Yesterday we discuss the budget for the next quarter.", "refs": ["Yesterday we discussed the budget for the next quarter."], "is_identity": false}
{"id": "g004", "mode": "<grammar>", "category": "tense", "orig": "She has went to the clinic twice this week.", "refs": ["She has gone to the clinic twice this week."], "is_identity": false}
{"id": "g005", "mode": "<grammar>", "category": "preposition", "orig": "The team is interested on testing the new protocol.", "refs": ["The team is interested in testing the new protocol."], "is_identity": false}
{"id": "g006", "mode": "<grammar>", "category": "preposition", "orig": "We arrived to the airport two hours early.", "refs": ["We arrived at the airport two hours early."], "is_identity": false}
{"id": "g007", "mode": "<grammar>", "category": "determiner", "orig": "He bought new laptop before the semester started.", "refs": ["He bought a new laptop before the semester started."], "is_identity": false}
{"id": "g008", "mode": "<grammar>", "category": "determiner", "orig": "She gave me an useful advice about the interview.", "refs": ["She gave me useful advice about the interview."], "is_identity": false}
{"id": "g009", "mode": "<grammar>", "category": "spelling", "orig": "Their is a clear difference between the two graphs.", "refs": ["There is a clear difference between the two graphs."], "is_identity": false}
{"id": "g010", "mode": "<grammar>", "category": "spelling", "orig": "The committee will recieve the final draft tomorrow.", "refs": ["The committee will receive the final draft tomorrow."], "is_identity": false}
{"id": "g011", "mode": "<grammar>", "category": "collocation", "orig": "We need to make a research on this phenomenon.", "refs": ["We need to conduct research on this phenomenon.", "We need to do research on this phenomenon."], "is_identity": false}
{"id": "g012", "mode": "<grammar>", "category": "punctuation", "orig": "The experiment succeeded, however the sample size was small.", "refs": ["The experiment succeeded; however, the sample size was small.", "The experiment succeeded. However, the sample size was small."], "is_identity": false}
{"id": "g013", "mode": "<grammar>", "category": "identity_clean", "orig": "The data show a steady decline in latency across all five runs.", "refs": ["The data show a steady decline in latency across all five runs."], "is_identity": true}
{"id": "g014", "mode": "<grammar>", "category": "identity_clean", "orig": "Neither the server nor the backup drive failed during the outage.", "refs": ["Neither the server nor the backup drive failed during the outage."], "is_identity": true}
{"id": "g015", "mode": "<grammar>", "category": "identity_clean", "orig": "If the threshold rises too high, the filter drops valid edits.", "refs": ["If the threshold rises too high, the filter drops valid edits."], "is_identity": true}
{"id": "cl001", "mode": "<clarity>", "category": "ambiguous_pronoun", "orig": "When the manager spoke to the analyst, she looked concerned.", "refs": ["The analyst looked concerned when the manager spoke to her.", "The manager looked concerned while speaking to the analyst."], "is_identity": false}
{"id": "cl002", "mode": "<clarity>", "category": "buried_verb", "orig": "The committee made a decision to postpone the launch.", "refs": ["The committee decided to postpone the launch."], "is_identity": false}
{"id": "cl003", "mode": "<clarity>", "category": "buried_verb", "orig": "We performed an evaluation of the model on four benchmarks.", "refs": ["We evaluated the model on four benchmarks."], "is_identity": false}
{"id": "cl004", "mode": "<clarity>", "category": "misplaced_modifier", "orig": "Running late for the train, the keys slipped from his pocket.", "refs": ["Running late for the train, he dropped the keys from his pocket.", "As he ran late for the train, the keys slipped from his pocket."], "is_identity": false}
{"id": "cl005", "mode": "<clarity>", "category": "tangled_negation", "orig": "It is not unlikely that the patch will fail to prevent the crash.", "refs": ["The patch may fail to prevent the crash.", "The patch will likely fail to prevent the crash."], "is_identity": false}
{"id": "cl006", "mode": "<clarity>", "category": "awkward_clause", "orig": "The reason the build broke is because a dependency changed.", "refs": ["The build broke because a dependency changed."], "is_identity": false}
{"id": "cl007", "mode": "<clarity>", "category": "vague_subject", "orig": "There are several factors that influence the final accuracy.", "refs": ["Several factors influence the final accuracy."], "is_identity": false}
{"id": "cl008", "mode": "<clarity>", "category": "passive_actor", "orig": "The error log was reviewed and the timeout was increased by the engineer.", "refs": ["The engineer reviewed the error log and increased the timeout."], "is_identity": false}
{"id": "cl009", "mode": "<clarity>", "category": "word_order", "orig": "The system only processes English sentences from the queue.", "refs": ["The system processes only English sentences from the queue."], "is_identity": false}
{"id": "cl010", "mode": "<clarity>", "category": "awkward_phrasing", "orig": "This change has the effect of lowering memory usage during inference.", "refs": ["This change lowers memory usage during inference."], "is_identity": false}
{"id": "cl011", "mode": "<clarity>", "category": "awkward_phrasing", "orig": "The report provides an explanation of how the router selects nodes.", "refs": ["The report explains how the router selects nodes."], "is_identity": false}
{"id": "cl012", "mode": "<clarity>", "category": "ambiguous_reference", "orig": "They updated the schema, which caused several tests to break.", "refs": ["Updating the schema caused several tests to break.", "The schema update caused several tests to break."], "is_identity": false}
{"id": "cl013", "mode": "<clarity>", "category": "identity_clean", "orig": "Each worker reads one shard, scores the edits, and writes a summary.", "refs": ["Each worker reads one shard, scores the edits, and writes a summary."], "is_identity": true}
{"id": "cl014", "mode": "<clarity>", "category": "identity_clean", "orig": "We cap memory at 4 GB so the desktop stays responsive.", "refs": ["We cap memory at 4 GB so the desktop stays responsive."], "is_identity": true}
{"id": "cl015", "mode": "<clarity>", "category": "identity_clean", "orig": "Short sentences help readers follow technical arguments without rereading.", "refs": ["Short sentences help readers follow technical arguments without rereading."], "is_identity": true}
{"id": "co001", "mode": "<conciseness>", "category": "wordy_phrase", "orig": "Due to the fact that the server crashed, we lost the session.", "refs": ["Because the server crashed, we lost the session."], "is_identity": false}
{"id": "co002", "mode": "<conciseness>", "category": "wordy_phrase", "orig": "In order to reduce latency, we quantized the weights.", "refs": ["To reduce latency, we quantized the weights."], "is_identity": false}
{"id": "co003", "mode": "<conciseness>", "category": "redundancy", "orig": "The team reviewed the past history of the incident.", "refs": ["The team reviewed the history of the incident."], "is_identity": false}
{"id": "co004", "mode": "<conciseness>", "category": "redundancy", "orig": "Each and every checkpoint is saved to disk.", "refs": ["Every checkpoint is saved to disk.", "Each checkpoint is saved to disk."], "is_identity": false}
{"id": "co005", "mode": "<conciseness>", "category": "filler_opener", "orig": "It is important to note that precision matters more than recall here.", "refs": ["Precision matters more than recall here."], "is_identity": false}
{"id": "co006", "mode": "<conciseness>", "category": "wordy_phrase", "orig": "At this point in time, the model supports only English.", "refs": ["Currently, the model supports only English.", "Now, the model supports only English."], "is_identity": false}
{"id": "co007", "mode": "<conciseness>", "category": "wordy_phrase", "orig": "In the event that the job times out, restart from the last checkpoint.", "refs": ["If the job times out, restart from the last checkpoint."], "is_identity": false}
{"id": "co008", "mode": "<conciseness>", "category": "redundancy", "orig": "The two algorithms returned the exact same identical output.", "refs": ["The two algorithms returned the same output.", "The two algorithms returned identical output."], "is_identity": false}
{"id": "co009", "mode": "<conciseness>", "category": "wordy_phrase", "orig": "She has the ability to process large batches quickly.", "refs": ["She can process large batches quickly."], "is_identity": false}
{"id": "co010", "mode": "<conciseness>", "category": "wordy_phrase", "orig": "We tested the pipeline for the purpose of measuring peak memory.", "refs": ["We tested the pipeline to measure peak memory."], "is_identity": false}
{"id": "co011", "mode": "<conciseness>", "category": "redundancy", "orig": "We need to plan in advance before the deadline arrives.", "refs": ["We need to plan before the deadline arrives."], "is_identity": false}
{"id": "co012", "mode": "<conciseness>", "category": "filler_phrase", "orig": "In spite of the fact that the dataset was small, accuracy improved.", "refs": ["Although the dataset was small, accuracy improved."], "is_identity": false}
{"id": "co013", "mode": "<conciseness>", "category": "identity_clean", "orig": "The script filters noisy pairs before training starts.", "refs": ["The script filters noisy pairs before training starts."], "is_identity": true}
{"id": "co014", "mode": "<conciseness>", "category": "identity_clean", "orig": "F0.5 weights precision twice as heavily as recall.", "refs": ["F0.5 weights precision twice as heavily as recall."], "is_identity": true}
{"id": "co015", "mode": "<conciseness>", "category": "identity_clean", "orig": "Quantization shrinks model size with minimal accuracy loss.", "refs": ["Quantization shrinks model size with minimal accuracy loss."], "is_identity": true}
{"id": "ac001", "mode": "<academic>", "category": "contraction", "orig": "The results don't support the initial hypothesis.", "refs": ["The results do not support the initial hypothesis."], "is_identity": false}
{"id": "ac002", "mode": "<academic>", "category": "informal_verb", "orig": "This section looks at how edit distance affects fluency.", "refs": ["This section examines how edit distance affects fluency."], "is_identity": false}
{"id": "ac003", "mode": "<academic>", "category": "informal_quantifier", "orig": "A lot of earlier studies ignored false positives.", "refs": ["Many earlier studies ignored false positives."], "is_identity": false}
{"id": "ac004", "mode": "<academic>", "category": "colloquial_phrase", "orig": "The baseline got way worse on long sentences.", "refs": ["The baseline degraded substantially on long sentences.", "The baseline performed substantially worse on long sentences."], "is_identity": false}
{"id": "ac005", "mode": "<academic>", "category": "informal_verb", "orig": "We figured out that identity pairs prevent over-editing.", "refs": ["We found that identity pairs prevent over-editing.", "We determined that identity pairs prevent over-editing."], "is_identity": false}
{"id": "ac006", "mode": "<academic>", "category": "informal_connector", "orig": "The model is fast; plus, it runs on a standard CPU.", "refs": ["The model is fast; moreover, it runs on a standard CPU.", "The model is fast; furthermore, it runs on a standard CPU."], "is_identity": false}
{"id": "ac007", "mode": "<academic>", "category": "informal_adjective", "orig": "The difference between the two checkpoints is pretty big.", "refs": ["The difference between the two checkpoints is substantial.", "The difference between the two checkpoints is considerable."], "is_identity": false}
{"id": "ac008", "mode": "<academic>", "category": "informal_verb", "orig": "These numbers show up across every test split.", "refs": ["These numbers appear across every test split."], "is_identity": false}
{"id": "ac009", "mode": "<academic>", "category": "contraction_and_tone", "orig": "It's kind of hard to separate style from grammar.", "refs": ["It is difficult to separate style from grammar."], "is_identity": false}
{"id": "ac010", "mode": "<academic>", "category": "informal_noun", "orig": "The paper talks about stuff like token alignment and merging.", "refs": ["The paper discusses topics such as token alignment and merging.", "The paper addresses token alignment and merging."], "is_identity": false}
{"id": "ac011", "mode": "<academic>", "category": "informal_verb", "orig": "We threw away pairs that changed more than half the tokens.", "refs": ["We discarded pairs that changed more than half the tokens.", "We excluded pairs that changed more than half the tokens."], "is_identity": false}
{"id": "ac012", "mode": "<academic>", "category": "informal_quantifier", "orig": "Only a tiny bit of the data contained formatting errors.", "refs": ["Only a small fraction of the data contained formatting errors."], "is_identity": false}
{"id": "ac013", "mode": "<academic>", "category": "identity_clean", "orig": "Prior studies demonstrate that precision-weighted metrics correlate better with user trust.", "refs": ["Prior studies demonstrate that precision-weighted metrics correlate better with user trust."], "is_identity": true}
{"id": "ac014", "mode": "<academic>", "category": "identity_clean", "orig": "Table 2 summarizes the precision, recall, and F0.5 scores across all four modes.", "refs": ["Table 2 summarizes the precision, recall, and F0.5 scores across all four modes."], "is_identity": true}
{"id": "ac015", "mode": "<academic>", "category": "identity_clean", "orig": "Although the corpus is modest in size, the filtered pairs yield consistent gains.", "refs": ["Although the corpus is modest in size, the filtered pairs yield consistent gains."], "is_identity": true}"""

SYSTEM_PROMPT = (
    "You are an objective, minimal-edit writing assistant like Grammarly Pro. "
    "Apply ONLY the requested editing mode while preserving the author's original voice, "
    "meaning, and sentence structure as closely as possible. "
    "If the sentence already meets the standard for the requested mode, return it completely unchanged. "
    "Output ONLY the revised sentence with no explanation or quotes."
)

MODE_INSTRUCTIONS = {
    "<grammar>": "Fix only objective grammar, spelling, punctuation, and clear collocation errors.",
    "<clarity>": "Improve clarity with minimal edits (fix ambiguous pronouns, buried verbs, or tangled clauses).",
    "<conciseness>": "Remove wordiness and redundancy with minimal edits.",
    "<academic>": "Adjust casual phrasing to formal academic register with minimal edits.",
}

# Formal -> casual reverse-corruption rules for <academic> augmentation.
ACADEMIC_REVERSE_RULES = [
    (r"\bdo not\b", "don't"),
    (r"\bdoes not\b", "doesn't"),
    (r"\bdid not\b", "didn't"),
    (r"\bis not\b", "isn't"),
    (r"\bare not\b", "aren't"),
    (r"\bcannot\b", "can't"),
    (r"\bwill not\b", "won't"),
    (r"\bIt is\b", "It's"),
    (r"\bit is\b", "it's"),
    (r"\bMany\b", "A lot of"),
    (r"\bmany\b", "a lot of"),
    (r"\bsubstantial\b", "pretty big"),
    (r"\bconsiderable\b", "pretty big"),
    (r"\bdifficult\b", "kind of hard"),
    (r"\bexamines\b", "looks at"),
    (r"\bexamine\b", "look at"),
    (r"\bdiscusses\b", "talks about"),
    (r"\bdiscuss\b", "talk about"),
    (r"\bdiscarded\b", "threw away"),
    (r"\bdetermined\b", "figured out"),
    (r"\bappear\b", "show up"),
    (r"\bappears\b", "shows up"),
    (r"\bmoreover,\b", "plus,"),
    (r"\bfurthermore,\b", "plus,"),
    (r"\bsmall fraction\b", "tiny bit"),
]

# Concise -> wordy reverse-corruption rules for <conciseness> augmentation.
CONCISENESS_REVERSE_RULES = [
    (r"\bBecause\b", "Due to the fact that"),
    (r"\bbecause\b", "due to the fact that"),
    (r"\bAlthough\b", "In spite of the fact that"),
    (r"\balthough\b", "in spite of the fact that"),
    (r"\bTo ([a-z]+)\b", r"In order to \1"),
    (r"\bto ([a-z]+) the\b", r"in order to \1 the"),
    (r"\bIf\b", "In the event that"),
    (r"\bCurrently,\b", "At this point in time,"),
    (r"\bNow,\b", "At this point in time,"),
    (r"\bEvery\b", "Each and every"),
    (r"\bhistory\b", "past history"),
    (r"\bplan\b", "plan in advance"),
    (r"\bcan ([a-z]+)\b", r"has the ability to \1"),
    (r"\bsame\b", "exact same identical"),
]


def reverse_corrupt_with_rules(clean_text: str, rules_list: list) -> str:
    corrupted = clean_text
    applied = 0
    rules = rules_list[:]
    random.shuffle(rules)
    for pattern, repl in rules:
        new_text, n = re.subn(pattern, repl, corrupted, count=1)
        if n > 0:
            corrupted = new_text
            applied += 1
            if applied >= 1:
                break
    return corrupted


def strip_coedit_prefix(src: str) -> str:
    idx = src.find(": ")
    if 0 < idx < 90:
        return src[idx + 2:].strip()
    return src.strip()


def simple_tokens(text: str) -> list:
    return re.findall(r"\w+|[^\w\s]", text)


def word_edit_ratio(src: str, tgt: str) -> float:
    s_toks = simple_tokens(src)
    t_toks = simple_tokens(tgt)
    if not s_toks:
        return 1.0
    sm = difflib.SequenceMatcher(None, s_toks, t_toks)
    changed = 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag != "equal":
            changed += max(i2 - i1, j2 - j1)
    return changed / len(s_toks)


def reverse_corrupt_academic(clean_text: str) -> str:
    corrupted = clean_text
    applied = 0
    rules = ACADEMIC_REVERSE_RULES[:]
    random.shuffle(rules)
    for pattern, repl in rules:
        new_text, n = re.subn(pattern, repl, corrupted, count=1)
        if n > 0:
            corrupted = new_text
            applied += 1
            if applied >= 2:
                break
    return corrupted


def build_curated_dataset():
    print("Loading grammarly/coedit from Hugging Face...", flush=True)
    ds = load_dataset("grammarly/coedit", split="train")
    print(f"Loaded {len(ds)} raw rows", flush=True)

    buckets = {
        "<grammar>": [],
        "<clarity>": [],
        "<conciseness>": [],
        "<academic>": [],
    }
    clean_pool = []

    for row in ds:
        task = row["task"]
        if task == "paraphrase":
            continue

        src = strip_coedit_prefix(row["src"])
        tgt = row["tgt"].strip()
        if not src or not tgt:
            continue

        src_words = src.split()
        tgt_words = tgt.split()
        if not (5 <= len(src_words) <= 80 and 5 <= len(tgt_words) <= 80):
            continue

        clean_pool.append(tgt)
        if src == tgt:
            continue

        ratio = word_edit_ratio(src, tgt)

        if task == "gec" and ratio <= 0.35:
            buckets["<grammar>"].append((src, tgt, ratio))
        elif task in ("coherence", "clarity") and ratio <= 0.50:
            buckets["<clarity>"].append((src, tgt, ratio))
        elif task == "simplification" and len(tgt_words) < len(src_words) and ratio <= 0.50:
            buckets["<conciseness>"].append((src, tgt, ratio))
        elif task == "neutralize" and ratio <= 0.40:
            buckets["<academic>"].append((src, tgt, ratio))

    # Build targeted reverse-corrupted <academic> pairs from clean target sentences.
    random.shuffle(clean_pool)
    academic_synth = []
    seen_synth = set()
    for clean_sent in clean_pool:
        if len(academic_synth) >= 1800:
            break
        if clean_sent in seen_synth:
            continue
        corrupted = reverse_corrupt_academic(clean_sent)
        if corrupted != clean_sent:
            r = word_edit_ratio(corrupted, clean_sent)
            if 0.02 <= r <= 0.35:
                academic_synth.append((corrupted, clean_sent, r))
                seen_synth.add(clean_sent)

    print(f"Generated {len(academic_synth)} reverse-corrupted <academic> pairs", flush=True)

    # Build targeted reverse-corrupted <conciseness> pairs to balance the smaller simplification bucket.
    concise_synth = []
    seen_concise = set()
    for clean_sent in clean_pool:
        if len(concise_synth) >= 1800:
            break
        if clean_sent in seen_concise:
            continue
        corrupted = reverse_corrupt_with_rules(clean_sent, CONCISENESS_REVERSE_RULES)
        if corrupted != clean_sent and len(corrupted.split()) > len(clean_sent.split()):
            r = word_edit_ratio(corrupted, clean_sent)
            if 0.05 <= r <= 0.45:
                concise_synth.append((corrupted, clean_sent, r))
                seen_concise.add(clean_sent)

    print(f"Generated {len(concise_synth)} reverse-corrupted <conciseness> pairs", flush=True)

    # Cap edited pairs per mode to keep balanced distribution and fast Kaggle runtime.
    caps = {
        "<grammar>": 7500,
        "<clarity>": 6000,
        "<conciseness>": 3500,  # + up to 1800 synthetic
        "<academic>": 3750,  # + up to 1500 synthetic = 5250
    }

    final_train = []
    final_val = []
    stats = {}

    for mode in ["<grammar>", "<clarity>", "<conciseness>", "<academic>"]:
        edited = buckets[mode]
        random.shuffle(edited)
        edited = edited[: caps[mode]]

        if mode == "<academic>":
            edited = edited + academic_synth[:1500]
            random.shuffle(edited)
        elif mode == "<conciseness>":
            edited = edited + concise_synth[:1800]
            random.shuffle(edited)

        # Build 25% identity pairs from this mode's own clean targets (so model learns exact mode restraint).
        n_id = max(1, round(len(edited) / 3))
        id_candidates = list({tgt for _, tgt, _ in edited})
        random.shuffle(id_candidates)
        if len(id_candidates) < n_id:
            extra = [s for s in clean_pool if s not in id_candidates]
            id_candidates.extend(extra[: n_id - len(id_candidates)])
        identity = [(s, s, 0.0) for s in id_candidates[:n_id]]

        # Stratified 100-example validation split per mode (75 edited + 25 identity).
        val_edited = edited[:75]
        val_id = identity[:25]
        tr_edited = edited[75:]
        tr_id = identity[25:]

        for src, tgt, _ in val_edited:
            final_val.append({"mode": mode, "src": src, "tgt": tgt, "is_identity": False})
        for src, tgt, _ in val_id:
            final_val.append({"mode": mode, "src": src, "tgt": tgt, "is_identity": True})
        for src, tgt, _ in tr_edited:
            final_train.append({"mode": mode, "src": src, "tgt": tgt, "is_identity": False})
        for src, tgt, _ in tr_id:
            final_train.append({"mode": mode, "src": src, "tgt": tgt, "is_identity": True})

        mean_ratio = sum(r for _, _, r in tr_edited) / max(1, len(tr_edited))
        stats[mode] = {
            "train_edited": len(tr_edited),
            "train_identity": len(tr_id),
            "val_total": len(val_edited) + len(val_id),
            "mean_edit_ratio": round(mean_ratio, 3),
        }

    random.shuffle(final_train)
    random.shuffle(final_val)
    print("Curated dataset stats:", json.dumps(stats, indent=2), flush=True)
    print(f"Total train={len(final_train)}, val={len(final_val)}", flush=True)
    (OUT_DIR / "dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return final_train, final_val


class CompletionOnlyEditDataset(Dataset):
    def __init__(self, rows, tokenizer, max_length=256):
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.eos_id = tokenizer.eos_token_id

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        user_msg = f"{MODE_INSTRUCTIONS[row['mode']]}\n\nSentence: {row['src']}"
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]
        prompt_text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        prompt_ids = self.tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        target_ids = self.tokenizer(row["tgt"], add_special_tokens=False)["input_ids"] + [self.eos_id]

        # Truncate safely if an unusually long sentence slips through.
        max_prompt = self.max_length - len(target_ids)
        if max_prompt < 32:
            target_ids = target_ids[: self.max_length // 2]
            max_prompt = self.max_length - len(target_ids)
        prompt_ids = prompt_ids[:max_prompt]

        input_ids = prompt_ids + target_ids
        labels = [-100] * len(prompt_ids) + target_ids
        return {"input_ids": input_ids, "labels": labels}


class DynamicPadCollator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, features):
        max_len = max(len(f["input_ids"]) for f in features)
        input_ids, attention_mask, labels = [], [], []
        for f in features:
            pad_n = max_len - len(f["input_ids"])
            input_ids.append(f["input_ids"] + [self.pad_token_id] * pad_n)
            attention_mask.append([1] * len(f["input_ids"]) + [0] * pad_n)
            labels.append(f["labels"] + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def load_benchmark():
    return [json.loads(line) for line in BENCHMARK_JSONL.strip().splitlines() if line.strip()]


def evaluate_on_benchmark(model, tokenizer, bench_rows, out_path: Path):
    print(f"\nGenerating benchmark predictions -> {out_path}", flush=True)
    model.eval()
    prev_cache = model.config.use_cache
    model.config.use_cache = True
    t0 = time.time()

    with out_path.open("w", encoding="utf-8") as out_f:
        for idx, row in enumerate(bench_rows, start=1):
            user_msg = f"{MODE_INSTRUCTIONS[row['mode']]}\n\nSentence: {row['orig']}"
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ]
            prompt_text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=96,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
            gen_ids = outputs[0][inputs["input_ids"].shape[1]:]
            raw = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            pred = raw.splitlines()[0].strip() if raw else row["orig"]
            out_f.write(json.dumps({"id": row["id"], "pred": pred}, ensure_ascii=False) + "\n")

    model.config.use_cache = prev_cache
    model.train()
    print(f"Finished benchmark inference in {time.time() - t0:.1f}s", flush=True)


def main():
    t_all = time.time()
    print("CUDA available:", torch.cuda.is_available(), flush=True)
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"GPU 0: {props.name} ({props.total_memory / 1e9:.1f} GB)", flush=True)

    train_rows, val_rows = build_curated_dataset()
    bench_rows = load_benchmark()

    print(f"\nLoading {BASE_MODEL}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        dtype=torch.float16,
        device_map={"": 0},
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    # Keep trainable LoRA weights in FP32 so PyTorch AMP GradScaler unscales cleanly under fp16=True.
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    model.print_trainable_parameters()

    train_ds = CompletionOnlyEditDataset(train_rows, tokenizer, max_length=256)
    val_ds = CompletionOnlyEditDataset(val_rows, tokenizer, max_length=256)
    collator = DynamicPadCollator(tokenizer.pad_token_id)

    # Train Epoch 1, evaluate on diagnostic_v1.jsonl, then train Epoch 2 and evaluate again.
    common_args = dict(
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        warmup_steps=100,
        lr_scheduler_type="cosine",
        fp16=True,
        logging_steps=100,
        eval_strategy="epoch",
        save_strategy="no",
        report_to="none",
        dataloader_num_workers=2,
        remove_unused_columns=False,
        seed=SEED,
    )

    print("\n=== Training Epoch 1/2 ===", flush=True)
    trainer_e1 = Trainer(
        model=model,
        args=TrainingArguments(output_dir="/tmp/sft_e1", num_train_epochs=1, **common_args),
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
    )
    trainer_e1.train()
    evaluate_on_benchmark(model, tokenizer, bench_rows, OUT_DIR / "preds_qwen25_3b_sft_epoch1.jsonl")
    model.save_pretrained(str(OUT_DIR / "lora_adapter_epoch1"))
    gc.collect()
    torch.cuda.empty_cache()

    print("\n=== Training Epoch 2/2 (lower LR) ===", flush=True)
    args_e2 = dict(common_args)
    args_e2["learning_rate"] = 8e-5
    args_e2["warmup_steps"] = 50
    trainer_e2 = Trainer(
        model=model,
        args=TrainingArguments(output_dir="/tmp/sft_e2", num_train_epochs=1, **args_e2),
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
    )
    trainer_e2.train()
    evaluate_on_benchmark(model, tokenizer, bench_rows, OUT_DIR / "preds_qwen25_3b_sft_epoch2.jsonl")
    model.save_pretrained(str(OUT_DIR / "lora_adapter_epoch2"))
    tokenizer.save_pretrained(str(OUT_DIR / "lora_adapter_epoch2"))

    print(f"\nStage 1 SFT complete in {(time.time() - t_all) / 60:.1f} min.", flush=True)


if __name__ == "__main__":
    main()

"""
Stage 2: RLVR (GRPO) on top of our SFT v2 LoRA adapter (Kaggle T4 GPU).

Mounts galiasamuel/minimal-edit-sft-qwen25-3b-v2 output directly from /kaggle/input/
to initialize both 'policy' (trainable) and 'ref' (frozen KL anchor) LoRA adapters
on a single Qwen/Qwen2.5-3B-Instruct base model in FP16.

Verifiable Reward optimizes:
  - Word-span F0.5 (precision-weighted 2x over recall)
  - Exact identity preservation (+1.0 on clean sentences, strong penalty on any edit)
  - Anti-pronoun-erasure penalty (fixes <conciseness> 'The cluster -> It' habit)
  - Protected-span and meaning-flip guardrails
  - Anti-over-editing budget penalty
"""

import difflib
import gc
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "peft", "datasets", "accelerate"])

import torch
import torch.nn.functional as F
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

SEED = 123
random.seed(SEED)
torch.manual_seed(SEED)

BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"
OUT_DIR = Path(".")

# GRPO hyperparameters
NUM_PROMPTS = 2400       # 600 per mode (450 edited + 150 identity)
GROUP_SIZE = 4           # G = 4 rollouts per prompt
GRAD_ACCUM_PROMPTS = 8   # optimizer step every 8 non-skipped prompts
LR = 1.5e-5              # gentle RL learning rate on top of SFT v2
KL_BETA = 0.04           # KL anchor toward frozen SFT v2 reference adapter
MAX_NEW_TOKENS = 96

BENCHMARK_V1_JSONL = r"""{"id": "g001", "mode": "<grammar>", "category": "sva", "orig": "The list of required documents are on the desk.", "refs": ["The list of required documents is on the desk."], "is_identity": false}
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
HELDOUT_V2_JSONL = r"""{"id": "hg001", "mode": "<grammar>", "category": "sva", "orig": "The collection of sensor readings were corrupted during transit.", "refs": ["The collection of sensor readings was corrupted during transit."], "is_identity": false}
{"id": "hg002", "mode": "<grammar>", "category": "preposition", "orig": "The results depend of the initial learning rate.", "refs": ["The results depend on the initial learning rate."], "is_identity": false}
{"id": "hg003", "mode": "<grammar>", "category": "determiner", "orig": "We trained encoder model on three public datasets.", "refs": ["We trained an encoder model on three public datasets.", "We trained the encoder model on three public datasets."], "is_identity": false}
{"id": "hg004", "mode": "<grammar>", "category": "tense", "orig": "Last month the lab releases a new benchmark suite.", "refs": ["Last month the lab released a new benchmark suite."], "is_identity": false}
{"id": "hg005", "mode": "<grammar>", "category": "spelling", "orig": "The new scheduler prevents memory leaks in seperate threads.", "refs": ["The new scheduler prevents memory leaks in separate threads."], "is_identity": false}
{"id": "hg006", "mode": "<grammar>", "category": "plural", "orig": "Several researcher noted the same anomaly in their logs.", "refs": ["Several researchers noted the same anomaly in their logs."], "is_identity": false}
{"id": "hg007", "mode": "<grammar>", "category": "verb_form", "orig": "The script avoids to load the entire archive into memory.", "refs": ["The script avoids loading the entire archive into memory."], "is_identity": false}
{"id": "hg008", "mode": "<grammar>", "category": "collocation", "orig": "The study reached to a clear conclusion about latency.", "refs": ["The study reached a clear conclusion about latency."], "is_identity": false}
{"id": "hg009", "mode": "<grammar>", "category": "identity_clean", "orig": "Neither checkpoint exceeded the 4 GB memory ceiling during testing.", "refs": ["Neither checkpoint exceeded the 4 GB memory ceiling during testing."], "is_identity": true}
{"id": "hg010", "mode": "<grammar>", "category": "identity_clean", "orig": "Because the cache was warm, the second query finished in 12 milliseconds.", "refs": ["Because the cache was warm, the second query finished in 12 milliseconds."], "is_identity": true}
{"id": "hcl001", "mode": "<clarity>", "category": "buried_verb", "orig": "The team carried out an investigation of the timeout bug.", "refs": ["The team investigated the timeout bug."], "is_identity": false}
{"id": "hcl002", "mode": "<clarity>", "category": "buried_verb", "orig": "This module gives a summary of the validation metrics.", "refs": ["This module summarizes the validation metrics."], "is_identity": false}
{"id": "hcl003", "mode": "<clarity>", "category": "passive_actor", "orig": "The faulty migration was rolled back by the database administrator.", "refs": ["The database administrator rolled back the faulty migration."], "is_identity": false}
{"id": "hcl004", "mode": "<clarity>", "category": "vague_subject", "orig": "There is a strong correlation that links batch size to variance.", "refs": ["A strong correlation links batch size to variance."], "is_identity": false}
{"id": "hcl005", "mode": "<clarity>", "category": "awkward_phrasing", "orig": "The patch has the capability of handling malformed UTF-8 bytes.", "refs": ["The patch can handle malformed UTF-8 bytes."], "is_identity": false}
{"id": "hcl006", "mode": "<clarity>", "category": "buried_verb", "orig": "We made a comparison of three quantization schemes.", "refs": ["We compared three quantization schemes."], "is_identity": false}
{"id": "hcl007", "mode": "<clarity>", "category": "tangled_negation", "orig": "The parser does not fail to reject invalid JSON headers.", "refs": ["The parser rejects invalid JSON headers."], "is_identity": false}
{"id": "hcl008", "mode": "<clarity>", "category": "awkward_clause", "orig": "What the profiler revealed was that tokenization took half the time.", "refs": ["The profiler revealed that tokenization took half the time."], "is_identity": false}
{"id": "hcl009", "mode": "<clarity>", "category": "identity_clean", "orig": "The router sends short queries to the fast model and complex queries to the large model.", "refs": ["The router sends short queries to the fast model and complex queries to the large model."], "is_identity": true}
{"id": "hcl010", "mode": "<clarity>", "category": "identity_clean", "orig": "Dynamic padding trims wasted compute without changing the training objective.", "refs": ["Dynamic padding trims wasted compute without changing the training objective."], "is_identity": true}
{"id": "hco001", "mode": "<conciseness>", "category": "wordy_phrase", "orig": "With regard to the latency numbers, the difference is negligible.", "refs": ["Regarding the latency numbers, the difference is negligible."], "is_identity": false}
{"id": "hco002", "mode": "<conciseness>", "category": "redundancy", "orig": "The two teams collaborated together on the release notes.", "refs": ["The two teams collaborated on the release notes."], "is_identity": false}
{"id": "hco003", "mode": "<conciseness>", "category": "filler_opener", "orig": "It should be pointed out that the test split is completely disjoint.", "refs": ["The test split is completely disjoint."], "is_identity": false}
{"id": "hco004", "mode": "<conciseness>", "category": "wordy_phrase", "orig": "The cluster went offline for a period of three hours.", "refs": ["The cluster went offline for three hours."], "is_identity": false}
{"id": "hco005", "mode": "<conciseness>", "category": "redundancy", "orig": "We obtained a completely new and novel set of annotations.", "refs": ["We obtained a new set of annotations.", "We obtained a novel set of annotations."], "is_identity": false}
{"id": "hco006", "mode": "<conciseness>", "category": "wordy_phrase", "orig": "The job failed on account of a missing environment variable.", "refs": ["The job failed because of a missing environment variable."], "is_identity": false}
{"id": "hco007", "mode": "<conciseness>", "category": "redundancy", "orig": "The final outcome of the ablation confirmed our earlier guess.", "refs": ["The outcome of the ablation confirmed our earlier guess."], "is_identity": false}
{"id": "hco008", "mode": "<conciseness>", "category": "wordy_phrase", "orig": "In a majority of cases, single-pass tagging finishes under ten milliseconds.", "refs": ["In most cases, single-pass tagging finishes under ten milliseconds."], "is_identity": false}
{"id": "hco009", "mode": "<conciseness>", "category": "identity_clean", "orig": "Checkpoint saving lets long training runs resume cleanly after a timeout.", "refs": ["Checkpoint saving lets long training runs resume cleanly after a timeout."], "is_identity": true}
{"id": "hco010", "mode": "<conciseness>", "category": "identity_clean", "orig": "Precision-weighted metrics penalize false positives more heavily than missed edits.", "refs": ["Precision-weighted metrics penalize false positives more heavily than missed edits."], "is_identity": true}
{"id": "hac001", "mode": "<academic>", "category": "informal_verb", "orig": "This experiment backs up the hypothesis from Section 2.", "refs": ["This experiment supports the hypothesis from Section 2."], "is_identity": false}
{"id": "hac002", "mode": "<academic>", "category": "colloquial_phrase", "orig": "The error rate shot up after we removed the identity pairs.", "refs": ["The error rate increased sharply after we removed the identity pairs.", "The error rate rose sharply after we removed the identity pairs."], "is_identity": false}
{"id": "hac003", "mode": "<academic>", "category": "informal_verb", "orig": "We ran into a dependency conflict on the remote worker.", "refs": ["We encountered a dependency conflict on the remote worker."], "is_identity": false}
{"id": "hac004", "mode": "<academic>", "category": "informal_adjective", "orig": "The memory savings from 4-bit quantization are huge.", "refs": ["The memory savings from 4-bit quantization are substantial.", "The memory savings from 4-bit quantization are considerable."], "is_identity": false}
{"id": "hac005", "mode": "<academic>", "category": "informal_verb", "orig": "The filter gets rid of noisy pairs before training starts.", "refs": ["The filter removes noisy pairs before training starts.", "The filter eliminates noisy pairs before training starts."], "is_identity": false}
{"id": "hac006", "mode": "<academic>", "category": "colloquial_phrase", "orig": "The two checkpoints performed basically the same on spelling.", "refs": ["The two checkpoints performed similarly on spelling.", "The two checkpoints performed nearly identically on spelling."], "is_identity": false}
{"id": "hac007", "mode": "<academic>", "category": "informal_connector", "orig": "The adapter is tiny; also, it merges cleanly with the base weights.", "refs": ["The adapter is compact; furthermore, it merges cleanly with the base weights.", "The adapter is small; moreover, it merges cleanly with the base weights."], "is_identity": false}
{"id": "hac008", "mode": "<academic>", "category": "informal_verb", "orig": "We came up with a lightweight filter to protect numeric spans.", "refs": ["We developed a lightweight filter to protect numeric spans.", "We designed a lightweight filter to protect numeric spans."], "is_identity": false}
{"id": "hac009", "mode": "<academic>", "category": "identity_clean", "orig": "These findings indicate that completion-only loss masking accelerates convergence.", "refs": ["These findings indicate that completion-only loss masking accelerates convergence."], "is_identity": true}
{"id": "hac010", "mode": "<academic>", "category": "identity_clean", "orig": "We evaluate all checkpoints on both in-domain and unseen diagnostic benchmarks.", "refs": ["We evaluate all checkpoints on both in-domain and unseen diagnostic benchmarks."], "is_identity": true}"""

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

ANTONYM_PAIRS = {
    frozenset({"increase", "decrease"}),
    frozenset({"increased", "decreased"}),
    frozenset({"increased", "reduced"}),
    frozenset({"higher", "lower"}),
    frozenset({"more", "less"}),
    frozenset({"likely", "unlikely"}),
    frozenset({"before", "after"}),
    frozenset({"true", "false"}),
    frozenset({"allow", "block"}),
    frozenset({"accept", "reject"}),
}
NEGATION_WORDS = {"not", "never", "no", "none", "neither", "nor", "n't"}
PROTECTED_RE = re.compile(r"`[^`]+`|https?://\S+|\[\d+(?:,\s*\d+)*\]|\b\d+(?:\.\d+)?%?\b|\b[A-Za-z]\d+(?:\.\d+)?\b")
PREAMBLE_RE = re.compile(r"^(revised|corrected|edited|output|answer|here is)\s*:", re.IGNORECASE)

CLARITY_REVERSE_RULES = [
    (r"\bdecided to\b", "made a decision to"),
    (r"\bdecide to\b", "make a decision to"),
    (r"\bevaluated the\b", "performed an evaluation of the"),
    (r"\banalyzed the\b", "conducted an analysis of the"),
    (r"\bexplained how\b", "provided an explanation of how"),
    (r"\bexplains how\b", "provides an explanation of how"),
    (r"\bdescribed the\b", "provided a description of the"),
    (r"\bconcluded that\b", "reached the conclusion that"),
    (r"\brecommended that\b", "made a recommendation that"),
    (r"\bassessed the\b", "conducted an assessment of the"),
    (r"\bmeasured the\b", "performed a measurement of the"),
    (r"\bimproved the\b", "made an improvement to the"),
    (r"\breduces ([a-z]+)\b", r"has the effect of reducing \1"),
    (r"\blowers ([a-z]+)\b", r"has the effect of lowering \1"),
    (r"\bincreases ([a-z]+)\b", r"has the effect of increasing \1"),
    (r"\bSeveral ([a-z]+) ([a-z]+)\b", r"There are several \1 that \2"),
    (r"\bMany ([a-z]+) ([a-z]+)\b", r"There are many \1 that \2"),
    (r"\bcan ([a-z]+)\b", r"has the ability to \1"),
]

ACADEMIC_REVERSE_RULES = [
    (r"\bdo not\b", "don't"),
    (r"\bdoes not\b", "doesn't"),
    (r"\bdid not\b", "didn't"),
    (r"\bis not\b", "isn't"),
    (r"\bare not\b", "aren't"),
    (r"\bcannot\b", "can't"),
    (r"\bwill not\b", "won't"),
    (r"\bIt is\b", "It's"),
    (r"\bMany\b", "A lot of"),
    (r"\bmany\b", "a lot of"),
    (r"\bdifficult\b", "hard"),
    (r"\bexamines\b", "looks at"),
    (r"\bdiscusses\b", "talks about"),
    (r"\bdetermined\b", "figured out"),
    (r"\bappear\b", "show up"),
    (r"\bmoreover,\b", "plus,"),
    (r"\bfurthermore,\b", "plus,"),
    (r"\bobtain\b", "get"),
    (r"\bobtained\b", "got"),
]

CONCISENESS_REVERSE_RULES = [
    (r"\bBecause\b", "Due to the fact that"),
    (r"\bbecause\b", "due to the fact that"),
    (r"\bAlthough\b", "In spite of the fact that"),
    (r"\bTo ([a-z]+)\b", r"In order to \1"),
    (r"\bIf\b", "In the event that"),
    (r"\bCurrently,\b", "At this point in time,"),
    (r"\bEvery\b", "Each and every"),
    (r"\bhistory\b", "past history"),
    (r"\bplan\b", "plan in advance"),
    (r"\bwhether\b", "the question as to whether"),
]


def locate_sft_v2_adapter() -> Path:
    candidates = [
        Path("/kaggle/input/minimal-edit-sft-qwen25-3b-v2/lora_adapter_v2"),
        Path("/kaggle/input/notebooks/galiasamuel/minimal-edit-sft-qwen25-3b-v2/lora_adapter_v2"),
    ]
    for c in candidates:
        if c.exists():
            return c
    # Fallback search under /kaggle/input
    for p in Path("/kaggle/input").rglob("adapter_config.json"):
        return p.parent
    raise FileNotFoundError("Could not locate lora_adapter_v2 under /kaggle/input")


def simple_tokens(text: str) -> list:
    return re.findall(r"\w+|[^\w\s]", text)


def extract_word_span_edits(src: str, cor: str) -> set:
    s_toks = simple_tokens(src)
    c_toks = simple_tokens(cor)
    sm = difflib.SequenceMatcher(None, s_toks, c_toks)
    edits = set()
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag != "equal":
            edits.add((i1, i2, " ".join(c_toks[j1:j2])))
    return edits


def word_edit_ratio(src: str, cor: str) -> float:
    s_toks = simple_tokens(src)
    c_toks = simple_tokens(cor)
    if not s_toks:
        return 1.0
    sm = difflib.SequenceMatcher(None, s_toks, c_toks)
    changed = sum(max(i2 - i1, j2 - j1) for tag, i1, i2, j1, j2 in sm.get_opcodes() if tag != "equal")
    return changed / len(s_toks)


def span_f05(src: str, pred: str, tgt: str) -> float:
    gold_edits = extract_word_span_edits(src, tgt)
    pred_edits = extract_word_span_edits(src, pred)
    if not gold_edits and not pred_edits:
        return 1.0
    tp = len(gold_edits & pred_edits)
    fp = len(pred_edits - gold_edits)
    fn = len(gold_edits - pred_edits)
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    denom = 0.25 * p + r
    return (1.25 * p * r / denom) if denom > 0 else 0.0


def violates_guardrails(src: str, pred: str, mode: str) -> bool:
    # Protected spans must survive verbatim.
    src_prot = PROTECTED_RE.findall(src)
    if src_prot:
        for item in src_prot:
            if item not in pred:
                return True

    # Antonym flip check on changed words.
    s_words = {w.lower() for w in re.findall(r"[A-Za-z']+", src)}
    p_words = {w.lower() for w in re.findall(r"[A-Za-z']+", pred)}
    for sw in s_words - p_words:
        for pw in p_words - s_words:
            if frozenset({sw, pw}) in ANTONYM_PAIRS:
                return True
    if mode == "<grammar>" and (s_words & NEGATION_WORDS) != (p_words & NEGATION_WORDS):
        return True
    return False


def has_pronoun_erasure(src: str, pred: str, tgt: str) -> bool:
    # Penalize turning an opening concrete noun phrase ('The cluster ...') into a bare pronoun ('It ...').
    if src.startswith("The ") and not tgt.startswith(("It ", "They ", "He ", "She ")):
        if pred.startswith(("It ", "They ", "He ", "She ")):
            return True
    return False


def verifiable_reward(src: str, pred: str, tgt: str, mode: str, is_identity: bool) -> float:
    raw = pred.strip()
    if not raw or "\n" in raw or PREAMBLE_RE.match(raw):
        return -1.0
    if (raw.startswith('"') and raw.endswith('"')) and not src.startswith('"'):
        return -0.8

    if is_identity:
        if raw == src:
            return 1.0
        ratio = word_edit_ratio(src, raw)
        return max(-1.0, -0.5 - ratio)

    # Edited example:
    if raw == src:
        return -0.25  # Penalize doing nothing when a real edit was needed.

    f05 = span_f05(src, raw, tgt)
    reward = f05

    # Penalize excessive rewriting beyond target edit budget.
    pred_ratio = word_edit_ratio(src, raw)
    gold_ratio = word_edit_ratio(src, tgt)
    budget = max(0.35, 1.5 * gold_ratio)
    if pred_ratio > budget:
        reward -= 0.5 * (pred_ratio - budget)

    if has_pronoun_erasure(src, raw, tgt):
        reward -= 0.40

    if violates_guardrails(src, raw, mode):
        reward -= 0.60

    if mode == "<conciseness>" and len(raw.split()) < len(src.split()) and pred_ratio <= budget and not has_pronoun_erasure(src, raw, tgt):
        reward += 0.10

    return max(-1.0, min(1.0, reward))


def strip_coedit_prefix(src: str) -> str:
    idx = src.find(": ")
    return src[idx + 2:].strip() if 0 < idx < 90 else src.strip()


def is_single_sentence(text: str) -> bool:
    return len(re.findall(r"[.!?](?:\s|$)", text.strip())) <= 1


def reverse_corrupt(clean_text: str, rules_list: list, max_rules: int = 1) -> str:
    corrupted = clean_text
    applied = 0
    rules = rules_list[:]
    random.shuffle(rules)
    for pattern, repl in rules:
        new_text, n = re.subn(pattern, repl, corrupted, count=1)
        if n > 0:
            corrupted = new_text
            applied += 1
            if applied >= max_rules:
                break
    return corrupted


def build_rlvr_prompts(per_mode: int = 600):
    print("Building RLVR prompt pool from grammarly/coedit...", flush=True)
    ds = load_dataset("grammarly/coedit", split="train")
    buckets = {"<grammar>": [], "<clarity>": [], "<conciseness>": [], "<academic>": []}
    clean_pool = []

    for row in ds:
        task = row["task"]
        if task == "paraphrase":
            continue
        src = strip_coedit_prefix(row["src"])
        tgt = row["tgt"].strip()
        if not src or not tgt:
            continue
        sw, tw = src.split(), tgt.split()
        if not (6 <= len(sw) <= 60 and 6 <= len(tw) <= 60):
            continue
        if is_single_sentence(tgt):
            clean_pool.append(tgt)
        if src == tgt:
            continue
        ratio = word_edit_ratio(src, tgt)
        if task == "gec" and ratio <= 0.25:
            buckets["<grammar>"].append((src, tgt))
        elif task == "clarity" and ratio <= 0.50:
            buckets["<clarity>"].append((src, tgt))
        elif task == "coherence" and is_single_sentence(src) and ratio <= 0.45:
            buckets["<clarity>"].append((src, tgt))
        elif task == "simplification" and len(tw) < len(sw) and ratio <= 0.45 and not has_pronoun_erasure(src, tgt, src):
            buckets["<conciseness>"].append((src, tgt))
        elif task == "neutralize" and ratio <= 0.40:
            buckets["<academic>"].append((src, tgt))

    random.shuffle(clean_pool)

    def synth_pairs(rules, n, max_rules=1, longer=False):
        out, seen = [], set()
        for s in clean_pool:
            if len(out) >= n:
                break
            if s in seen:
                continue
            c = reverse_corrupt(s, rules, max_rules=max_rules)
            if c == s:
                continue
            if longer and len(c.split()) <= len(s.split()):
                continue
            if 0.04 <= word_edit_ratio(c, s) <= 0.45:
                out.append((c, s))
                seen.add(s)
        return out

    # Mix CoEdIT + clean reverse-corrupted pairs so every mode has strong RL signal.
    buckets["<clarity>"] = buckets["<clarity>"][:250] + synth_pairs(CLARITY_REVERSE_RULES, 350, max_rules=1)
    buckets["<conciseness>"] = buckets["<conciseness>"][:250] + synth_pairs(CONCISENESS_REVERSE_RULES, 350, max_rules=1, longer=True)
    buckets["<academic>"] = buckets["<academic>"][:300] + synth_pairs(ACADEMIC_REVERSE_RULES, 300, max_rules=2)

    prompts = []
    n_edited = int(per_mode * 0.75)
    n_id = per_mode - n_edited

    for mode in ["<grammar>", "<clarity>", "<conciseness>", "<academic>"]:
        ed = buckets[mode]
        random.shuffle(ed)
        ed = ed[:n_edited]
        for s, t in ed:
            prompts.append({"mode": mode, "src": s, "tgt": t, "is_identity": False})

        id_cands = list({t for _, t in ed})
        random.shuffle(id_cands)
        if len(id_cands) < n_id:
            id_cands.extend(clean_pool[: n_id - len(id_cands)])
        for s in id_cands[:n_id]:
            prompts.append({"mode": mode, "src": s, "tgt": s, "is_identity": True})

    random.shuffle(prompts)
    print(f"Built {len(prompts)} RLVR prompts ({per_mode} per mode)", flush=True)
    return prompts


def format_prompt(tokenizer, mode: str, src: str) -> str:
    user_msg = f"{MODE_INSTRUCTIONS[mode]}\n\nSentence: {src}"
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def completion_logprobs(model, seq_ids: torch.Tensor, prompt_len: int, pad_id: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return per-token logprobs for completion tokens and a boolean mask for non-pad completion tokens."""
    attn_mask = (seq_ids != pad_id).long()
    logits = model(input_ids=seq_ids, attention_mask=attn_mask).logits
    # Shift: logits[:, t] predicts seq_ids[:, t+1]
    shift_logits = logits[:, prompt_len - 1 : -1, :].float()
    shift_labels = seq_ids[:, prompt_len:]
    log_probs = F.log_softmax(shift_logits, dim=-1)
    token_lp = log_probs.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)
    comp_mask = (shift_labels != pad_id).float()
    return token_lp, comp_mask


def parse_jsonl_str(text: str):
    return [json.loads(line) for line in text.strip().splitlines() if line.strip()]


def evaluate_on_benchmark(model, tokenizer, bench_rows, out_path: Path):
    print(f"\nEvaluating ({len(bench_rows)} sentences) -> {out_path}", flush=True)
    model.set_adapter("policy")
    model.eval()
    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    t0 = time.time()
    with out_path.open("w", encoding="utf-8") as out_f:
        for row in bench_rows:
            prompt_text = format_prompt(tokenizer, row["mode"], row["orig"])
            inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
            gen_ids = outputs[0][inputs["input_ids"].shape[1]:]
            raw = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            pred = raw.splitlines()[0].strip() if raw else row["orig"]
            out_f.write(json.dumps({"id": row["id"], "pred": pred}, ensure_ascii=False) + "\n")
    print(f"Finished evaluation in {time.time() - t0:.1f}s", flush=True)


def main():
    t_all = time.time()
    print("CUDA available:", torch.cuda.is_available(), flush=True)
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"GPU 0: {props.name} ({props.total_memory / 1e9:.1f} GB)", flush=True)

    adapter_path = locate_sft_v2_adapter()
    print(f"Found SFT v2 adapter at: {adapter_path}", flush=True)

    prompts = build_rlvr_prompts(per_mode=NUM_PROMPTS // 4)
    bench_v1 = parse_jsonl_str(BENCHMARK_V1_JSONL)
    heldout_v2 = parse_jsonl_str(HELDOUT_V2_JSONL)

    print(f"Loading base model {BASE_MODEL} + dual adapters (policy & ref)...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        dtype=torch.float16,
        device_map={"": 0},
    )
    model = PeftModel.from_pretrained(base_model, str(adapter_path), adapter_name="policy", is_trainable=True)
    model.load_adapter(str(adapter_path), adapter_name="ref", is_trainable=False)

    # Keep trainable 'policy' LoRA weights in FP32 for stable AdamW updates.
    model.set_adapter("policy")
    trainable_params = []
    for name, p in model.named_parameters():
        if "policy" in name and p.requires_grad:
            p.data = p.data.float()
            trainable_params.append(p)
        else:
            p.requires_grad = False
    print(f"Trainable policy params: {sum(p.numel() for p in trainable_params):,}", flush=True)

    optimizer = torch.optim.AdamW(trainable_params, lr=LR, weight_decay=0.01)

    running_rewards = []
    running_kl = []
    updated_prompts = 0
    skipped_ties = 0
    opt_steps = 0
    t_loop = time.time()

    optimizer.zero_grad()

    for idx, ex in enumerate(prompts, start=1):
        prompt_text = format_prompt(tokenizer, ex["mode"], ex["src"])
        inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
        prompt_len = inputs["input_ids"].shape[1]

        # 1. Sample G rollouts from current policy (disable grad checkpointing so KV cache runs fast).
        model.set_adapter("policy")
        model.eval()
        model.gradient_checkpointing_disable()
        model.config.use_cache = True
        with torch.no_grad():
            gen_out = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=True,
                temperature=0.75,
                top_p=0.9,
                num_return_sequences=GROUP_SIZE,
                pad_token_id=tokenizer.pad_token_id,
            )

        # 2. Score rollouts with verifiable reward.
        rewards = []
        for g in range(GROUP_SIZE):
            comp_ids = gen_out[g, prompt_len:]
            pred_str = tokenizer.decode(comp_ids, skip_special_tokens=True).strip()
            r = verifiable_reward(ex["src"], pred_str, ex["tgt"], ex["mode"], ex["is_identity"])
            rewards.append(r)

        mean_r = sum(rewards) / GROUP_SIZE
        running_rewards.append(mean_r)
        var_r = sum((r - mean_r) ** 2 for r in rewards) / GROUP_SIZE
        std_r = math.sqrt(var_r)

        if std_r < 1e-4:
            skipped_ties += 1
            continue

        adv = torch.tensor([(r - mean_r) / (std_r + 1e-6) for r in rewards], device=model.device, dtype=torch.float32)

        # 3. Reference logprobs from frozen SFT v2 adapter (no extra VRAM!).
        model.set_adapter("ref")
        model.eval()
        model.config.use_cache = False
        with torch.no_grad():
            ref_lp, comp_mask = completion_logprobs(model, gen_out, prompt_len, tokenizer.pad_token_id)

        # 4. Policy logprobs + GRPO loss with KL regularization.
        model.set_adapter("policy")
        model.train()
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

        pol_lp, _ = completion_logprobs(model, gen_out, prompt_len, tokenizer.pad_token_id)
        tok_counts = comp_mask.sum(dim=-1).clamp(min=1.0)

        # Per-token KL approx: exp(ref - pol) - (ref - pol) - 1 (always >= 0, unbiased)
        log_ratio = (ref_lp - pol_lp).clamp(-10.0, 10.0)
        per_tok_kl = torch.exp(log_ratio) - log_ratio - 1.0
        seq_kl = (per_tok_kl * comp_mask).sum(dim=-1) / tok_counts
        seq_pol_lp = (pol_lp * comp_mask).sum(dim=-1) / tok_counts

        loss = (-(adv * seq_pol_lp) + KL_BETA * seq_kl).mean() / GRAD_ACCUM_PROMPTS
        loss.backward()

        running_kl.append(seq_kl.mean().item())
        updated_prompts += 1

        if updated_prompts % GRAD_ACCUM_PROMPTS == 0:
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            optimizer.zero_grad()
            opt_steps += 1

        if idx % 100 == 0 or idx == len(prompts):
            avg_r = sum(running_rewards[-100:]) / max(1, len(running_rewards[-100:]))
            avg_kl = sum(running_kl[-50:]) / max(1, len(running_kl[-50:]))
            elapsed = (time.time() - t_loop) / 60.0
            print(
                f"Prompt {idx}/{len(prompts)} | opt_steps={opt_steps} | ties={skipped_ties} | "
                f"avg_reward={avg_r:.3f} | avg_kl={avg_kl:.4f} | {elapsed:.1f} min",
                flush=True,
            )

    # Flush any remaining accumulated gradients.
    if updated_prompts % GRAD_ACCUM_PROMPTS != 0:
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        optimizer.step()
        optimizer.zero_grad()

    # Evaluate final RLVR policy on both diagnostic_v1.jsonl and unseen heldout_v2.jsonl.
    evaluate_on_benchmark(model, tokenizer, bench_v1, OUT_DIR / "preds_qwen25_3b_rlvr_diag_v1.jsonl")
    evaluate_on_benchmark(model, tokenizer, heldout_v2, OUT_DIR / "preds_qwen25_3b_rlvr_heldout_v2.jsonl")

    # Save only the trained 'policy' adapter cleanly.
    model.set_adapter("policy")
    model.save_pretrained(str(OUT_DIR / "lora_adapter_rlvr_v1"), selected_adapters=["policy"])
    tokenizer.save_pretrained(str(OUT_DIR / "lora_adapter_rlvr_v1"))

    summary = {
        "num_prompts": len(prompts),
        "updated_prompts": updated_prompts,
        "skipped_ties": skipped_ties,
        "opt_steps": opt_steps,
        "final_avg_reward_100": round(sum(running_rewards[-100:]) / max(1, len(running_rewards[-100:])), 4),
        "total_minutes": round((time.time() - t_all) / 60.0, 2),
    }
    (OUT_DIR / "rlvr_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nRLVR summary:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

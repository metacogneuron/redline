"""
Quick (~5 min) Kaggle GPU evaluation of linear LoRA weight merges between:
  - lora_adapter_v3_human (strongest <grammar> 0.938, <academic> 0.698, 100% identity)
  - lora_adapter_rlvr_v2  (strongest <clarity> 0.595, <conciseness> 0.643/0.455, 100% unseen identity)

Tests two merge ratios (50/50 and 60/40 favoring v3_human) on both
diagnostic_v1.jsonl and unseen heldout_v2.jsonl, and saves both merged LoRA adapters.
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "peft", "accelerate"])

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"
OUT_DIR = Path(".")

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


def find_adapter(keyword: str) -> Path:
    for p in Path("/kaggle/input").rglob("adapter_config.json"):
        if keyword in str(p):
            return p.parent
    raise FileNotFoundError(f"Could not find adapter containing '{keyword}' under /kaggle/input")


def parse_jsonl_str(text: str):
    return [json.loads(line) for line in text.strip().splitlines() if line.strip()]


def evaluate_adapter(model, tokenizer, adapter_name: str, bench_rows: list, out_path: Path):
    model.set_adapter(adapter_name)
    model.eval()
    t0 = time.time()
    with out_path.open("w", encoding="utf-8") as out_f:
        for row in bench_rows:
            user_msg = f"{MODE_INSTRUCTIONS[row['mode']]}\n\nSentence: {row['orig']}"
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ]
            prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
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
    print(f"Evaluated {adapter_name} -> {out_path} ({time.time() - t0:.1f}s)", flush=True)


def main():
    v3_path = find_adapter("v3_human")
    rl_path = find_adapter("rlvr_v2")
    print(f"Found v3_human: {v3_path}", flush=True)
    print(f"Found rlvr_v2:  {rl_path}", flush=True)

    bench_v1 = parse_jsonl_str(BENCHMARK_V1_JSONL)
    heldout_v2 = parse_jsonl_str(HELDOUT_V2_JSONL)

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        dtype=torch.float16,
        device_map={"": 0},
    )

    model = PeftModel.from_pretrained(base_model, str(v3_path), adapter_name="v3_human")
    model.load_adapter(str(rl_path), adapter_name="rlvr_v2")

    for name, weights in [("merge_50_50", [0.5, 0.5]), ("merge_60_40", [0.6, 0.4])]:
        print(f"\nCreating linear merge {name} with weights {weights}...", flush=True)
        model.add_weighted_adapter(
            adapters=["v3_human", "rlvr_v2"],
            weights=weights,
            adapter_name=name,
            combination_type="linear",
        )
        evaluate_adapter(model, tokenizer, name, bench_v1, OUT_DIR / f"preds_{name}_diag_v1.jsonl")
        evaluate_adapter(model, tokenizer, name, heldout_v2, OUT_DIR / f"preds_{name}_heldout_v2.jsonl")

    # Save both merged adapters (~114 MB each) so the winner is ready for GGUF export.
    model.save_pretrained(str(OUT_DIR / "merged_adapters"), selected_adapters=["merge_50_50", "merge_60_40"])
    print("\nLoRA merge evaluation complete.", flush=True)


if __name__ == "__main__":
    main()

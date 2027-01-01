"""
Kaggle GPU benchmark of the strongest open-weight writing/GEC baselines
against data/diagnostic_v1.jsonl.

Models evaluated:
  1. grammarly/coedit-large (770M, FP16) - Grammarly open multi-mode seq2seq
  2. grammarly/coedit-xl (3B, FP16) - Grammarly 3B open multi-mode seq2seq
  3. Qwen/Qwen2.5-3B-Instruct (3B, FP16) - Modern open 3B LLM with strict minimal-edit prompt
  4. Qwen/Qwen2.5-7B-Instruct (7B, FP16 / device_map="auto") - Modern open 7B LLM
  5. gotutiyan/gector-deberta-large-5k (435M) - Strongest open GECToR edit-tagger
"""

import gc
import json
import subprocess
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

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

COEDIT_PROMPTS = {
    "<grammar>": "Fix the grammar: {orig}",
    "<clarity>": "Make this text clearer: {orig}",
    "<conciseness>": "Make this text more concise: {orig}",
    "<academic>": "Write this more formally: {orig}",
}

QWEN_SYSTEM = (
    "You are an objective, minimal-edit writing assistant like Grammarly Pro. "
    "Apply ONLY the requested editing mode while preserving the author's original voice, "
    "meaning, and sentence structure as closely as possible. "
    "If the sentence already meets the standard for the requested mode, return it completely unchanged. "
    "Output ONLY the revised sentence with no explanation or quotes."
)

QWEN_MODE_INSTRUCTIONS = {
    "<grammar>": "Fix only objective grammar, spelling, punctuation, and clear collocation errors.",
    "<clarity>": "Improve clarity with minimal edits (fix ambiguous pronouns, buried verbs, or tangled clauses).",
    "<conciseness>": "Remove wordiness and redundancy with minimal edits.",
    "<academic>": "Adjust casual phrasing to formal academic register with minimal edits.",
}


def load_benchmark():
    rows = []
    for line in BENCHMARK_JSONL.strip().splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def free_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_coedit(model_name: str, rows: list, out_path: Path):
    print(f"\n=== Running {model_name} ===", flush=True)
    t0 = time.time()
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    model.eval()
    print(f"Loaded {model_name} in {time.time() - t0:.1f}s", flush=True)

    t_start = time.time()
    with out_path.open("w", encoding="utf-8") as out_f:
        for idx, row in enumerate(rows, start=1):
            prompt = COEDIT_PROMPTS[row["mode"]].format(orig=row["orig"])
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256)
            if torch.cuda.is_available():
                inputs = {k: v.to(model.device) for k, v in inputs.items()}
            with torch.no_grad():
                outputs = model.generate(**inputs, max_new_tokens=96, num_beams=2, early_stopping=True)
            pred = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
            out_f.write(json.dumps({"id": row["id"], "pred": pred}, ensure_ascii=False) + "\n")
            if idx % 20 == 0 or idx == len(rows):
                print(f"  {idx}/{len(rows)} ({time.time() - t_start:.1f}s)", flush=True)

    del model, tokenizer
    free_gpu()
    print(f"Saved {out_path}", flush=True)


def run_qwen(model_name: str, rows: list, out_path: Path):
    print(f"\n=== Running {model_name} ===", flush=True)
    t0 = time.time()
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        device_map="auto",
    )
    model.eval()
    print(f"Loaded {model_name} in {time.time() - t0:.1f}s", flush=True)

    t_start = time.time()
    with out_path.open("w", encoding="utf-8") as out_f:
        for idx, row in enumerate(rows, start=1):
            user_msg = f"{QWEN_MODE_INSTRUCTIONS[row['mode']]}\n\nSentence: {row['orig']}"
            messages = [
                {"role": "system", "content": QWEN_SYSTEM},
                {"role": "user", "content": user_msg},
            ]
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tokenizer(text, return_tensors="pt").to(model.device)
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
            if idx % 20 == 0 or idx == len(rows):
                print(f"  {idx}/{len(rows)} ({time.time() - t_start:.1f}s)", flush=True)

    del model, tokenizer
    free_gpu()
    print(f"Saved {out_path}", flush=True)


def run_gector(rows: list, out_path: Path):
    print("\n=== Running gotutiyan/gector-deberta-large-5k ===", flush=True)
    try:
        repo_dir = Path("/tmp/gector_repo")
        if not repo_dir.exists():
            subprocess.check_call(["git", "clone", "--depth", "1", "https://github.com/gotutiyan/gector.git", str(repo_dir)])
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-e", str(repo_dir)])
        sys.path.insert(0, str(repo_dir / "src"))
        from gector import GECToR, predict, load_verb_dict
    except Exception as exc:
        print(f"Skipping GECToR (install/import failed): {exc}", flush=True)
        return

    try:
        model_id = "gotutiyan/gector-deberta-large-5k"
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = GECToR.from_pretrained(model_id).to(device)
        model.eval()
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        verb_path = repo_dir / "data" / "verb-form-vocab.txt"
        encode, decode = load_verb_dict(str(verb_path))

        srcs = [r["orig"] for r in rows]
        preds = predict(
            model,
            tokenizer,
            srcs,
            encode,
            decode,
            keep_confidence=0.0,
            min_error_prob=0.0,
            n_iteration=5,
            batch_size=16,
        )
        with out_path.open("w", encoding="utf-8") as out_f:
            for row, pred in zip(rows, preds):
                out_f.write(json.dumps({"id": row["id"], "pred": pred.strip()}, ensure_ascii=False) + "\n")

        del model, tokenizer
        free_gpu()
        print(f"Saved {out_path}", flush=True)
    except Exception as exc:
        print(f"GECToR inference failed: {exc}", flush=True)


def main():
    print("CUDA available:", torch.cuda.is_available(), flush=True)
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            print(f"GPU {i}: {props.name} ({props.total_memory / 1e9:.1f} GB)", flush=True)

    rows = load_benchmark()
    print(f"Loaded {len(rows)} benchmark sentences", flush=True)

    for fn, args in [
        (run_coedit, ("grammarly/coedit-large", rows, OUT_DIR / "preds_coedit_large.jsonl")),
        (run_coedit, ("grammarly/coedit-xl", rows, OUT_DIR / "preds_coedit_xl.jsonl")),
        (run_qwen, ("Qwen/Qwen2.5-3B-Instruct", rows, OUT_DIR / "preds_qwen25_3b.jsonl")),
        (run_qwen, ("Qwen/Qwen2.5-7B-Instruct", rows, OUT_DIR / "preds_qwen25_7b.jsonl")),
        (run_gector, (rows, OUT_DIR / "preds_gector_deberta_large.jsonl")),
    ]:
        try:
            fn(*args)
        except Exception as exc:
            print(f"Model run failed ({args[0] if args else fn.__name__}): {exc}", flush=True)
            free_gpu()

    print("\nAll strong baselines finished.", flush=True)


if __name__ == "__main__":
    main()

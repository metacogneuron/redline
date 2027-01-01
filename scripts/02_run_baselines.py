"""
Run compact CPU seq2seq baselines on diagnostic_v1.jsonl and save predictions.

Usage:
  python scripts/02_run_baselines.py --model google/flan-t5-base --style flan_multimode --gold data/diagnostic_v1.jsonl --out eval/preds_flan_t5_base.jsonl
  python scripts/02_run_baselines.py --model vennify/t5-base-grammar-correction --style gec_prefix --gold data/diagnostic_v1.jsonl --out eval/preds_vennify_gec.jsonl
"""

import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


FLAN_PROMPTS = {
    "<grammar>": (
        "Fix only grammar, spelling, and punctuation errors in this sentence. "
        "Keep all other words unchanged. If there are no errors, return the sentence unchanged.\n"
        "Sentence: {orig}"
    ),
    "<clarity>": (
        "Improve the clarity of this sentence with minimal changes. "
        "Keep the original meaning and voice. If it is already clear, return it unchanged.\n"
        "Sentence: {orig}"
    ),
    "<conciseness>": (
        "Make this sentence more concise by removing wordiness or redundancy. "
        "Keep the original meaning. If it is already concise, return it unchanged.\n"
        "Sentence: {orig}"
    ),
    "<academic>": (
        "Adjust this sentence to a formal academic tone with minimal changes. "
        "Keep the original structure and meaning. If it is already academic, return it unchanged.\n"
        "Sentence: {orig}"
    ),
}


def format_input(row: dict, style: str) -> str:
    if style == "flan_multimode":
        return FLAN_PROMPTS[row["mode"]].format(orig=row["orig"])
    if style == "gec_prefix":
        return f"grammar: {row['orig']}"
    raise ValueError(f"Unknown style: {style}")


def main():
    parser = argparse.ArgumentParser(description="Run seq2seq baseline on benchmark.")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--style", choices=["flan_multimode", "gec_prefix"], required=True)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--num-beams", type=int, default=2)
    args = parser.parse_args()

    # Keep CPU thread count modest so the laptop stays responsive.
    torch.set_num_threads(4)

    t0 = time.time()
    print(f"Loading tokenizer and model: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model)
    model.eval()
    print(f"Loaded in {time.time() - t0:.1f}s")

    rows = []
    with args.gold.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    with args.out.open("w", encoding="utf-8") as out_f:
        for idx, row in enumerate(rows, start=1):
            prompt = format_input(row, args.style)
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256)
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=96,
                    num_beams=args.num_beams,
                    early_stopping=True,
                )
            pred = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
            out_f.write(json.dumps({"id": row["id"], "pred": pred}, ensure_ascii=False) + "\n")
            if idx % 15 == 0 or idx == len(rows):
                elapsed = time.time() - t_start
                print(f"  Processed {idx}/{len(rows)} ({elapsed:.1f}s)")

    print(f"Saved predictions to {args.out}")


if __name__ == "__main__":
    main()

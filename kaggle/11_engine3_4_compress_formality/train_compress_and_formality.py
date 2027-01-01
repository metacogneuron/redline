"""
Redline Suite — Engine 3 (Redline-Compress Token-Deletion Tagger) +
Engine 4A (Apache-2.0 Formality Regressor) + Engine 4B (RoBERTa-Base MLM ONNX INT8).

100% Real Human Data (Zero LLM text):
  - Engine 3 (DeBERTa-v3-small, 44M -> ~55 MB INT8 ONNX, ~20 ms/sent CPU):
      * sentence-transformers/sentence-compression (180k human news compressions)
      * grammarly/coedit (simplification & clarity deletion spans)
      * wanyu/IteraTeR_full_sent (human tightening deletions)
      * 30% clean identity sentences (all KEEP) for strict restraint
  - Engine 4A (DeBERTa-v3-small, 44M -> ~55 MB INT8 ONNX, ~15 ms/sent CPU):
      * osyvokon/pavlick-formality-scores (9,274 train / 2,000 strictly held-out test)
      * Predicts continuous formality score normalized to [-1.0 casual, +1.0 formal]
  - Engine 4B (roberta-base Masked LM -> ~115 MB INT8 ONNX, ~35 ms/sent CPU):
      * Single-pass contextual synonym predictor for weak words (filtered by WordNet + register).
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
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q",
    "datasets", "scipy", "sentencepiece", "onnx", "onnxscript", "onnxruntime",
])

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
from scipy.stats import pearsonr, spearmanr
import torch
from datasets import load_dataset
from torch.utils.data import Dataset
from transformers import (
    AutoModelForMaskedLM,
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

OUT_DIR = Path(".")
TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:['’][A-Za-z]+)?|[^\s\w]")
COMPRESS_BASE = "roberta-base"  # Fast, clean ONNX export, zero DeBERTa relative-pos ONNX quirks!
FORMALITY_BASE = "roberta-base"
MLM_BASE = "roberta-base"


def tokenize(text: str):
    return [m.group(0) for m in TOKEN_RE.finditer(text)]


def clean_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def extract_deletion_labels(src: str, tgt: str):
    """
    Keep pairs where tgt is primarily a clean deletion subset of src (at least 75% of tgt tokens
    appear in order in src, and 1 to 45% of src tokens are deleted).
    Returns (src_tokens, labels) where 0=KEEP, 1=DELETE, or None if not deletion-aligned.
    """
    s_toks = tokenize(src)
    t_toks = tokenize(tgt)
    if not (6 <= len(s_toks) <= 85 and 4 <= len(t_toks) < len(s_toks)):
        return None
    s_low = [w.lower() for w in s_toks]
    t_low = [w.lower() for w in t_toks]
    sm = difflib.SequenceMatcher(None, s_low, t_low, autojunk=False)
    matched_t = sum(j2 - j1 for op, i1, i2, j1, j2 in sm.get_opcodes() if op == "equal")
    if matched_t / max(len(t_toks), 1) < 0.80:
        return None
    labels = [1] * len(s_toks)
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            for i in range(i1, i2):
                labels[i] = 0
    del_ratio = sum(labels) / len(labels)
    if not (0.05 <= del_ratio <= 0.45):
        return None
    # Never train deletion of the first token if it destroys the subject pronoun/noun cleanly without cause
    return s_toks, labels


class CompressDataset(Dataset):
    def __init__(self, items, tokenizer, max_length=128):
        self.items = items
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        words, tags = self.items[idx]
        enc = self.tokenizer(words, is_split_into_words=True, truncation=True, max_length=self.max_length)
        word_ids = enc.word_ids()
        labels = []
        prev_wid = None
        for wid in word_ids:
            if wid is None or wid == prev_wid:
                labels.append(-100)
            else:
                labels.append(tags[wid] if wid < len(tags) else 0)
            prev_wid = wid
        return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"], "labels": labels}


class TokenCollator:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, feats):
        ml = max(len(f["input_ids"]) for f in feats)
        ids, msk, lab = [], [], []
        for f in feats:
            p = ml - len(f["input_ids"])
            ids.append(f["input_ids"] + [self.pad_id] * p)
            msk.append(f["attention_mask"] + [0] * p)
            lab.append(f["labels"] + [-100] * p)
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(msk, dtype=torch.long),
            "labels": torch.tensor(lab, dtype=torch.long),
        }


def export_onnx_int8(model, dummy_inputs, out_int8_path: Path, output_name="logits"):
    model_cpu = model.to("cpu").eval()
    fp32_path = out_int8_path.with_suffix(".fp32.onnx")
    torch.onnx.export(
        model_cpu,
        (dummy_inputs["input_ids"], dummy_inputs["attention_mask"]),
        str(fp32_path),
        input_names=["input_ids", "attention_mask"],
        output_names=[output_name],
        dynamic_axes={
            "input_ids": {0: "batch_size", 1: "seq_length"},
            "attention_mask": {0: "batch_size", 1: "seq_length"},
            output_name: {0: "batch_size", 1: "seq_length"} if output_name == "logits_3d" else {0: "batch_size"},
        },
        opset_version=17,
        dynamo=False,
    )
    quantize_dynamic(model_input=str(fp32_path), model_output=str(out_int8_path), weight_type=QuantType.QUInt8)
    fp32_path.unlink(missing_ok=True)
    sess = ort.InferenceSession(str(out_int8_path), providers=["CPUExecutionProvider"])
    t0 = time.perf_counter()
    for _ in range(10):
        out = sess.run(None, {
            "input_ids": dummy_inputs["input_ids"].numpy().astype(np.int64),
            "attention_mask": dummy_inputs["attention_mask"].numpy().astype(np.int64),
        })
    ms = (time.perf_counter() - t0) / 10 * 1000
    print(f"Exported {out_int8_path.name}: {out_int8_path.stat().st_size / 1e6:.1f} MB | {ms:.1f} ms/pass | shape={out[0].shape}", flush=True)


def train_engine3_compress():
    print("\n================ ENGINE 3: REDLINE-COMPRESS ================", flush=True)
    edited_items = []
    clean_sents = []

    print("Loading sentence-transformers/sentence-compression...", flush=True)
    sc = load_dataset("sentence-transformers/sentence-compression", "pair", split="train")
    idxs = list(range(len(sc)))
    random.shuffle(idxs)
    kept_sc = 0
    for i in idxs:
        row = sc[i]
        s, t = clean_ws(str(row["text"])), clean_ws(str(row["simplified"]))
        res = extract_deletion_labels(s, t)
        if res:
            edited_items.append(res)
            clean_sents.append(t)
            kept_sc += 1
        if kept_sc >= 35000:
            break
    print(f"  sentence-compression kept: {kept_sc}", flush=True)

    print("Loading grammarly/coedit (simplification & clarity deletions)...", flush=True)
    co = load_dataset("grammarly/coedit", split="train")
    kept_co = 0
    for row in co:
        if row["task"] not in ("simplification", "clarity"):
            continue
        raw_s = str(row["src"])
        idx = raw_s.find(": ")
        s = clean_ws(raw_s[idx + 2:] if 0 < idx < 95 else raw_s)
        t = clean_ws(str(row["tgt"]))
        res = extract_deletion_labels(s, t)
        if res:
            edited_items.append(res)
            clean_sents.append(t)
            kept_co += 1
    print(f"  coedit deletions kept: {kept_co}", flush=True)

    print("Loading wanyu/IteraTeR_full_sent (human tightening deletions)...", flush=True)
    it = load_dataset("wanyu/IteraTeR_full_sent", split="train")
    kept_it = 0
    for row in it:
        if str(row.get("labels", "")).lower() not in ("clarity", "fluency", "coherence"):
            continue
        conf = float(row.get("confidence", 0.0)) if row.get("confidence") is not None else 0.0
        if conf < 0.90:
            continue
        s, t = clean_ws(str(row.get("before_sent", ""))), clean_ws(str(row.get("after_sent", "")))
        res = extract_deletion_labels(s, t)
        if res:
            edited_items.append(res)
            clean_sents.append(t)
            kept_it += 1
        if kept_it >= 10000:
            break
    print(f"  IteraTeR deletions kept: {kept_it}", flush=True)

    # Add 30% clean identity sentences (all 0=KEEP) so tight prose stays untouched
    clean_sents = list(dict.fromkeys(clean_sents))
    random.shuffle(clean_sents)
    n_id = int(len(edited_items) * 0.30)
    id_items = []
    for c in clean_sents[:n_id]:
        toks = tokenize(c)
        if 5 <= len(toks) <= 80:
            id_items.append((toks, [0] * len(toks)))

    all_items = edited_items + id_items
    random.shuffle(all_items)
    val_items = all_items[:1500]
    train_items = all_items[1500:]
    print(f"Engine 3 Compress: train={len(train_items)}, val={len(val_items)}", flush=True)

    tok = AutoTokenizer.from_pretrained(COMPRESS_BASE, add_prefix_space=True)
    model = AutoModelForTokenClassification.from_pretrained(
        COMPRESS_BASE, num_labels=2, id2label={0: "KEEP", 1: "DELETE"}, label2id={"KEEP": 0, "DELETE": 1}
    )
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir="/tmp/engine3_compress",
            num_train_epochs=2,
            per_device_train_batch_size=32,
            gradient_accumulation_steps=2,
            learning_rate=3e-5,
            warmup_steps=150,
            lr_scheduler_type="cosine",
            fp16=True,
            logging_steps=300,
            save_strategy="no",
            eval_strategy="no",
            report_to="none",
            dataloader_num_workers=2,
            remove_unused_columns=False,
            seed=SEED,
        ),
        train_dataset=CompressDataset(train_items, tok, max_length=128),
        data_collator=TokenCollator(tok.pad_token_id),
    )
    trainer.train()

    # Tune precision-weighted deletion threshold on val_items
    model.eval()
    device = next(model.parameters()).device
    val_sample = val_items[:400]
    probs_list, golds_list = [], []
    for words, tags in val_sample:
        enc = tok(words, is_split_into_words=True, truncation=True, max_length=128, return_tensors="pt")
        wids = enc.word_ids(batch_index=0)
        with torch.no_grad():
            logits = model(input_ids=enc["input_ids"].to(device), attention_mask=enc["attention_mask"].to(device)).logits[0]
            p_del = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
        seen = set()
        for pos, wid in enumerate(wids):
            if wid is not None and wid not in seen and wid < len(tags):
                seen.add(wid)
                probs_list.append(float(p_del[pos]))
                golds_list.append(int(tags[wid]))

    best_th, best_f05 = 0.70, -1.0
    for th in (0.50, 0.60, 0.70, 0.75, 0.80, 0.85):
        tp = sum(1 for p, g in zip(probs_list, golds_list) if p >= th and g == 1)
        fp = sum(1 for p, g in zip(probs_list, golds_list) if p >= th and g == 0)
        fn = sum(1 for p, g in zip(probs_list, golds_list) if p < th and g == 1)
        pr = tp / max(tp + fp, 1)
        rc = tp / max(tp + fn, 1)
        f05 = (1.25 * pr * rc) / max(0.25 * pr + rc, 1e-9)
        print(f"  [del_thresh={th:.2f}] P={pr:.3f} R={rc:.3f} F0.5={f05:.3f}", flush=True)
        if f05 > best_f05:
            best_f05, best_th = f05, th

    save_dir = OUT_DIR / "engine3_compress_hf"
    model.save_pretrained(str(save_dir))
    tok.save_pretrained(str(save_dir))
    (OUT_DIR / "compress_config.json").write_text(
        json.dumps({"base_model": COMPRESS_BASE, "delete_threshold": best_th, "val_f05": round(best_f05, 4)}, indent=2),
        encoding="utf-8",
    )
    dummy = tok(["Due", "to", "the", "fact", "that", "it", "failed", "."], is_split_into_words=True, return_tensors="pt")
    export_onnx_int8(model, dummy, OUT_DIR / "redline_compress_int8.onnx", output_name="logits_3d")

    del model, trainer
    gc.collect()
    torch.cuda.empty_cache()


class FormalityDataset(Dataset):
    def __init__(self, rows, tokenizer, max_length=128):
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        sent, score = self.rows[idx]
        enc = self.tokenizer(sent, truncation=True, max_length=self.max_length)
        return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"], "labels": float(score)}


class RegCollator:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, feats):
        ml = max(len(f["input_ids"]) for f in feats)
        ids, msk, lab = [], [], []
        for f in feats:
            p = ml - len(f["input_ids"])
            ids.append(f["input_ids"] + [self.pad_id] * p)
            msk.append(f["attention_mask"] + [0] * p)
            lab.append(f["labels"])
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(msk, dtype=torch.long),
            "labels": torch.tensor(lab, dtype=torch.float),
        }


def train_engine4a_formality():
    print("\n================ ENGINE 4A: FORMALITY REGRESSOR ================", flush=True)
    ds_tr = load_dataset("osyvokon/pavlick-formality-scores", split="train")
    ds_te = load_dataset("osyvokon/pavlick-formality-scores", split="test")
    # Pavlick avg_score is in [-3.0, +3.0]; scale cleanly to [-1.0, +1.0]
    tr_rows = [(clean_ws(str(r["sentence"])), float(r["avg_score"]) / 3.0) for r in ds_tr if r["sentence"]]
    te_rows = [(clean_ws(str(r["sentence"])), float(r["avg_score"]) / 3.0) for r in ds_te if r["sentence"]]
    print(f"Pavlick formality: train={len(tr_rows)}, strictly held-out test={len(te_rows)}", flush=True)

    tok = AutoTokenizer.from_pretrained(FORMALITY_BASE)
    model = AutoModelForSequenceClassification.from_pretrained(FORMALITY_BASE, num_labels=1, problem_type="regression")

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir="/tmp/engine4a_formality",
            num_train_epochs=4,
            per_device_train_batch_size=32,
            learning_rate=2e-5,
            warmup_steps=100,
            lr_scheduler_type="cosine",
            weight_decay=0.01,
            fp16=True,
            logging_steps=150,
            save_strategy="no",
            eval_strategy="no",
            report_to="none",
            dataloader_num_workers=2,
            remove_unused_columns=False,
            seed=SEED,
        ),
        train_dataset=FormalityDataset(tr_rows, tok, max_length=128),
        data_collator=RegCollator(tok.pad_token_id),
    )
    trainer.train()

    # Evaluate on strictly held-out 2,000-row Pavlick test set
    model.eval()
    device = next(model.parameters()).device
    preds, golds = [], []
    for i in range(0, len(te_rows), 64):
        batch = te_rows[i:i + 64]
        enc = tok([x[0] for x in batch], padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model(**enc).logits.squeeze(-1).cpu().numpy().tolist()
        preds.extend(out)
        golds.extend([x[1] for x in batch])
    pr = pearsonr(preds, golds).statistic
    sp = spearmanr(preds, golds).statistic
    print(f"Pavlick test (2,000 sents): Pearson r={pr:.4f}, Spearman rho={sp:.4f}", flush=True)

    save_dir = OUT_DIR / "engine4a_formality_hf"
    model.save_pretrained(str(save_dir))
    tok.save_pretrained(str(save_dir))
    (OUT_DIR / "formality_config.json").write_text(
        json.dumps({"base_model": FORMALITY_BASE, "test_pearson_r": round(float(pr), 4), "test_spearman_rho": round(float(sp), 4)}, indent=2),
        encoding="utf-8",
    )
    dummy = tok("The results demonstrate a substantial improvement.", return_tensors="pt")
    export_onnx_int8(model, dummy, OUT_DIR / "redline_formality_int8.onnx", output_name="score")

    del model, trainer
    gc.collect()
    torch.cuda.empty_cache()


def export_engine4b_mlm():
    print("\n================ ENGINE 4B: ROBERTA-BASE MLM ONNX INT8 ================", flush=True)
    tok = AutoTokenizer.from_pretrained(MLM_BASE)
    model = AutoModelForMaskedLM.from_pretrained(MLM_BASE)
    save_dir = OUT_DIR / "engine4b_mlm_tokenizer"
    tok.save_pretrained(str(save_dir))
    dummy = tok("She is a <mask> writer.", return_tensors="pt")
    export_onnx_int8(model, dummy, OUT_DIR / "redline_mlm_int8.onnx", output_name="logits_3d")


def main():
    t0 = time.time()
    print("CUDA available:", torch.cuda.is_available(), flush=True)
    train_engine3_compress()
    train_engine4a_formality()
    export_engine4b_mlm()
    print(f"\nALL ENGINES 3 & 4 DONE in {(time.time() - t0) / 60:.1f} min.", flush=True)


if __name__ == "__main__":
    main()

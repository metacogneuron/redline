"""
Redline Suite — Engine 2: Redline-GECToR (Non-Autoregressive RoBERTa-Base Sequence Tagger).

Trains a standard Hugging Face RobertaForTokenClassification (~125M params -> ~115 MB INT8 ONNX)
for always-on, ~35-50 ms/sentence CPU grammar correction with zero paraphrasing.

100% Non-LLM Data Curriculum:
  Stage A (Broad Grammar Pre-adaptation, 1 epoch):
    - 512duncanl/c4_200m_cleaned_365k (up to 180k pairs + 15% clean identity)
  Stage B (High-Precision Human Fine-Tuning, 3 epochs):
    - 512duncanl/wi_locness_detokenized (Cambridge human essays, ~38k)
    - grammarly/coedit (task == 'gec', ~19.8k)
    - jhu-clsp/jfleg (validation split ONLY; test split strictly held out!)
    - wanyu/IteraTeR_human_sent + high-conf wanyu/IteraTeR_full_sent (fluency)
    - 25% clean human identity pairs

Outputs:
  - redline_gector_roberta_int8.onnx (~115 MB CPU-ready INT8 ONNX model)
  - redline_gector_hf/ (PyTorch weights + tokenizer + tag_vocab.json + gector_config.json)
  - preds_gector_diag_v1.jsonl, preds_gector_heldout_v2.jsonl, preds_gector_jfleg_test.jsonl
"""

from collections import Counter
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
    "datasets", "lemminflect", "onnx", "onnxscript", "onnxruntime",
])

import lemminflect
import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
import torch
from datasets import load_dataset
from torch.utils.data import Dataset
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

BASE_MODEL = "roberta-base"
OUT_DIR = Path(".")

START_TOKEN = "$START"
KEEP_TAG = "$KEEP"
DELETE_TAG = "$DELETE"
TRANSFORM_TAGS = [
    "$TRANSFORM_CASE_CAPITAL",
    "$TRANSFORM_CASE_LOWER",
    "$TRANSFORM_CASE_UPPER",
    "$TRANSFORM_NOUN_PLURAL",
    "$TRANSFORM_NOUN_SINGULAR",
    "$TRANSFORM_VERB_VB",
    "$TRANSFORM_VERB_VBZ",
    "$TRANSFORM_VERB_VBD",
    "$TRANSFORM_VERB_VBG",
    "$TRANSFORM_VERB_VBN",
    "$TRANSFORM_VERB_VBP",
]

TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:['’][A-Za-z]+)?|[^\s\w]")
NO_SPACE_BEFORE = set(",.;:!?)]}%'\"")
NO_SPACE_AFTER = set("([{$")
MARKUP_RE = re.compile(r"\\[a-zA-Z]+|\$|@@|\[\[|\]\]|\{\{|\}\}|http://|https://|<[^>]+>")

DIAG_GRAMMAR_JSONL = r"""{"id": "g001", "orig": "The list of required documents are on the desk.", "refs": ["The list of required documents is on the desk."], "is_identity": false}
{"id": "g002", "orig": "Each of the participants have submitted a report.", "refs": ["Each of the participants has submitted a report."], "is_identity": false}
{"id": "g003", "orig": "Yesterday we discuss the budget for the next quarter.", "refs": ["Yesterday we discussed the budget for the next quarter."], "is_identity": false}
{"id": "g004", "orig": "She has went to the clinic twice this week.", "refs": ["She has gone to the clinic twice this week."], "is_identity": false}
{"id": "g005", "orig": "The team is interested on testing the new protocol.", "refs": ["The team is interested in testing the new protocol."], "is_identity": false}
{"id": "g006", "orig": "We arrived to the airport two hours early.", "refs": ["We arrived at the airport two hours early."], "is_identity": false}
{"id": "g007", "orig": "He bought new laptop before the semester started.", "refs": ["He bought a new laptop before the semester started."], "is_identity": false}
{"id": "g008", "orig": "She gave me an useful advice about the interview.", "refs": ["She gave me useful advice about the interview."], "is_identity": false}
{"id": "g009", "orig": "Their is a clear difference between the two graphs.", "refs": ["There is a clear difference between the two graphs."], "is_identity": false}
{"id": "g010", "orig": "The committee will recieve the final draft tomorrow.", "refs": ["The committee will receive the final draft tomorrow."], "is_identity": false}
{"id": "g011", "orig": "We need to make a research on this phenomenon.", "refs": ["We need to conduct research on this phenomenon.", "We need to do research on this phenomenon."], "is_identity": false}
{"id": "g012", "orig": "The experiment succeeded, however the sample size was small.", "refs": ["The experiment succeeded; however, the sample size was small.", "The experiment succeeded. However, the sample size was small."], "is_identity": false}
{"id": "g013", "orig": "The data show a steady decline in latency across all five runs.", "refs": ["The data show a steady decline in latency across all five runs."], "is_identity": true}
{"id": "g014", "orig": "Neither the server nor the backup drive failed during the outage.", "refs": ["Neither the server nor the backup drive failed during the outage."], "is_identity": true}
{"id": "g015", "orig": "If the threshold rises too high, the filter drops valid edits.", "refs": ["If the threshold rises too high, the filter drops valid edits."], "is_identity": true}"""

HELDOUT_GRAMMAR_JSONL = r"""{"id": "hg001", "orig": "The collection of sensor readings were corrupted during transit.", "refs": ["The collection of sensor readings was corrupted during transit."], "is_identity": false}
{"id": "hg002", "orig": "The results depend of the initial learning rate.", "refs": ["The results depend on the initial learning rate."], "is_identity": false}
{"id": "hg003", "orig": "We trained encoder model on three public datasets.", "refs": ["We trained an encoder model on three public datasets.", "We trained the encoder model on three public datasets."], "is_identity": false}
{"id": "hg004", "orig": "Last month the lab releases a new benchmark suite.", "refs": ["Last month the lab released a new benchmark suite."], "is_identity": false}
{"id": "hg005", "orig": "The new scheduler prevents memory leaks in seperate threads.", "refs": ["The new scheduler prevents memory leaks in separate threads."], "is_identity": false}
{"id": "hg006", "orig": "Several researcher noted the same anomaly in their logs.", "refs": ["Several researchers noted the same anomaly in their logs."], "is_identity": false}
{"id": "hg007", "orig": "The script avoids to load the entire archive into memory.", "refs": ["The script avoids loading the entire archive into memory."], "is_identity": false}
{"id": "hg008", "orig": "The study reached to a clear conclusion about latency.", "refs": ["The study reached a clear conclusion about latency."], "is_identity": false}
{"id": "hg009", "orig": "Neither checkpoint exceeded the 4 GB memory ceiling during testing.", "refs": ["Neither checkpoint exceeded the 4 GB memory ceiling during testing."], "is_identity": true}
{"id": "hg010", "orig": "Because the cache was warm, the second query finished in 12 milliseconds.", "refs": ["Because the cache was warm, the second query finished in 12 milliseconds."], "is_identity": true}"""


def tokenize(text: str):
    return [m.group(0) for m in TOKEN_RE.finditer(text)]


def detokenize(tokens):
    if not tokens:
        return ""
    out = []
    for i, tok in enumerate(tokens):
        if i == 0:
            out.append(tok)
            continue
        prev = tokens[i - 1]
        if tok in NO_SPACE_BEFORE or prev in NO_SPACE_AFTER:
            out.append(tok)
        elif tok.startswith("'") or tok.startswith("’"):
            out.append(tok)
        elif tok == "-" and prev.isalnum():
            out.append(tok)
        elif prev == "-":
            out.append(tok)
        else:
            out.append(" " + tok)
    return "".join(out)


def _match_case(src: str, repl: str) -> str:
    if not src or not repl:
        return repl
    if src.isupper() and len(src) > 1:
        return repl.upper()
    if src[0].isupper():
        return repl[0].upper() + repl[1:]
    return repl


def apply_transform(word: str, tag: str) -> str:
    if tag == "$TRANSFORM_CASE_CAPITAL":
        return word[0].upper() + word[1:] if word else word
    if tag == "$TRANSFORM_CASE_LOWER":
        return word.lower()
    if tag == "$TRANSFORM_CASE_UPPER":
        return word.upper()
    if tag == "$TRANSFORM_NOUN_PLURAL":
        lemmas = lemminflect.getLemma(word.lower(), upos="NOUN")
        lemma = lemmas[0] if lemmas else word.lower()
        infl = lemminflect.getInflection(lemma, tag="NNS")
        return _match_case(word, infl[0]) if infl else word
    if tag == "$TRANSFORM_NOUN_SINGULAR":
        lemmas = lemminflect.getLemma(word.lower(), upos="NOUN")
        lemma = lemmas[0] if lemmas else word.lower()
        infl = lemminflect.getInflection(lemma, tag="NN")
        return _match_case(word, infl[0]) if infl else word
    if tag.startswith("$TRANSFORM_VERB_"):
        vtag = tag.split("_")[-1]
        lemmas = lemminflect.getLemma(word.lower(), upos="VERB")
        lemma = lemmas[0] if lemmas else word.lower()
        infl = lemminflect.getInflection(lemma, tag=vtag)
        return _match_case(word, infl[0]) if infl else word
    return word


def detect_transform(src: str, tgt: str):
    if not src or not tgt or src == tgt:
        return None
    if src.lower() == tgt.lower():
        if tgt == src[0].upper() + src[1:]:
            return "$TRANSFORM_CASE_CAPITAL"
        if tgt == src.lower():
            return "$TRANSFORM_CASE_LOWER"
        if tgt == src.upper():
            return "$TRANSFORM_CASE_UPPER"
    if not (src.isalpha() and tgt.isalpha()):
        return None
    for tag in (
        "$TRANSFORM_NOUN_PLURAL",
        "$TRANSFORM_NOUN_SINGULAR",
        "$TRANSFORM_VERB_VBZ",
        "$TRANSFORM_VERB_VBD",
        "$TRANSFORM_VERB_VBN",
        "$TRANSFORM_VERB_VBG",
        "$TRANSFORM_VERB_VB",
        "$TRANSFORM_VERB_VBP",
    ):
        if apply_transform(src, tag) == tgt:
            return tag
    return None


def align_pair_to_tags(src_tokens, tgt_tokens):
    words = [START_TOKEN] + src_tokens
    tags = [KEEP_TAG] * len(words)
    sm = difflib.SequenceMatcher(None, src_tokens, tgt_tokens, autojunk=False)
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            continue
        elif op == "delete":
            for i in range(i1, i2):
                tags[i + 1] = DELETE_TAG
        elif op == "insert":
            ins_tok = tgt_tokens[j1]
            if tags[i1] == KEEP_TAG:
                tags[i1] = f"$APPEND_{ins_tok}"
        elif op == "replace":
            s_len = i2 - i1
            t_len = j2 - j1
            if s_len == t_len:
                for k in range(s_len):
                    tr = detect_transform(src_tokens[i1 + k], tgt_tokens[j1 + k])
                    tags[i1 + k + 1] = tr if tr else f"$REPLACE_{tgt_tokens[j1 + k]}"
            elif s_len > t_len:
                matched_right = False
                if t_len == 1 and s_len == 2:
                    tr_r = detect_transform(src_tokens[i2 - 1], tgt_tokens[j1])
                    if tr_r:
                        tags[i1 + 1] = DELETE_TAG
                        tags[i2] = tr_r
                        matched_right = True
                if not matched_right:
                    for k in range(t_len):
                        tr = detect_transform(src_tokens[i1 + k], tgt_tokens[j1 + k])
                        tags[i1 + k + 1] = tr if tr else f"$REPLACE_{tgt_tokens[j1 + k]}"
                    for k in range(t_len, s_len):
                        tags[i1 + k + 1] = DELETE_TAG
            else:
                for k in range(s_len):
                    tr = detect_transform(src_tokens[i1 + k], tgt_tokens[j1 + k])
                    tags[i1 + k + 1] = tr if tr else f"$REPLACE_{tgt_tokens[j1 + k]}"
    return words, tags


def apply_tags(src_tokens, tags):
    out = []
    start_tag = tags[0] if tags else KEEP_TAG
    if start_tag.startswith("$APPEND_"):
        out.append(start_tag[len("$APPEND_"):])
    for i, tok in enumerate(src_tokens):
        tag = tags[i + 1] if (i + 1) < len(tags) else KEEP_TAG
        if tag == KEEP_TAG:
            out.append(tok)
        elif tag == DELETE_TAG:
            continue
        elif tag.startswith("$REPLACE_"):
            out.append(tag[len("$REPLACE_"):])
        elif tag.startswith("$APPEND_"):
            out.append(tok)
            out.append(tag[len("$APPEND_"):])
        elif tag.startswith("$TRANSFORM_"):
            out.append(apply_transform(tok, tag))
        else:
            out.append(tok)
    return out


def strip_coedit_prefix(src: str) -> str:
    idx = src.find(": ")
    return src[idx + 2:].strip() if 0 < idx < 95 else src.strip()


def clean_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def is_valid_gec_pair(src: str, tgt: str, max_ratio: float = 0.35):
    if not src or not tgt or "\n" in src or "\n" in tgt:
        return False
    if MARKUP_RE.search(src) or MARKUP_RE.search(tgt):
        return False
    s_toks = tokenize(src)
    t_toks = tokenize(tgt)
    if not (4 <= len(s_toks) <= 80 and 4 <= len(t_toks) <= 85):
        return False
    if src == tgt:
        return True
    sm = difflib.SequenceMatcher(None, s_toks, t_toks)
    changed = sum(max(i2 - i1, j2 - j1) for op, i1, i2, j1, j2 in sm.get_opcodes() if op != "equal")
    return (changed / max(len(s_toks), 1)) <= max_ratio


def load_corpora():
    stage_a = []
    stage_b = []
    clean_pool = []

    print("1) Loading Stage A: 512duncanl/c4_200m_cleaned_365k...", flush=True)
    c4 = load_dataset("512duncanl/c4_200m_cleaned_365k", split="train")
    c4_indices = list(range(len(c4)))
    random.shuffle(c4_indices)
    for idx in c4_indices:
        row = c4[idx]
        s = clean_ws(str(row["input"]))
        t = clean_ws(str(row["output"]))
        if s != t and is_valid_gec_pair(s, t, max_ratio=0.35):
            stage_a.append((s, t))
            if len(clean_pool) < 40000:
                clean_pool.append(t)
        if len(stage_a) >= 160000:
            break
    # Add 15% clean identity pairs to Stage A
    n_id_a = int(len(stage_a) * 0.15)
    for c in random.sample(clean_pool, min(n_id_a, len(clean_pool))):
        stage_a.append((c, c))
    random.shuffle(stage_a)
    print(f"   Stage A total: {len(stage_a)}", flush=True)

    print("2) Loading Stage B (100% Human): wi_locness + coedit gec + jfleg val + IteraTeR fluency...", flush=True)
    human_clean = []

    wi = load_dataset("512duncanl/wi_locness_detokenized", split="train")
    wi_ed, wi_id = 0, 0
    for row in wi:
        s = clean_ws(str(row["input"]))
        t = clean_ws(str(row["output"]))
        if is_valid_gec_pair(s, t, max_ratio=0.40):
            if s != t:
                stage_b.append((s, t))
                human_clean.append(t)
                wi_ed += 1
            else:
                human_clean.append(t)
                wi_id += 1
    print(f"   wi_locness: edited={wi_ed}, clean_id={wi_id}", flush=True)

    coedit = load_dataset("grammarly/coedit", split="train")
    co_ed = 0
    for row in coedit:
        if row["task"] != "gec":
            continue
        s = clean_ws(strip_coedit_prefix(str(row["src"])))
        t = clean_ws(str(row["tgt"]))
        if s != t and is_valid_gec_pair(s, t, max_ratio=0.40):
            stage_b.append((s, t))
            human_clean.append(t)
            co_ed += 1
    print(f"   coedit gec: edited={co_ed}", flush=True)

    jfleg_val = load_dataset("jhu-clsp/jfleg", split="validation")
    jf_ed = 0
    for row in jfleg_val:
        s = clean_ws(str(row["sentence"]))
        for ref in row["corrections"]:
            t = clean_ws(str(ref))
            if s != t and is_valid_gec_pair(s, t, max_ratio=0.45):
                stage_b.append((s, t))
                human_clean.append(t)
                jf_ed += 1
    print(f"   jfleg validation (train only, test strictly held out): edited={jf_ed}", flush=True)

    for ds_name, min_conf, cap in (("wanyu/IteraTeR_human_sent", 0.0, 2000), ("wanyu/IteraTeR_full_sent", 0.92, 10000)):
        try:
            ds = load_dataset(ds_name, split="train")
            kept = 0
            for row in ds:
                if str(row.get("labels", "")).lower() != "fluency":
                    continue
                conf = float(row.get("confidence", 1.0)) if row.get("confidence") is not None else 1.0
                if conf < min_conf:
                    continue
                s = clean_ws(str(row.get("before_sent", "")))
                t = clean_ws(str(row.get("after_sent", "")))
                if s != t and is_valid_gec_pair(s, t, max_ratio=0.35):
                    stage_b.append((s, t))
                    human_clean.append(t)
                    kept += 1
                if kept >= cap:
                    break
            print(f"   {ds_name} fluency: edited={kept}", flush=True)
        except Exception as e:
            print(f"   Warning: {ds_name} skipped ({e})", flush=True)

    human_clean = list(dict.fromkeys(human_clean))
    random.shuffle(human_clean)
    n_id_b = int(len(stage_b) * 0.28)
    for c in human_clean[:n_id_b]:
        stage_b.append((c, c))
    random.shuffle(stage_b)
    val_b = stage_b[:2000]
    train_b = stage_b[2000:]
    print(f"   Stage B train={len(train_b)}, val={len(val_b)}", flush=True)
    return stage_a, train_b, val_b


def build_tag_vocab(pairs_sample, max_replace=3000, max_append=1200):
    print("Building GECToR tag vocabulary...", flush=True)
    repl_counts = Counter()
    app_counts = Counter()
    for s, t in pairs_sample:
        if s == t:
            continue
        _, tags = align_pair_to_tags(tokenize(s), tokenize(t))
        for tag in tags:
            if tag.startswith("$REPLACE_"):
                repl_counts[tag] += 1
            elif tag.startswith("$APPEND_"):
                app_counts[tag] += 1

    vocab = [KEEP_TAG, DELETE_TAG] + list(TRANSFORM_TAGS)
    for tag, _ in repl_counts.most_common(max_replace):
        if tag not in vocab:
            vocab.append(tag)
    for tag, _ in app_counts.most_common(max_append):
        if tag not in vocab:
            vocab.append(tag)
    tag2id = {t: i for i, t in enumerate(vocab)}
    print(f"Vocab size: {len(vocab)} (replace={len(repl_counts)}, append={len(app_counts)})", flush=True)
    return vocab, tag2id


class GectorDataset(Dataset):
    def __init__(self, pairs, tokenizer, tag2id, max_length=128):
        self.pairs = pairs
        self.tokenizer = tokenizer
        self.tag2id = tag2id
        self.max_length = max_length

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        src, tgt = self.pairs[idx]
        s_toks = tokenize(src)
        if src == tgt:
            words = [START_TOKEN] + s_toks
            tags = [KEEP_TAG] * len(words)
        else:
            words, tags = align_pair_to_tags(s_toks, tokenize(tgt))

        enc = self.tokenizer(
            words,
            is_split_into_words=True,
            truncation=True,
            max_length=self.max_length,
        )
        word_ids = enc.word_ids()
        labels = []
        prev_wid = None
        for wid in word_ids:
            if wid is None or wid == prev_wid:
                labels.append(-100)
            else:
                tag = tags[wid] if wid < len(tags) else KEEP_TAG
                # CRITICAL: OOV rare edits map to -100 (ignore), never to $KEEP!
                labels.append(self.tag2id.get(tag, -100))
            prev_wid = wid
        return {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "labels": labels,
        }


class DynamicTokenCollator:
    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, features):
        max_len = max(len(f["input_ids"]) for f in features)
        ids, mask, labs = [], [], []
        for f in features:
            p = max_len - len(f["input_ids"])
            ids.append(f["input_ids"] + [self.pad_id] * p)
            mask.append(f["attention_mask"] + [0] * p)
            labs.append(f["labels"] + [-100] * p)
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(mask, dtype=torch.long),
            "labels": torch.tensor(labs, dtype=torch.long),
        }


def predict_sentence_torch(model, tokenizer, id2tag, text: str, keep_bias: float = 0.0, max_iters: int = 3):
    cur_tokens = tokenize(text)
    if not cur_tokens:
        return text
    device = next(model.parameters()).device
    for _ in range(max_iters):
        words = [START_TOKEN] + cur_tokens
        enc = tokenizer(words, is_split_into_words=True, truncation=True, max_length=160, return_tensors="pt")
        word_ids = enc.word_ids(batch_index=0)
        with torch.no_grad():
            logits = model(
                input_ids=enc["input_ids"].to(device),
                attention_mask=enc["attention_mask"].to(device),
            ).logits[0]  # (seq_len, num_labels)
        if keep_bias != 0.0:
            logits[:, 0] += keep_bias
        pred_ids = logits.argmax(dim=-1).cpu().tolist()

        word_tags = [KEEP_TAG] * len(words)
        seen = set()
        for pos, wid in enumerate(word_ids):
            if wid is not None and wid not in seen and wid < len(words):
                seen.add(wid)
                word_tags[wid] = id2tag[pred_ids[pos]]

        if all(t == KEEP_TAG for t in word_tags):
            break
        new_tokens = apply_tags(cur_tokens, word_tags)
        if new_tokens == cur_tokens:
            break
        cur_tokens = new_tokens
    return detokenize(cur_tokens)


def tune_keep_bias(model, tokenizer, id2tag, val_pairs):
    """Find the keep_bias that maximizes token-level F0.5 on validation set."""
    model.eval()
    sample = val_pairs[:400]
    best_bias, best_f05 = 0.0, -1.0
    for bias in (0.0, 0.4, 0.8, 1.2, 1.6, 2.0):
        tp = fp = fn = 0
        id_ok = id_tot = 0
        for s, t in sample:
            pred = predict_sentence_torch(model, tokenizer, id2tag, s, keep_bias=bias, max_iters=2)
            if s == t:
                id_tot += 1
                if pred == s:
                    id_ok += 1
            s_toks, t_toks, p_toks = tokenize(s), tokenize(t), tokenize(pred)
            gold_ops = {(op, i1, i2, tuple(t_toks[j1:j2])) for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, s_toks, t_toks).get_opcodes() if op != "equal"}
            pred_ops = {(op, i1, i2, tuple(p_toks[j1:j2])) for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, s_toks, p_toks).get_opcodes() if op != "equal"}
            tp += len(gold_ops & pred_ops)
            fp += len(pred_ops - gold_ops)
            fn += len(gold_ops - pred_ops)
        p = tp / max(tp + fp, 1)
        r = tp / max(tp + fn, 1)
        f05 = (1.25 * p * r) / max(0.25 * p + r, 1e-9)
        print(f"  [keep_bias={bias:.1f}] P={p:.3f} R={r:.3f} F0.5={f05:.3f} ID={id_ok}/{id_tot}", flush=True)
        if f05 > best_f05:
            best_f05 = f05
            best_bias = bias
    print(f"Selected optimal keep_bias={best_bias:.1f} (val F0.5={best_f05:.3f})", flush=True)
    return best_bias


def eval_jsonl_bench(model, tokenizer, id2tag, rows, out_path: Path, keep_bias: float, name: str):
    model.eval()
    t0 = time.time()
    exact = 0
    id_ok = id_tot = 0
    with out_path.open("w", encoding="utf-8") as f:
        for r in rows:
            pred = predict_sentence_torch(model, tokenizer, id2tag, r["orig"], keep_bias=keep_bias, max_iters=3)
            f.write(json.dumps({"id": r["id"], "pred": pred}, ensure_ascii=False) + "\n")
            if pred in r["refs"]:
                exact += 1
            if r["is_identity"]:
                id_tot += 1
                if pred == r["orig"]:
                    id_ok += 1
    print(f"[{name}] exact={exact}/{len(rows)}, id={id_ok}/{id_tot} in {time.time() - t0:.1f}s -> {out_path.name}", flush=True)


def export_onnx_int8(model, tokenizer, out_dir: Path):
    print("\nExporting Redline-GECToR to ONNX FP32 -> INT8...", flush=True)
    model_cpu = model.to("cpu").eval()
    dummy = tokenizer(
        [START_TOKEN, "The", "list", "of", "documents", "are", "here", "."],
        is_split_into_words=True,
        return_tensors="pt",
    )
    fp32_path = out_dir / "redline_gector_roberta_fp32.onnx"
    int8_path = out_dir / "redline_gector_roberta_int8.onnx"
    torch.onnx.export(
        model_cpu,
        (dummy["input_ids"], dummy["attention_mask"]),
        str(fp32_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch_size", 1: "seq_length"},
            "attention_mask": {0: "batch_size", 1: "seq_length"},
            "logits": {0: "batch_size", 1: "seq_length"},
        },
        opset_version=17,
        dynamo=False,
    )
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QUInt8,
    )
    # Remove large FP32 onnx to save space; keep compact INT8 onnx + PyTorch weights
    fp32_path.unlink(missing_ok=True)

    # Verify ONNX INT8 runs cleanly on CPU
    sess = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
    t0 = time.perf_counter()
    for _ in range(10):
        out = sess.run(None, {
            "input_ids": dummy["input_ids"].numpy().astype(np.int64),
            "attention_mask": dummy["attention_mask"].numpy().astype(np.int64),
        })
    ms = (time.perf_counter() - t0) / 10 * 1000
    print(f"ONNX INT8 verified! Size={int8_path.stat().st_size / 1e6:.1f} MB, Kaggle CPU latency={ms:.1f} ms/pass, out shape={out[0].shape}", flush=True)


def main():
    t_all = time.time()
    print("CUDA available:", torch.cuda.is_available(), flush=True)
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"GPU 0: {props.name} ({props.total_memory / 1e9:.1f} GB)", flush=True)

    stage_a, train_b, val_b = load_corpora()
    vocab, tag2id = build_tag_vocab(stage_a[:80000] + train_b, max_replace=3000, max_append=1200)
    id2tag = {i: t for i, t in enumerate(vocab)}

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, add_prefix_space=True)
    model = AutoModelForTokenClassification.from_pretrained(
        BASE_MODEL,
        num_labels=len(vocab),
        id2label=id2tag,
        label2id=tag2id,
    )
    collator = DynamicTokenCollator(tokenizer.pad_token_id)

    # Stage A: Broad grammar pre-adaptation (1 epoch on 184k C4_200M_cleaned pairs)
    print("\n=== Stage A: Pre-adaptation on C4_200M_cleaned (1 epoch) ===", flush=True)
    ds_a = GectorDataset(stage_a, tokenizer, tag2id, max_length=128)
    trainer_a = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir="/tmp/gector_stage_a",
            num_train_epochs=1,
            per_device_train_batch_size=32,
            gradient_accumulation_steps=2,
            learning_rate=4e-5,
            warmup_steps=300,
            lr_scheduler_type="cosine",
            weight_decay=0.01,
            fp16=True,
            logging_steps=500,
            save_strategy="no",
            eval_strategy="no",
            report_to="none",
            dataloader_num_workers=2,
            remove_unused_columns=False,
            seed=SEED,
        ),
        train_dataset=ds_a,
        data_collator=collator,
    )
    trainer_a.train()
    del ds_a, trainer_a
    gc.collect()
    torch.cuda.empty_cache()

    # Stage B: High-precision human fine-tuning (3 epochs on wi_locness + coedit gec + jfleg val + IteraTeR fluency)
    print("\n=== Stage B: High-Precision Human Fine-Tuning (3 epochs) ===", flush=True)
    ds_b = GectorDataset(train_b, tokenizer, tag2id, max_length=128)
    trainer_b = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir="/tmp/gector_stage_b",
            num_train_epochs=3,
            per_device_train_batch_size=32,
            gradient_accumulation_steps=2,
            learning_rate=2e-5,
            warmup_steps=150,
            lr_scheduler_type="cosine",
            weight_decay=0.01,
            fp16=True,
            logging_steps=300,
            save_strategy="no",
            eval_strategy="no",
            report_to="none",
            dataloader_num_workers=2,
            remove_unused_columns=False,
            seed=SEED,
        ),
        train_dataset=ds_b,
        data_collator=collator,
    )
    trainer_b.train()

    print("\n=== Tuning keep_bias on human validation split ===", flush=True)
    best_bias = tune_keep_bias(model, tokenizer, id2tag, val_b)

    # Evaluate on diagnostic_v1, heldout_v2, and strictly held-out JFLEG test
    diag_rows = [json.loads(line) for line in DIAG_GRAMMAR_JSONL.strip().splitlines()]
    held_rows = [json.loads(line) for line in HELDOUT_GRAMMAR_JSONL.strip().splitlines()]
    eval_jsonl_bench(model, tokenizer, id2tag, diag_rows, OUT_DIR / "preds_gector_diag_v1.jsonl", best_bias, "diagnostic_v1 <grammar>")
    eval_jsonl_bench(model, tokenizer, id2tag, held_rows, OUT_DIR / "preds_gector_heldout_v2.jsonl", best_bias, "heldout_v2 <grammar>")

    print("\nEvaluating on strictly held-out jhu-clsp/jfleg test (748 sentences)...", flush=True)
    jf_test = load_dataset("jhu-clsp/jfleg", split="test")
    jf_preds = []
    t0 = time.time()
    for i, row in enumerate(jf_test):
        s = clean_ws(str(row["sentence"]))
        pred = predict_sentence_torch(model, tokenizer, id2tag, s, keep_bias=best_bias, max_iters=3)
        jf_preds.append({"id": f"jfleg_{i}", "orig": s, "pred": pred})
    with (OUT_DIR / "preds_gector_jfleg_test.jsonl").open("w", encoding="utf-8") as f:
        for p in jf_preds:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"JFLEG test (748 sents) finished in {time.time() - t0:.1f}s", flush=True)

    # Save HF checkpoint + vocab + config
    hf_dir = OUT_DIR / "redline_gector_hf"
    model.save_pretrained(str(hf_dir))
    tokenizer.save_pretrained(str(hf_dir))
    (OUT_DIR / "tag_vocab.json").write_text(json.dumps(vocab, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT_DIR / "gector_config.json").write_text(
        json.dumps({"base_model": BASE_MODEL, "vocab_size": len(vocab), "keep_bias": best_bias, "max_iters": 3}, indent=2),
        encoding="utf-8",
    )

    export_onnx_int8(model, tokenizer, OUT_DIR)
    print(f"\nALL DONE in {(time.time() - t_all) / 60:.1f} min.", flush=True)


if __name__ == "__main__":
    main()

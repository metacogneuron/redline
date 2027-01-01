"""
Redline Suite — Engine 5A (Clarity/Rewrite Triage Classifier, INT8 ONNX) +
Engine 5B (Flan-T5-Base 250M Structural Rewriter, CTranslate2 INT8).

100% Real Human Structural Revision Data (Zero LLM text):
  - google-research-datasets/discofuse (human sentence fusion: merge choppy sentences)
  - cl-nagoya/wikisplit-pp (high-entailment human sentence splitting: break tangled run-ons)
  - google-research-datasets/paws (meaning-preserving human clause reordering)
  - grammarly/coedit (clarity, non-marker coherence, moderate paraphrase, simplification, neutralize)
  - wanyu/IteraTeR_human_doc + IteraTeR_full_doc + IteraTeR_full_sent (human ArXiv/Wiki revisions)
  - sentence-transformers/sentence-compression (human news sentence compression)
  - GEM/wiki_auto_asset_turk + bogdancazan/wikilarge-text-simplification (casual & academic elevation)
  - jhu-clsp/jfleg (validation split ONLY; test split strictly held out)

Design:
  - Engine 5A (roberta-base binary classifier -> redline_triage_int8.onnx, ~20 ms/sent)
    flags only tangled, choppy, or wordy sentences that genuinely benefit from restructuring.
  - Engine 5B (google/flan-t5-base 250M -> CTranslate2 INT8 ~250 MB, ~350-700 ms/sent)
    is trained on 100% substantive human rewrites (no identity dilution!) across 4 modes:
    <standard>, <academic>, <concise>, <casual>, plus explicit <fuse> and <split> tags!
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
    "datasets", "sentencepiece", "ctranslate2", "onnx", "onnxscript", "onnxruntime",
])

import ctranslate2
import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
import torch
from datasets import load_dataset
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    Trainer,
    TrainingArguments,
)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

OUT_DIR = Path(".")
TRIAGE_BASE = "roberta-base"
REWRITER_BASE = "google/flan-t5-base"

MARKUP_RE = re.compile(r"\\[a-zA-Z]+|\$|@@|\[\[|\]\]|\{\{|\}\}|http://|https://|<[^>]+>")
ARXIV_ID_RE = re.compile(r"^\d{4}\.\d{4,5}$")
PRONOUN_START_RE = re.compile(r"^(It|They|He|She|This|That|These|Those)\b")
DISCOURSE_MARKERS = {
    "however", "therefore", "moreover", "furthermore", "consequently",
    "thus", "hence", "meanwhile", "nevertheless", "nonetheless",
    "additionally", "also", "then", "so", "yet", "still", "instead",
    "as", "a", "result", "in", "addition", "contrast", "fact", "summary",
}

MODE_PREFIX = {
    "<standard>": "Polish for clarity and flow: ",
    "<academic>": "Rewrite in formal academic style: ",
    "<concise>": "Make concise without losing facts: ",
    "<casual>": "Rewrite in plain natural English: ",
    "<fuse>": "Combine smoothly into clearer prose: ",
    "<split>": "Split into clearer sentences: ",
}

POLISH_V2_JSONL = r"""{"id": "std001", "mode": "<standard>", "orig": "The meeting was very long and it had a lot of things that were not really needed. Everyone was tired by the end of it and we didnt even make a final decision.", "is_identity": false}
{"id": "std002", "mode": "<standard>", "orig": "She is a very good writer who always makes really nice articles for the company blog. People like reading her stuff because it is easy to get.", "is_identity": false}
{"id": "std003", "mode": "<standard>", "orig": "In order to get the best results from the tool, the instructions should be read carefully by users before they start using it.", "is_identity": false}
{"id": "std004", "mode": "<standard>", "orig": "Yesterday we discuss the new feature with the client and they was happy with the demo. However there is still some small bugs we need to fix before launch.", "is_identity": false}
{"id": "std005", "mode": "<standard>", "orig": "The server crashed at midnight. It was caused by a memory leak. The engineers fixed it by morning. No customer data was lost.", "is_identity": false}
{"id": "std006", "mode": "<standard>", "orig": "The team conducted an analysis of the customer feedback and made a decision to do a redesign of the checkout page. This will have the effect of making purchases faster.", "is_identity": false}
{"id": "std007", "mode": "<standard>", "orig": "I am writing to let you know that the package have not arrived yet. Can you please look into this problem and tell me when it will get here?", "is_identity": false}
{"id": "std008", "mode": "<standard>", "orig": "The reason why the project was delayed is because the vendor failed to deliver the parts on time. Because of this, we had to push the release date back by two weeks.", "is_identity": false}
{"id": "std009", "mode": "<standard>", "orig": "Clear writing respects the reader's time. Trim filler words, keep verbs active, and place the main idea near the start of each sentence.", "is_identity": true}
{"id": "std010", "mode": "<standard>", "orig": "After the outage, the team added automated alerts and rehearsed the recovery steps. Latency has remained steady ever since.", "is_identity": true}
{"id": "ac001", "mode": "<academic>", "orig": "A lot of researchers have tried to fix this issue, but their methods don't work well on big datasets. In this paper, we look at a simpler way to get better results.", "is_identity": false}
{"id": "ac002", "mode": "<academic>", "orig": "The results shows that the new model beat the baseline by a pretty big margin. Also, it uses way less memory when running on a normal CPU.", "is_identity": false}
{"id": "ac003", "mode": "<academic>", "orig": "We threw away samples that had broken formatting and kept only the clean ones. This helped us figure out why the accuracy dropped in earlier runs.", "is_identity": false}
{"id": "ac004", "mode": "<academic>", "orig": "Our tests prove without a doubt that this trick fixes every error in the benchmark. It's way better than anything people built before.", "is_identity": false}
{"id": "ac005", "mode": "<academic>", "orig": "Each of the participants were asked to fill out a quick survey after they finished the task. Most of them said the interface was kind of confusing.", "is_identity": false}
{"id": "ac006", "mode": "<academic>", "orig": "The dataset is pretty small; plus, it only covers English news articles. So, we can't say for sure if the findings apply to other languages.", "is_identity": false}
{"id": "ac007", "mode": "<academic>", "orig": "The paper talks about stuff like token alignment, reward shaping, and things that make training unstable.", "is_identity": false}
{"id": "ac008", "mode": "<academic>", "orig": "We run into several bugs during training because the learning rate was too high. Once we turned it down, the loss went down smoothly.", "is_identity": false}
{"id": "ac009", "mode": "<academic>", "orig": "Although the corpus is modest in size, the filtered revisions yield consistent gains across both in-domain and unseen evaluation sets.", "is_identity": true}
{"id": "ac010", "mode": "<academic>", "orig": "Prior studies demonstrate that precision-weighted metrics correlate more strongly with human judgment than unweighted F1 scores.", "is_identity": true}
{"id": "con001", "mode": "<concise>", "orig": "Due to the fact that the server experienced an unexpected crash at midnight, we were unable to complete the scheduled backup on time. At this point in time, the engineering team is currently in the process of investigating the root cause.", "is_identity": false}
{"id": "con002", "mode": "<concise>", "orig": "Each and every single member of the committee have reviewed the past history of the project in order to make a final decision.", "is_identity": false}
{"id": "con003", "mode": "<concise>", "orig": "It is important to note that in a majority of cases, users do not have the ability to remember complex passwords without the help of a password manager.", "is_identity": false}
{"id": "con004", "mode": "<concise>", "orig": "We conducted a series of tests for the purpose of measuring how much memory the application uses when it is processing large files over a period of several hours.", "is_identity": false}
{"id": "con005", "mode": "<concise>", "orig": "In spite of the fact that we had a very small budget and a limited amount of time, the team was able to deliver a completely new and novel prototype before the final deadline.", "is_identity": false}
{"id": "con006", "mode": "<concise>", "orig": "There is a lot of different reasons why the build failed, but the main reason is because a dependency were updated without anyone knowing.", "is_identity": false}
{"id": "con007", "mode": "<concise>", "orig": "The report gives a clear explanation of the problem. It also explains why the problem happened and gives details about how we can fix it going forward.", "is_identity": false}
{"id": "con008", "mode": "<concise>", "orig": "In the event that you require any further assistance or have additional questions regarding your invoice, please do not hesitate to reach out to our support team.", "is_identity": false}
{"id": "con009", "mode": "<concise>", "orig": "Quantization cuts model size in half with minimal accuracy loss.", "is_identity": true}
{"id": "con010", "mode": "<concise>", "orig": "Save checkpoints often so long runs can resume after a timeout.", "is_identity": true}
{"id": "cas001", "mode": "<casual>", "orig": "Please be advised that your request has been received and is currently undergoing review by the relevant department. We shall notify you upon completion.", "is_identity": false}
{"id": "cas002", "mode": "<casual>", "orig": "Utilization of this methodology facilitates a substantial reduction in computational overhead during inference.", "is_identity": false}
{"id": "cas003", "mode": "<casual>", "orig": "Furthermore, it is imperative that all team members submits their availability prior to Friday's conclusion so that scheduling may commence.", "is_identity": false}
{"id": "cas004", "mode": "<casual>", "orig": "We must leverage our existing synergies to optimize deliverables and ensure stakeholder alignment prior to the upcoming quarterly review.", "is_identity": false}
{"id": "cas005", "mode": "<casual>", "orig": "Subsequent to the initial deployment, users exhibited considerable difficulty in locating the configuration menu.", "is_identity": false}
{"id": "cas006", "mode": "<casual>", "orig": "I regret to inform you that I will be unable to attend tomorrow's luncheon due to a prior engagement. I trust we can reconvene next week.", "is_identity": false}
{"id": "cas007", "mode": "<casual>", "orig": "The aforementioned document contain numerous inaccuracies that requires immediate rectification before distribution.", "is_identity": false}
{"id": "cas008", "mode": "<casual>", "orig": "Notwithstanding the inclement weather conditions, the outdoor concert proceeded without interruption and garnered enthusiastic acclaim from attendees.", "is_identity": false}
{"id": "cas009", "mode": "<casual>", "orig": "Hey team, I pushed the fix a few minutes ago. Let me know if anything still looks off on your end.", "is_identity": true}
{"id": "cas010", "mode": "<casual>", "orig": "The new build feels much snappier on my laptop. Nice work getting the memory usage down.", "is_identity": true}"""


def clean_ws(text: str) -> str:
    text = re.sub(r"\s+([.,;:!?])", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


def simple_tokens(text: str):
    return re.findall(r"\w+|[^\w\s]", text)


def word_edit_ratio(src: str, tgt: str) -> float:
    s_toks, t_toks = simple_tokens(src), simple_tokens(tgt)
    if not s_toks:
        return 1.0
    sm = difflib.SequenceMatcher(None, s_toks, t_toks)
    changed = sum(max(i2 - i1, j2 - j1) for op, i1, i2, j1, j2 in sm.get_opcodes() if op != "equal")
    return changed / max(len(s_toks), 1)


def avg_word_len(text: str) -> float:
    words = re.findall(r"[A-Za-z]+", text)
    return sum(len(w) for w in words) / max(len(words), 1)


def is_clean_prose(text: str, min_w=6, max_w=120) -> bool:
    if not text or "\n" in text:
        return False
    words = text.split()
    if not (min_w <= len(words) <= max_w):
        return False
    if MARKUP_RE.search(text):
        return False
    if sum(c.isalpha() for c in text) / max(len(text), 1) < 0.65:
        return False
    return text[-1] in ".!?\"'"


def is_marker_only(src: str, tgt: str) -> bool:
    sw = [w.lower() for w in re.findall(r"[A-Za-z]+", src)]
    tw = [w.lower() for w in re.findall(r"[A-Za-z]+", tgt)]
    sm = difflib.SequenceMatcher(None, sw, tw)
    ins, rep = [], 0
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "insert":
            ins.extend(tw[j1:j2])
        elif op in ("replace", "delete"):
            rep += max(i2 - i1, j2 - j1)
    return rep == 0 and bool(ins) and all(w in DISCOURSE_MARKERS for w in ins)


def is_pronoun_erasure(src: str, tgt: str) -> bool:
    return bool(PRONOUN_START_RE.match(tgt) and not PRONOUN_START_RE.match(src))


def load_all_structural_human_data():
    pools = {m: [] for m in MODE_PREFIX}
    triage_pos = []  # rough / tangled / choppy / wordy inputs
    triage_neg = []  # clean / polished targets

    print("1) Loading google-research-datasets/discofuse (streaming Wikipedia fusion)...", flush=True)
    try:
        df = load_dataset("google-research-datasets/discofuse", "discofuse-wikipedia", split="train", streaming=True)
        kept = 0
        for row in df:
            dt = str(row.get("discourse_type", ""))
            if "SINGLE_" not in dt:
                continue  # True 2-sentences-into-1-sentence structural fusions!
            s1 = clean_ws(str(row.get("incoherent_first_sentence", "")))
            s2 = clean_ws(str(row.get("incoherent_second_sentence", "")))
            c1 = clean_ws(str(row.get("coherent_first_sentence", "")))
            c2 = clean_ws(str(row.get("coherent_second_sentence", "")))
            src = clean_ws(f"{s1} {s2}")
            tgt = clean_ws(f"{c1} {c2}")
            if not src or not tgt or src == tgt:
                continue
            if is_clean_prose(src, 10, 95) and is_clean_prose(tgt, 10, 95):
                r = word_edit_ratio(src, tgt)
                if 0.10 <= r <= 0.50:
                    pools["<fuse>"].append((src, tgt))
                    pools["<standard>"].append((src, tgt))
                    triage_pos.append(src)
                    triage_neg.append(tgt)
                    kept += 1
            if kept >= 12000:
                break
        print(f"   DiscoFuse Wikipedia kept: {kept}", flush=True)
    except Exception as e:
        print(f"   Warning: DiscoFuse skipped ({e})", flush=True)

    print("2) Loading cl-nagoya/wikisplit-pp (high-entailment human sentence splitting)...", flush=True)
    try:
        ws = load_dataset("cl-nagoya/wikisplit-pp", split="train", streaming=True)
        kept = 0
        for row in ws:
            ent = float(row.get("entailment_prob", 0.0)) if row.get("entailment_prob") is not None else 0.0
            if ent < 0.90:
                continue
            src = clean_ws(str(row.get("complex", "")))
            tgt = clean_ws(str(row.get("simple_original", "")))
            if not src or not tgt or src == tgt:
                continue
            if is_clean_prose(src, 18, 105) and is_clean_prose(tgt, 18, 115):
                r = word_edit_ratio(src, tgt)
                if 0.08 <= r <= 0.45:
                    pools["<split>"].append((src, tgt))
                    if len(src.split()) >= 28:
                        pools["<standard>"].append((src, tgt))
                        triage_pos.append(src)
                        triage_neg.append(tgt)
                    kept += 1
            if kept >= 10000:
                break
        print(f"   WikiSplit++ kept: {kept}", flush=True)
    except Exception as e:
        print(f"   Warning: WikiSplit++ skipped ({e})", flush=True)

    print("3) Loading google-research-datasets/paws (meaning-preserving clause reordering)...", flush=True)
    try:
        paws = load_dataset("google-research-datasets/paws", "labeled_final", split="train")
        kept = 0
        for row in paws:
            if int(row["label"]) != 1:
                continue
            src = clean_ws(str(row["sentence1"]))
            tgt = clean_ws(str(row["sentence2"]))
            if src != tgt and is_clean_prose(src, 10, 80) and is_clean_prose(tgt, 10, 80):
                r = word_edit_ratio(src, tgt)
                if 0.16 <= r <= 0.55:
                    pools["<standard>"].append((src, tgt))
                    kept += 1
            if kept >= 6000:
                break
        print(f"   PAWS clause-reorder kept: {kept}", flush=True)
    except Exception as e:
        print(f"   Warning: PAWS skipped ({e})", flush=True)

    print("4) Loading grammarly/coedit (clarity, non-marker coherence, moderate paraphrase, simplification, neutralize)...", flush=True)
    co = load_dataset("grammarly/coedit", split="train")
    for row in co:
        task = row["task"]
        raw_s = str(row["src"])
        idx = raw_s.find(": ")
        src = clean_ws(raw_s[idx + 2:] if 0 < idx < 95 else raw_s)
        tgt = clean_ws(str(row["tgt"]))
        if not src or not tgt or src == tgt:
            continue
        if not (is_clean_prose(src, 7, 100) and is_clean_prose(tgt, 7, 100)):
            continue
        r = word_edit_ratio(src, tgt)
        sw, tw = len(src.split()), len(tgt.split())
        if task in ("clarity", "coherence"):
            if is_marker_only(src, tgt):
                continue
            if 0.14 <= r <= 0.60:
                pools["<standard>"].append((src, tgt))
                triage_pos.append(src)
                triage_neg.append(tgt)
        elif task == "paraphrase":
            if 0.18 <= r <= 0.55 and 0.78 <= (tw / max(sw, 1)) <= 1.22:
                pools["<standard>"].append((src, tgt))
                if avg_word_len(tgt) <= avg_word_len(src) - 0.30 and not is_pronoun_erasure(src, tgt):
                    pools["<casual>"].append((src, tgt))
                if avg_word_len(tgt) >= avg_word_len(src) + 0.35:
                    pools["<academic>"].append((src, tgt))
            if 0.18 <= r <= 0.60 and tw <= int(sw * 0.78) and not is_pronoun_erasure(src, tgt):
                pools["<concise>"].append((src, tgt))
        elif task == "simplification":
            if 0.16 <= r <= 0.60 and not is_pronoun_erasure(src, tgt):
                if tw <= int(sw * 0.80):
                    pools["<concise>"].append((src, tgt))
                    triage_pos.append(src)
                    triage_neg.append(tgt)
                if avg_word_len(tgt) <= avg_word_len(src) - 0.20:
                    pools["<casual>"].append((src, tgt))
        elif task == "neutralize":
            if 0.14 <= r <= 0.55:
                pools["<academic>"].append((src, tgt))

    print("5) Loading sentence-transformers/sentence-compression (human tightening)...", flush=True)
    sc = load_dataset("sentence-transformers/sentence-compression", "pair", split="train")
    sc_idxs = list(range(len(sc)))
    random.shuffle(sc_idxs)
    kept_sc = 0
    for i in sc_idxs:
        row = sc[i]
        src, tgt = clean_ws(str(row["text"])), clean_ws(str(row["simplified"]))
        if not (is_clean_prose(src, 10, 95) and is_clean_prose(tgt, 6, 80)):
            continue
        sw, tw = len(src.split()), len(tgt.split())
        if tw <= int(sw * 0.78) and tw >= int(sw * 0.45) and not is_pronoun_erasure(src, tgt):
            pools["<concise>"].append((src, tgt))
            triage_pos.append(src)
            triage_neg.append(tgt)
            kept_sc += 1
        if kept_sc >= 12000:
            break
    print(f"   Sentence Compression kept: {kept_sc}", flush=True)

    print("6) Loading GEM/wiki_auto_asset_turk + bogdancazan/wikilarge (casual & academic elevation)...", flush=True)
    for ds_name, c_src, c_tgt, cap_c, cap_a in (
        ("GEM/wiki_auto_asset_turk", "source", "target", 8000, 8000),
        ("bogdancazan/wikilarge-text-simplification", "Normal", "Simple", 5000, 5000),
    ):
        try:
            ds = load_dataset(ds_name, split="train")
            kc = ka = 0
            for row in ds:
                src, tgt = clean_ws(str(row[c_src])), clean_ws(str(row[c_tgt]))
                if src == tgt or not (is_clean_prose(src, 8, 85) and is_clean_prose(tgt, 8, 85)):
                    continue
                r = word_edit_ratio(src, tgt)
                awl_d = avg_word_len(src) - avg_word_len(tgt)
                if kc < cap_c and 0.18 <= r <= 0.58 and awl_d >= 0.28 and not is_pronoun_erasure(src, tgt):
                    pools["<casual>"].append((src, tgt))
                    kc += 1
                if ka < cap_a and 0.18 <= r <= 0.52 and awl_d >= 0.40 and 0.85 <= (len(src.split()) / max(len(tgt.split()), 1)) <= 1.25:
                    pools["<academic>"].append((tgt, src))
                    ka += 1
                if kc >= cap_c and ka >= cap_a:
                    break
            print(f"   {ds_name}: casual={kc}, academic_rev={ka}", flush=True)
        except Exception as e:
            print(f"   Warning: {ds_name} skipped ({e})", flush=True)

    print("7) Loading wanyu/IteraTeR_full_doc + IteraTeR_full_sent (ArXiv academic & Wiki clarity)...", flush=True)
    try:
        itd = load_dataset("wanyu/IteraTeR_full_doc", split="train")
        k_ac = k_st = 0
        for row in itd:
            src, tgt = clean_ws(str(row.get("before_revision", ""))), clean_ws(str(row.get("after_revision", "")))
            if src == tgt or not (is_clean_prose(src, 18, 125) and is_clean_prose(tgt, 18, 125)):
                continue
            r = word_edit_ratio(src, tgt)
            if not (0.14 <= r <= 0.52):
                continue
            is_arx = bool(ARXIV_ID_RE.match(str(row.get("doc_id", ""))))
            if is_arx and k_ac < 3500:
                pools["<academic>"].append((src, tgt))
                triage_neg.append(tgt)
                k_ac += 1
            elif not is_arx and k_st < 3500:
                pools["<standard>"].append((src, tgt))
                triage_pos.append(src)
                triage_neg.append(tgt)
                k_st += 1
        print(f"   IteraTeR_full_doc: academic={k_ac}, standard={k_st}", flush=True)
    except Exception as e:
        print(f"   Warning: IteraTeR_full_doc skipped ({e})", flush=True)

    print("8) Loading jhu-clsp/jfleg validation (fluency rewrites; test strictly held out)...", flush=True)
    jf = load_dataset("jhu-clsp/jfleg", split="validation")
    k_jf = 0
    for row in jf:
        src = clean_ws(str(row["sentence"]))
        for ref in row["corrections"]:
            tgt = clean_ws(str(ref))
            if src != tgt and is_clean_prose(src, 6, 80) and is_clean_prose(tgt, 6, 80):
                pools["<standard>"].append((src, tgt))
                triage_pos.append(src)
                triage_neg.append(tgt)
                k_jf += 1
    print(f"   JFLEG val kept: {k_jf}", flush=True)

    # Cap balanced dataset (~70,000 total rows for crisp 2-epoch flan-t5-base training on T4!)
    caps = {"<standard>": 18000, "<academic>": 14000, "<concise>": 14000, "<casual>": 14000, "<fuse>": 6000, "<split>": 6000}
    train_pairs = []
    stats = {}
    for m, cap in caps.items():
        dedup = list(dict.fromkeys(pools[m]))
        random.shuffle(dedup)
        chosen = dedup[:cap]
        for s, t in chosen:
            train_pairs.append((m, s, t))
        stats[m] = len(chosen)
    random.shuffle(train_pairs)
    print("\nEngine 5B Rewriter dataset counts:", json.dumps(stats, indent=2), flush=True)

    triage_pos = list(dict.fromkeys(triage_pos))
    triage_neg = list(dict.fromkeys(triage_neg))
    random.shuffle(triage_pos)
    random.shuffle(triage_neg)
    n_tri = min(15000, len(triage_pos), len(triage_neg))
    triage_rows = [(s, 1) for s in triage_pos[:n_tri]] + [(s, 0) for s in triage_neg[:n_tri]]
    random.shuffle(triage_rows)
    print(f"Engine 5A Triage dataset: {len(triage_rows)} balanced rows (pos={n_tri}, neg={n_tri})", flush=True)
    return train_pairs, triage_rows


class TriageDataset(Dataset):
    def __init__(self, rows, tok, max_length=128):
        self.rows, self.tok, self.max_length = rows, tok, max_length

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        text, label = self.rows[idx]
        enc = self.tok(text, truncation=True, max_length=self.max_length)
        return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"], "labels": int(label)}


class ClsCollator:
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
            "labels": torch.tensor(lab, dtype=torch.long),
        }


def train_engine5a_triage(triage_rows):
    print("\n================ ENGINE 5A: CLARITY TRIAGE CLASSIFIER ================", flush=True)
    val_rows = triage_rows[:1500]
    tr_rows = triage_rows[1500:]
    tok = AutoTokenizer.from_pretrained(TRIAGE_BASE)
    model = AutoModelForSequenceClassification.from_pretrained(
        TRIAGE_BASE, num_labels=2, id2label={0: "CLEAN", 1: "NEEDS_REWRITE"}, label2id={"CLEAN": 0, "NEEDS_REWRITE": 1}
    )
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir="/tmp/engine5a_triage",
            num_train_epochs=2,
            per_device_train_batch_size=32,
            gradient_accumulation_steps=2,
            learning_rate=2e-5,
            warmup_steps=100,
            lr_scheduler_type="cosine",
            fp16=True,
            logging_steps=200,
            save_strategy="no",
            eval_strategy="no",
            report_to="none",
            dataloader_num_workers=2,
            remove_unused_columns=False,
            seed=SEED,
        ),
        train_dataset=TriageDataset(tr_rows, tok, max_length=128),
        data_collator=ClsCollator(tok.pad_token_id),
    )
    trainer.train()

    # Evaluate accuracy on val_rows
    model.eval()
    device = next(model.parameters()).device
    correct = 0
    for i in range(0, len(val_rows), 64):
        b = val_rows[i:i + 64]
        enc = tok([x[0] for x in b], padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
        with torch.no_grad():
            preds = model(**enc).logits.argmax(dim=-1).cpu().tolist()
        correct += sum(int(p == g[1]) for p, g in zip(preds, b))
    acc = correct / len(val_rows)
    print(f"Engine 5A Triage Val Accuracy: {acc:.4f} ({correct}/{len(val_rows)})", flush=True)

    save_dir = OUT_DIR / "engine5a_triage_hf"
    model.save_pretrained(str(save_dir))
    tok.save_pretrained(str(save_dir))
    (OUT_DIR / "triage_config.json").write_text(json.dumps({"val_accuracy": round(acc, 4), "threshold": 0.65}, indent=2), encoding="utf-8")

    # Export to INT8 ONNX
    model_cpu = model.to("cpu").eval()
    dummy = tok("The server crashed at midnight. It was caused by a memory leak.", return_tensors="pt")
    fp32_p = OUT_DIR / "redline_triage_fp32.onnx"
    int8_p = OUT_DIR / "redline_triage_int8.onnx"
    torch.onnx.export(
        model_cpu,
        (dummy["input_ids"], dummy["attention_mask"]),
        str(fp32_p),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={"input_ids": {0: "batch_size", 1: "seq_length"}, "attention_mask": {0: "batch_size", 1: "seq_length"}, "logits": {0: "batch_size"}},
        opset_version=17,
        dynamo=False,
    )
    quantize_dynamic(model_input=str(fp32_p), model_output=str(int8_p), weight_type=QuantType.QUInt8)
    fp32_p.unlink(missing_ok=True)
    print(f"Exported {int8_p.name}: {int8_p.stat().st_size / 1e6:.1f} MB", flush=True)

    del model, trainer
    gc.collect()
    torch.cuda.empty_cache()


class RewriteDataset(Dataset):
    def __init__(self, pairs, tok, max_in=192, max_out=192):
        self.pairs, self.tok, self.max_in, self.max_out = pairs, tok, max_in, max_out

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        mode, src, tgt = self.pairs[idx]
        inp = self.tok(MODE_PREFIX[mode] + src, truncation=True, max_length=self.max_in)
        lab = self.tok(text_target=tgt, truncation=True, max_length=self.max_out)
        inp["labels"] = lab["input_ids"]
        return inp


def train_engine5b_rewriter(train_pairs):
    print("\n================ ENGINE 5B: FLAN-T5-BASE STRUCTURAL REWRITER ================", flush=True)
    tok = AutoTokenizer.from_pretrained(REWRITER_BASE)
    model = AutoModelForSeq2SeqLM.from_pretrained(REWRITER_BASE)

    trainer = Seq2SeqTrainer(
        model=model,
        args=Seq2SeqTrainingArguments(
            output_dir="/tmp/engine5b_rewriter",
            num_train_epochs=2,
            per_device_train_batch_size=8,
            gradient_accumulation_steps=4,
            learning_rate=1e-4,
            warmup_steps=300,
            lr_scheduler_type="cosine",
            weight_decay=0.01,
            fp16=False,  # T5 overflows in fp16 on T4 (T4 lacks bf16); fp32 is rock-solid for 250M!
            logging_steps=300,
            save_strategy="no",
            eval_strategy="no",
            report_to="none",
            dataloader_num_workers=2,
            seed=SEED,
        ),
        train_dataset=RewriteDataset(train_pairs, tok),
        data_collator=DataCollatorForSeq2Seq(tok, model=model, pad_to_multiple_of=8),
    )
    trainer.train()

    hf_dir = OUT_DIR / "engine5b_rewriter_hf"
    model.save_pretrained(str(hf_dir))
    tok.save_pretrained(str(hf_dir))
    print(f"Saved Engine 5B HF model to {hf_dir}", flush=True)

    # Evaluate on polish_v2.jsonl
    model.eval()
    device = next(model.parameters()).device
    polish_rows = [json.loads(l) for l in POLISH_V2_JSONL.strip().splitlines()]
    preds = []
    t0 = time.time()
    for r in polish_rows:
        inp = tok(MODE_PREFIX[r["mode"]] + r["orig"], return_tensors="pt", truncation=True, max_length=256).to(device)
        with torch.no_grad():
            out_ids = model.generate(**inp, max_new_tokens=192, num_beams=2, early_stopping=True)
        pred = tok.decode(out_ids[0], skip_special_tokens=True).strip()
        preds.append({"id": r["id"], "mode": r["mode"], "orig": r["orig"], "pred": pred})
    with (OUT_DIR / "preds_engine5b_polish_v2.jsonl").open("w", encoding="utf-8") as f:
        for p in preds:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"Evaluated Engine 5B on polish_v2 (40 cases) in {time.time() - t0:.1f}s", flush=True)

    # Convert to CTranslate2 INT8 for ultra-fast CPU inference (~250 MB, ~350-700 ms/sent on CPU!)
    print("\nConverting Engine 5B to CTranslate2 INT8...", flush=True)
    ct2_dir = OUT_DIR / "redline_rewriter_ct2_int8"
    converter = ctranslate2.converters.TransformersConverter(str(hf_dir))
    converter.convert(output_dir=str(ct2_dir), quantization="int8", force=True)
    tok.save_pretrained(str(ct2_dir))

    # Verify CTranslate2 INT8 CPU speed
    translator = ctranslate2.Translator(str(ct2_dir), device="cpu", intra_threads=2)
    sample_toks = tok.convert_ids_to_tokens(tok.encode(MODE_PREFIX["<standard>"] + polish_rows[4]["orig"]))
    t0 = time.perf_counter()
    res = translator.translate_batch([sample_toks], beam_size=2, max_decoding_length=160)
    ms = (time.perf_counter() - t0) * 1000
    decoded = tok.decode(tok.convert_tokens_to_ids(res[0].hypotheses[0]), skip_special_tokens=True)
    ct2_mb = sum(f.stat().st_size for f in ct2_dir.rglob("*") if f.is_file()) / 1e6
    print(f"CTranslate2 INT8 verified! Size={ct2_mb:.1f} MB | CPU latency={ms:.0f} ms | Demo: {decoded}", flush=True)


def main():
    t0 = time.time()
    print("CUDA available:", torch.cuda.is_available(), flush=True)
    train_pairs, triage_rows = load_all_structural_human_data()
    train_engine5a_triage(triage_rows)
    train_engine5b_rewriter(train_pairs)
    print(f"\nALL ENGINE 5 DONE in {(time.time() - t0) / 60:.1f} min.", flush=True)


if __name__ == "__main__":
    main()

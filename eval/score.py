"""
Reusable GEC and voice-preservation evaluation harness.

Metrics computed:
  - Edit-level Precision, Recall, and F0.5 (using ERRANT alignment, multi-reference aware).
  - Per-mode metrics (<grammar>, <clarity>, <conciseness>, <academic>).
  - Per-ERRANT-category breakdown (e.g., R:PREP, M:DET, R:VERB:SVA, R:OTHER).
  - Voice-preservation metrics:
      * Identity preservation rate (clean sentences left untouched).
      * Mean token edit ratio (model vs. gold reference).

Usage:
  python eval/score.py --gold data/diagnostic_v1.jsonl --pred path/to/preds.jsonl
  python eval/score.py --gold data/diagnostic_v1.jsonl --baseline oracle
  python eval/score.py --gold data/diagnostic_v1.jsonl --baseline identity
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import errant


def load_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def extract_edits(annotator, orig_text: str, cor_text: str):
    orig = annotator.parse(orig_text, tokenise=True)
    cor = annotator.parse(cor_text, tokenise=True)
    edits = annotator.annotate(orig, cor)
    return orig, cor, edits


def edit_key(edit):
    return (edit.o_start, edit.o_end, edit.c_str)


def token_edit_ratio(orig_doc, edits) -> float:
    """Fraction of source tokens touched by edits (insertions count as 1 token)."""
    n_toks = len(orig_doc)
    if n_toks == 0:
        return 0.0
    touched = sum(max(1, e.o_end - e.o_start) for e in edits)
    return touched / n_toks


def compute_prf(tp: int, fp: int, fn: int, beta: float = 0.5):
    precision = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    b2 = beta**2
    denom = b2 * precision + recall
    f_beta = ((1 + b2) * precision * recall / denom) if denom > 0 else 0.0
    return precision, recall, f_beta


def best_reference_match(pred_edits, ref_edit_lists):
    """Select the reference that maximizes sentence-level F0.5 (standard multi-ref GEC)."""
    pred_map = {edit_key(e): e for e in pred_edits}
    pred_set = set(pred_map.keys())

    best = None
    for ref_edits in ref_edit_lists:
        ref_map = {edit_key(e): e for e in ref_edits}
        ref_set = set(ref_map.keys())

        tp_keys = pred_set & ref_set
        fp_keys = pred_set - ref_set
        fn_keys = ref_set - pred_set

        _, _, f05 = compute_prf(len(tp_keys), len(fp_keys), len(fn_keys))
        candidate = (f05, len(tp_keys), -len(fp_keys), ref_edits, tp_keys, fp_keys, fn_keys, pred_map, ref_map)
        if best is None or candidate[:3] > best[:3]:
            best = candidate

    return best


def evaluate(gold_rows, pred_by_id, show_errors: int = 5):
    annotator = errant.load("en")

    overall = {"tp": 0, "fp": 0, "fn": 0, "id_tot": 0, "id_ok": 0, "pred_ratios": [], "gold_ratios": []}
    by_mode = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "id_tot": 0, "id_ok": 0, "pred_ratios": [], "gold_ratios": []})
    by_errant_cat = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    fp_examples = []

    for row in gold_rows:
        rid = row["id"]
        mode = row["mode"]
        orig_text = row["orig"]
        refs = row["refs"]
        is_identity = row.get("is_identity", False)

        if rid not in pred_by_id:
            raise KeyError(f"Missing prediction for id={rid}")
        pred_text = pred_by_id[rid]

        orig_doc, _, pred_edits = extract_edits(annotator, orig_text, pred_text)
        ref_edit_lists = [extract_edits(annotator, orig_text, r)[2] for r in refs]

        _, _, _, best_ref_edits, tp_keys, fp_keys, fn_keys, pred_map, ref_map = best_reference_match(
            pred_edits, ref_edit_lists
        )

        tp, fp, fn = len(tp_keys), len(fp_keys), len(fn_keys)
        for bucket in (overall, by_mode[mode]):
            bucket["tp"] += tp
            bucket["fp"] += fp
            bucket["fn"] += fn
            if is_identity:
                bucket["id_tot"] += 1
                if len(pred_edits) == 0:
                    bucket["id_ok"] += 1
            else:
                bucket["pred_ratios"].append(token_edit_ratio(orig_doc, pred_edits))
                bucket["gold_ratios"].append(token_edit_ratio(orig_doc, best_ref_edits))

        for k in tp_keys:
            by_errant_cat[ref_map[k].type]["tp"] += 1
        for k in fp_keys:
            by_errant_cat[pred_map[k].type]["fp"] += 1
        for k in fn_keys:
            by_errant_cat[ref_map[k].type]["fn"] += 1

        if fp > 0:
            fp_examples.append((fp, rid, mode, orig_text, pred_text, refs[0]))

    def fmt_bucket(name, b):
        p, r, f05 = compute_prf(b["tp"], b["fp"], b["fn"])
        id_rate = (b["id_ok"] / b["id_tot"]) if b["id_tot"] else 1.0
        pred_ratio = sum(b["pred_ratios"]) / len(b["pred_ratios"]) if b["pred_ratios"] else 0.0
        gold_ratio = sum(b["gold_ratios"]) / len(b["gold_ratios"]) if b["gold_ratios"] else 0.0
        return (
            f"{name:<14} | TP={b['tp']:>3} FP={b['fp']:>3} FN={b['fn']:>3} | "
            f"P={p:.3f} R={r:.3f} F0.5={f05:.3f} | "
            f"ID={b['id_ok']}/{b['id_tot']} ({id_rate:>4.0%}) | "
            f"EditRatio={pred_ratio:.2f} (gold {gold_ratio:.2f})"
        )

    print("=" * 108)
    print("SUMMARY")
    print("=" * 108)
    print(fmt_bucket("OVERALL", overall))
    print("-" * 108)
    for mode in sorted(by_mode.keys()):
        print(fmt_bucket(mode, by_mode[mode]))

    print("\n" + "=" * 108)
    print("TOP ERRANT CATEGORIES (BY GOLD COUNT)")
    print("=" * 108)
    sorted_cats = sorted(by_errant_cat.items(), key=lambda kv: kv[1]["tp"] + kv[1]["fn"], reverse=True)
    for cat, counts in sorted_cats[:15]:
        p, r, f05 = compute_prf(counts["tp"], counts["fp"], counts["fn"])
        gold_n = counts["tp"] + counts["fn"]
        print(f"  {cat:<16} | gold={gold_n:>3} | TP={counts['tp']:>3} FP={counts['fp']:>3} FN={counts['fn']:>3} | P={p:.3f} R={r:.3f} F0.5={f05:.3f}")

    if show_errors > 0 and fp_examples:
        print("\n" + "=" * 108)
        print(f"WORST FALSE POSITIVES (TOP {min(show_errors, len(fp_examples))})")
        print("=" * 108)
        fp_examples.sort(key=lambda x: x[0], reverse=True)
        for fp, rid, mode, orig, pred, ref in fp_examples[:show_errors]:
            print(f"\n[{rid}] {mode} (FP={fp})")
            print(f"  Orig: {orig}")
            print(f"  Pred: {pred}")
            print(f"  Gold: {ref}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate minimal-edit writing models.")
    parser.add_argument("--gold", type=Path, required=True, help="Path to gold JSONL benchmark.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--pred", type=Path, help="Path to predictions JSONL ({id, pred}).")
    group.add_argument("--baseline", choices=["oracle", "identity"], help="Run a built-in sanity baseline.")
    parser.add_argument("--show-errors", type=int, default=5, help="Number of worst FP examples to print.")
    args = parser.parse_args()

    gold_rows = load_jsonl(args.gold)
    if args.baseline == "oracle":
        pred_by_id = {r["id"]: r["refs"][0] for r in gold_rows}
    elif args.baseline == "identity":
        pred_by_id = {r["id"]: r["orig"] for r in gold_rows}
    else:
        pred_rows = load_jsonl(args.pred)
        pred_by_id = {r["id"]: r["pred"] for r in pred_rows}

    evaluate(gold_rows, pred_by_id, show_errors=args.show_errors)


if __name__ == "__main__":
    main()

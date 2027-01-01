"""
Hands-on Phase 1 walkthrough of ERRANT alignment, M2 formatting, and F0.5 scoring.
"""

import errant


EXAMPLES = [
    {
        "label": "Grammar (SVA + preposition)",
        "orig": "She go to the office at Monday.",
        "gold": "She goes to the office on Monday.",
        "model_a": "She goes to the office on Monday.",
        "model_b": "She goes to the office on Monday.",
    },
    {
        "label": "Determiner + spelling",
        "orig": "I bought new computr yesterday.",
        "gold": "I bought a new computer yesterday.",
        "model_a": "I bought a new computer yesterday.",
        "model_b": "Yesterday, I purchased a new computer.",
    },
    {
        "label": "Lexical collocation",
        "orig": "We need to make a research about this topic.",
        "gold": "We need to conduct research on this topic.",
        "model_a": "We need to make research on this topic.",
        "model_b": "We must conduct thorough research on this subject.",
    },
    {
        "label": "Conciseness",
        "orig": "Due to the fact that the server crashed, we lost data.",
        "gold": "Because the server crashed, we lost data.",
        "model_a": "Because the server crashed, we lost data.",
        "model_b": "Since the server experienced a crash, data was lost.",
    },
    {
        "label": "Identity (already clean)",
        "orig": "The model predicts token-level edits in one pass.",
        "gold": "The model predicts token-level edits in one pass.",
        "model_a": "The model predicts token-level edits in one pass.",
        "model_b": "The model generates token-level modifications in a single pass.",
    },
]


def extract_edits(annotator, orig_text: str, cor_text: str):
    orig = annotator.parse(orig_text, tokenise=True)
    cor = annotator.parse(cor_text, tokenise=True)
    return orig, cor, annotator.annotate(orig, cor)


def edit_key(edit):
    return (edit.o_start, edit.o_end, edit.c_str)


def compute_f05(tp: int, fp: int, fn: int):
    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    beta = 0.5
    denom = (beta**2) * precision + recall
    f05 = ((1 + beta**2) * precision * recall / denom) if denom > 0 else 0.0
    return precision, recall, f05


def main():
    annotator = errant.load("en")

    print("=" * 72)
    print("PART 1: ERRANT ALIGNMENT, ERROR TAGS, AND M2 FORMAT")
    print("=" * 72)

    gold_edits_by_example = []
    for i, ex in enumerate(EXAMPLES, start=1):
        orig, _, edits = extract_edits(annotator, ex["orig"], ex["gold"])
        gold_edits_by_example.append(edits)

        print(f"\n[{i}] {ex['label']}")
        print(f"  Orig: {ex['orig']}")
        print(f"  Gold: {ex['gold']}")
        print("  M2 block:")
        print(f"    S {' '.join(tok.text for tok in orig)}")
        if not edits:
            print("    A -1 -1|||noop|||-NONE-|||REQUIRED|||-NONE-|||0")
        else:
            for e in edits:
                print(f"    {e.to_m2(id=0)}")
                print(f"      -> span [{e.o_start}:{e.o_end}] '{e.o_str}' -> '{e.c_str}' ({e.type})")

    print("\n" + "=" * 72)
    print("PART 2: F0.5 COMPARISON (MINIMAL-EDIT MODEL vs OVER-EAGER REWRITER)")
    print("=" * 72)

    for model_key, model_name in [
        ("model_a", "Model A (Minimal-edit)"),
        ("model_b", "Model B (Over-eager LLM rewriter)"),
    ]:
        tp = fp = fn = 0
        identity_total = 0
        identity_preserved = 0

        for ex, gold_edits in zip(EXAMPLES, gold_edits_by_example):
            _, _, pred_edits = extract_edits(annotator, ex["orig"], ex[model_key])

            gold_set = {edit_key(e) for e in gold_edits}
            pred_set = {edit_key(e) for e in pred_edits}

            tp += len(gold_set & pred_set)
            fp += len(pred_set - gold_set)
            fn += len(gold_set - pred_set)

            if not gold_edits:
                identity_total += 1
                if not pred_edits:
                    identity_preserved += 1

        p, r, f05 = compute_f05(tp, fp, fn)
        id_rate = identity_preserved / identity_total if identity_total else 1.0
        print(f"\n{model_name}:")
        print(f"  TP={tp}, FP={fp}, FN={fn}")
        print(f"  Precision={p:.3f}, Recall={r:.3f}, F0.5={f05:.3f}")
        print(f"  Identity preservation={identity_preserved}/{identity_total} ({id_rate:.0%})")


if __name__ == "__main__":
    main()

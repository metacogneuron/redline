"""
Verify Phase 5 PostProcessor on synthetic guardrail cases and real baseline predictions.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.postprocess import PostProcessor


UNIT_CASES = [
    {
        "name": "Normal grammar edits accepted with character spans",
        "mode": "<grammar>",
        "orig": "She go to the office at Monday.",
        "pred": "She goes to the office on Monday.",
    },
    {
        "name": "Meaning flip blocked (Flan-T5 real failure)",
        "mode": "<clarity>",
        "orig": "The error log was reviewed and the timeout was increased by the engineer.",
        "pred": "The timeout was reduced by the engineer.",
    },
    {
        "name": "Meaning flip blocked (double negation inversion)",
        "mode": "<clarity>",
        "orig": "It is not unlikely that the patch will fail to prevent the crash.",
        "pred": "It is not likely that the patch will fail to prevent the crash.",
    },
    {
        "name": "Protected metric/citation kept while valid grammar fix accepted",
        "mode": "<grammar>",
        "orig": "In [12], the F0.5 score were 0.87 after 2 epochs.",
        "pred": "In [13], the F0.6 score was 0.87 after 2 epochs.",
    },
    {
        "name": "Runaway hallucinated rewrite rejected by edit budget",
        "mode": "<academic>",
        "orig": "Only a tiny bit of the data contained formatting errors.",
        "pred": "The data was readable.",
    },
]


def main():
    pp = PostProcessor()

    print("=" * 78)
    print("UNIT TESTS: GUARDRAILS & CHARACTER-SPAN SUGGESTIONS")
    print("=" * 78)
    for case in UNIT_CASES:
        res = pp.process(case["orig"], case["pred"], mode=case["mode"])
        print(f"\n[{case['name']}] ({case['mode']})")
        print(f"  Orig:     {res['orig']}")
        print(f"  Raw pred: {res['raw_pred']}")
        print(f"  Filtered: {res['filtered_text']}")
        for s in res["suggestions"]:
            status = "ACCEPT" if s["accepted"] else f"REJECT ({s['reject_reason']})"
            print(
                f"    [{status}] chars[{s['char_start']}:{s['char_end']}] "
                f"'{s['orig_text']}' -> '{s['replacement']}' | {s['label']} ({s['errant_tag']})"
            )

    # Run filter over real Flan-T5 baseline predictions to see how many risky edits it catches.
    root = Path(__file__).resolve().parents[1]
    gold_path = root / "data" / "diagnostic_v1.jsonl"
    flan_path = root / "eval" / "preds_flan_t5_base.jsonl"
    if gold_path.exists() and flan_path.exists():
        gold_by_id = {json.loads(l)["id"]: json.loads(l) for l in gold_path.read_text(encoding="utf-8").splitlines() if l.strip()}
        preds = [json.loads(l) for l in flan_path.read_text(encoding="utf-8").splitlines() if l.strip()]

        rejected_edits = 0
        total_edits = 0
        filtered_out = root / "eval" / "preds_flan_t5_base_filtered.jsonl"
        with filtered_out.open("w", encoding="utf-8") as f:
            for p in preds:
                g = gold_by_id[p["id"]]
                res = pp.process(g["orig"], p["pred"], mode=g["mode"])
                for s in res["suggestions"]:
                    total_edits += 1
                    if not s["accepted"]:
                        rejected_edits += 1
                f.write(json.dumps({"id": p["id"], "pred": res["filtered_text"]}, ensure_ascii=False) + "\n")

        print("\n" + "=" * 78)
        print(f"REAL BASELINE CHECK (flan-t5-base): blocked {rejected_edits}/{total_edits} risky edits")
        print(f"Saved filtered predictions to {filtered_out}")
        print("=" * 78)


if __name__ == "__main__":
    main()

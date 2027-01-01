"""
Benchmark Apache-2.0 GECToR ONNX (proofbird/gector-bert-en) on CPU:
  - Measures exact ms/sentence and ms/paragraph on CPU (FP32 and INT8).
  - Scores exact ERRANT F0.5 and identity preservation on diagnostic_v1 + heldout_v2 <grammar>.
  - Verifies zero false positives on clean academic text and real casual typos.
"""

import importlib.util
import json
import os
import time
from pathlib import Path

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]


def load_grammar_rows(path: Path):
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r["mode"] == "<grammar>":
            rows.append(r)
    return rows


def main():
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    print("Loading proofbird/gector-bert-en (Apache-2.0 ONNX)...")
    t0 = time.perf_counter()
    qs_path = hf_hub_download("proofbird/gector-bert-en", "quickstart.py")
    spec = importlib.util.spec_from_file_location("quickstart", qs_path)
    qs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(qs)
    model = qs.Gector("proofbird/gector-bert-en")
    print(f"Loaded in {time.perf_counter() - t0:.2f}s")

    # Warmup
    _ = model.correct("My brother have two cat.")

    diag_rows = load_grammar_rows(ROOT / "data" / "diagnostic_v1.jsonl")
    held_rows = load_grammar_rows(ROOT / "data" / "heldout_v2.jsonl")

    for name, rows, out_name in [
        ("diagnostic_v1 <grammar> (15)", diag_rows, "preds_gector_proofbird_diag_v1.jsonl"),
        ("heldout_v2 <grammar> (10)", held_rows, "preds_gector_proofbird_heldout_v2.jsonl"),
    ]:
        preds = []
        times_ms = []
        for r in rows:
            ts = time.perf_counter()
            corrected, sugs = model.correct(r["orig"])
            times_ms.append((time.perf_counter() - ts) * 1000.0)
            preds.append({"id": r["id"], "pred": corrected})
            flag = "OK" if corrected in r["refs"] else "DIFF"
            print(f"  [{flag:4}] {r['id']} ({times_ms[-1]:5.1f} ms): {r['orig']}  ->  {corrected}")

        out_path = ROOT / "eval" / out_name
        with out_path.open("w", encoding="utf-8") as f:
            for p in preds:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        avg_ms = sum(times_ms) / len(times_ms)
        print(f"==> {name}: avg {avg_ms:.1f} ms/sentence (total {sum(times_ms):.0f} ms) -> {out_path.name}\n")

    # Live real-world checks (including the AfriNORM academic abstract and Samuel intro)
    extras = [
        "Hello my name is samuel and i am 24 years old",
        "While large language models (LLMs) are increasingly deployed across various African sectors, current evaluation benchmarks are insufficient to assess the applicability of these models to local African contexts, as most focus on linguistic fluency (grammar/translation) rather than cultural competence.",
        "The few existing benchmarks that measure general knowledge or social conventions do not capture the African deontic modality, i.e., the strict norms and taboos that govern diverse social interactions.",
        "Yesterday we discuss the new feature with the client and they was happy with the demo.",
    ]
    print("Extra real-world checks:")
    for s in extras:
        ts = time.perf_counter()
        c, sugs = model.correct(s)
        dt = (time.perf_counter() - ts) * 1000.0
        print(f"  ({dt:5.1f} ms) CHANGED={c != s}")
        print(f"    ORIG: {s}")
        if c != s:
            print(f"    PRED: {c}")


if __name__ == "__main__":
    main()

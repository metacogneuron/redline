"""Score Engine 1 (SymSpell + Rules) + Engine 2 (Redline-GECToR INT8 ONNX) on grammar benchmarks and measure CPU speed."""

import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.suite_pipeline import RedlineSuite


def apply_sugs(text: str, sugs: list) -> str:
    out = text
    for s in sorted(sugs, key=lambda x: (x["char_start"], x["char_end"]), reverse=True):
        cs, ce, repl = s["char_start"], s["char_end"], s["replacement"]
        if cs == ce and repl and repl not in ",.;:!?":
            if cs < len(out) and not out[cs].isspace():
                repl = repl + " "
        elif repl == "":
            if ce < len(out) and out[ce] == " " and (cs == 0 or out[cs - 1] == " "):
                ce += 1
            elif cs > 0 and out[cs - 1] == " ":
                cs -= 1
        out = out[:cs] + repl + out[ce:]
    return " ".join(out.split())


def main():
    suite = RedlineSuite(ROOT / "models")
    print("Loaded engines:", suite.loaded_status())
    _ = suite.check_instant("Warmup sentence for ONNX Runtime.", mode="standard")

    for name, src_path, out_name in [
        ("diagnostic_v1 <grammar>", ROOT / "data" / "diagnostic_v1.jsonl", "preds_suite_e1e2_diag_v1.jsonl"),
        ("heldout_v2 <grammar>", ROOT / "data" / "heldout_v2.jsonl", "preds_suite_e1e2_heldout_v2.jsonl"),
    ]:
        rows = [json.loads(l) for l in src_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        g_rows = [r for r in rows if r["mode"] == "<grammar>"]
        preds = []
        times_ms = []
        for r in g_rows:
            t0 = time.perf_counter()
            # Run Engine 1 correctness (spelling/contractions) first, then Engine 2 GECToR
            r_sugs = [s.to_dict() for s in suite.rules.analyze(r["orig"], mode="standard") if s.ui_group == "correctness"]
            step1 = apply_sugs(r["orig"], r_sugs) if r_sugs else r["orig"]
            step2 = suite.gector.correct(step1)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
            preds.append({"id": r["id"], "pred": step2})
        out_path = ROOT / "eval" / out_name
        with out_path.open("w", encoding="utf-8") as f:
            for p in preds:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        print(f"{name}: avg {sum(times_ms)/len(times_ms):.1f} ms/sentence (total {sum(times_ms):.0f} ms) -> {out_path.name}")

    # Full 4-engine test on AfriNORM academic abstract (255 words) + Samuel intro + mixed paragraph
    abstract = (
        "While large language models (LLMs) are increasingly deployed across various African sectors, "
        "current evaluation benchmarks are insufficient to assess the applicability of these models "
        "to local African contexts, as most focus on linguistic fluency (grammar/translation) rather "
        "than cultural competence. The few existing benchmarks that measure general knowledge or "
        "social conventions do not capture the African deontic modality, i.e., the strict norms and "
        "taboos that govern diverse social interactions. In this paper, we introduce AfriNORM, a "
        "scenario-based, multiple-choice question dataset designed to measure and diagnose the "
        "normative reasoning limitations of LLMs when applied to African sociocultural contexts, "
        "with a focus on Hausa, Yorùbá and Igbo cultures."
    )
    res_ab = suite.check_instant(abstract, mode="academic")
    print(f"\nAfriNORM abstract (110 words, academic, Engines 1-4): {res_ab['elapsed_ms']} ms | tone={res_ab['tone_label']} ({res_ab['formality_score']}) | edits={len(res_ab['suggestions'])}")
    for s in res_ab["suggestions"]:
        print("  ", s["engine"], s["label"], repr(s["orig_text"]), "->", repr(s["replacement"]))

    mixed = "Yesterday we discuss the new feature with the client and they was happy with the demo. She is a very good writer who always makes really nice articles for the company blog. Due to the fact that the server crashed, we didnt finish on time."
    res_m = suite.check_instant(mixed, mode="standard")
    print(f"\nMixed rough paragraph (46 words, standard, Engines 1-4): {res_m['elapsed_ms']} ms | tone={res_m['tone_label']} ({res_m['formality_score']}) | edits={len(res_m['suggestions'])}")
    for s in res_m["suggestions"]:
        print("  ", s["engine"], s["label"], repr(s["orig_text"]), "->", repr(s["replacement"]), s.get("alternatives", ""))


if __name__ == "__main__":
    main()

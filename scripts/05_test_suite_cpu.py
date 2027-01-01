"""Live CPU benchmark for the Redline Suite (all currently downloaded engines)."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.suite_pipeline import RedlineSuite


def main():
    suite = RedlineSuite(ROOT / "models")
    print("Loaded engines:", suite.loaded_status())

    tests = [
        ("standard", "She is a very good writer who always makes really nice articles for the company blog. People like reading her stuff because it is easy to get."),
        ("academic", "A lot of researchers have tried to fix this issue, but their methods don't work well on big datasets. In this paper, we look at a simpler way to get better results."),
        ("concise", "Due to the fact that the server experienced an unexpected crash at midnight, we were unable to complete the scheduled backup on time. At this point in time, the engineering team is currently in the process of investigating the root cause."),
        ("casual", "Please be advised that your request has been received and is currently undergoing review by the relevant department. We shall notify you upon completion."),
        ("academic", "Prior studies demonstrate that precision-weighted metrics correlate more strongly with human judgment than unweighted F1 scores."),
    ]
    # Warmup
    _ = suite.check_instant("This is a quick warmup sentence.", mode="standard")

    for mode, txt in tests:
        res = suite.check_instant(txt, mode=mode)
        print(f"\n[{mode}] {res['elapsed_ms']} ms | tone={res['tone_label']} ({res['formality_score']}) | {len(res['suggestions'])} edits:")
        for s in res["suggestions"]:
            alts = f" alts={s['alternatives']}" if s.get("alternatives") else ""
            print(f"  - ({s['engine']}) [{s['label']}] {s['orig_text']!r} -> {s['replacement']!r}{alts}")


if __name__ == "__main__":
    main()

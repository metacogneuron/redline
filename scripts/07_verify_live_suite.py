"""End-to-end live HTTPS verification of the deployed 5-Engine Redline Suite."""

import json
import os
import time
import urllib.request

BASE = os.environ.get("REDLINE_SERVER_URL", "http://127.0.0.1:8130").rstrip("/")


def post(path: str, payload: dict):
    t0 = time.perf_counter()
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.loads(r.read().decode("utf-8"))
    return data, int((time.perf_counter() - t0) * 1000)


def main():
    with urllib.request.urlopen(BASE + "/", timeout=15) as r:
        html = r.read().decode("utf-8")
        print("GET / ->", r.status, "| Suite UI:", "Redline Suite" in html)

    with urllib.request.urlopen(BASE + "/api/health", timeout=15) as r:
        print("GET /api/health ->", json.loads(r.read().decode("utf-8")))

    tests = [
        (
            "standard",
            "Yesterday we discuss the new feature with the client and they was happy. "
            "She is a very good writer who makes really nice articles. "
            "Due to the fact that the server crashed, we didnt finish on time.",
        ),
        (
            "academic",
            "A lot of researchers have tried to fix this issue, but their methods don't work well on big datasets. "
            "In this paper, we look at a simpler way to get better results.",
        ),
        (
            "concise",
            "Due to the fact that the server experienced an unexpected crash at midnight, "
            "we were unable to complete the scheduled backup on time. "
            "At this point in time, the team is currently in the process of investigating the past history.",
        ),
        (
            "casual",
            "Please be advised that your request has been received and is currently undergoing review by the relevant department. "
            "We shall notify you upon completion.",
        ),
        (
            "academic",
            "While large language models (LLMs) are increasingly deployed across various African sectors, "
            "current evaluation benchmarks are insufficient to assess the applicability of these models "
            "to local African contexts, as most focus on linguistic fluency (grammar/translation) rather "
            "than cultural competence. The few existing benchmarks that measure general knowledge or "
            "social conventions do not capture the African deontic modality, i.e., the strict norms and "
            "taboos that govern diverse social interactions. In this paper, we introduce AfriNORM, a "
            "scenario-based, multiple-choice question dataset designed to measure and diagnose the "
            "normative reasoning limitations of LLMs when applied to African sociocultural contexts, "
            "with a focus on Hausa, Yorùbá and Igbo cultures.",
        ),
    ]

    for mode, txt in tests:
        d, rtt = post("/api/check", {"text": txt, "mode": mode})
        print(
            f"\nPOST /api/check [{mode}] server={d['elapsed_ms']}ms (HTTPS RTT={rtt}ms) | "
            f"tone={d['tone_label']} ({d['formality_score']}) | edits={len(d['suggestions'])} | "
            f"flagged={len(d['flagged_for_rewrite'])}"
        )
        for s in d["suggestions"]:
            alts = f" alts={s['alternatives']}" if s.get("alternatives") else ""
            print(f"  - {s['engine']} | {s['label']} | {s['orig_text']!r} -> {s['replacement']!r}{alts}")

    for mode, txt in [
        ("fuse", "The server crashed at midnight. It was caused by a memory leak. The engineers fixed it by morning. No customer data was lost."),
        ("academic", "The paper talks about stuff like token alignment, reward shaping, and things that make training unstable."),
    ]:
        rw, rtt = post("/api/rewrite", {"text": txt, "mode": mode})
        print(f"\nPOST /api/rewrite [{mode}] server={rw['elapsed_ms']}ms (HTTPS RTT={rtt}ms) | changed={rw['changed']}")
        print("  ORIG:", rw["orig"])
        print("  REWR:", rw["rewritten"])


if __name__ == "__main__":
    main()

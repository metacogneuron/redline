"""
Phase 6: Redline — Minimal-Edit Writing Assistant FastAPI Server.

Routes requests to a local llama.cpp server running Qwen2.5-3B-Instruct (Q4_K_M)
with runtime LoRA hot-swapping:
  - <grammar>, <academic>    -> adapter id 0 (lora_adapter_v3_human)
  - <clarity>, <conciseness> -> adapter id 1 (lora_adapter_rlvr_v2)

Applies Phase 5 ERRANT alignment + deterministic guardrails (protected spans,
pronoun erasure, meaning-flip check, edit budget) and returns exact document-level
character offsets for the web editor UI.
"""

import json
import os
import re
import sys
import time
from pathlib import Path
from typing import List, Optional

import requests
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.postprocess import PostProcessor

LLAMA_URL = os.environ.get("LLAMA_SERVER_URL", "http://127.0.0.1:8131")

SYSTEM_PROMPT = (
    "You are an objective, minimal-edit writing assistant like Grammarly Pro. "
    "Apply ONLY the requested editing mode while preserving the author's original voice, "
    "meaning, and sentence structure as closely as possible. "
    "If the sentence already meets the standard for the requested mode, return it completely unchanged. "
    "Output ONLY the revised sentence with no explanation or quotes."
)

MODE_CONFIG = {
    "grammar": {
        "tag": "<grammar>",
        "adapter_id": 0,
        "adapter_name": "v3_human",
        "instruction": "Fix only objective grammar, spelling, punctuation, and clear collocation errors.",
    },
    "clarity": {
        "tag": "<clarity>",
        "adapter_id": 1,
        "adapter_name": "rlvr_v2",
        "instruction": "Improve clarity with minimal edits (fix ambiguous pronouns, buried verbs, or tangled clauses).",
    },
    "conciseness": {
        "tag": "<conciseness>",
        "adapter_id": 1,
        "adapter_name": "rlvr_v2",
        "instruction": "Remove wordiness and redundancy with minimal edits.",
    },
    "academic": {
        "tag": "<academic>",
        "adapter_id": 0,
        "adapter_name": "v3_human",
        "instruction": "Adjust casual phrasing to formal academic register with minimal edits.",
    },
}

app = FastAPI(title="Redline Writing Assistant")
STATIC_DIR = Path(__file__).resolve().parent / "static"
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

postprocessor = PostProcessor()


class CheckRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=6000)
    mode: str = Field("grammar", pattern="^(grammar|clarity|conciseness|academic)$")


def split_sentences_with_offsets(text: str) -> List[tuple]:
    """Split text into (sentence_str, start_char, end_char) preserving exact offsets."""
    spans = []
    # Split by paragraph breaks first so line structure is never merged across paragraphs.
    for para_match in re.finditer(r"[^\r\n]+", text):
        p_text = para_match.group(0)
        p_start = para_match.start()
        doc = postprocessor.annotator.nlp(p_text)
        for sent in doc.sents:
            raw = sent.text
            stripped = raw.strip()
            if not stripped:
                continue
            lead_ws = len(raw) - len(raw.lstrip())
            s_start = p_start + sent.start_char + lead_ws
            s_end = s_start + len(stripped)
            spans.append((stripped, s_start, s_end))
    return spans


def call_llama_edit(sentence: str, mode_key: str) -> str:
    cfg = MODE_CONFIG[mode_key]
    payload = {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"{cfg['instruction']}\n\nSentence: {sentence}"},
        ],
        "temperature": 0.0,
        "max_tokens": max(64, int(len(sentence.split()) * 2.2) + 24),
        "lora": [{"id": cfg["adapter_id"], "scale": 1.0}],
    }
    resp = requests.post(f"{LLAMA_URL}/v1/chat/completions", json=payload, timeout=90)
    resp.raise_for_status()
    data = resp.json()
    content = data["choices"][0]["message"]["content"].strip()
    if not content:
        return sentence
    return content.splitlines()[0].strip()


@app.get("/")
def index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/health")
def health():
    try:
        r = requests.get(f"{LLAMA_URL}/health", timeout=3)
        llama_ok = r.status_code == 200
    except Exception:
        llama_ok = False
    return {"status": "ok" if llama_ok else "degraded", "llama_server": llama_ok}


@app.post("/api/check")
def check_text(req: CheckRequest):
    t0 = time.time()
    cfg = MODE_CONFIG[req.mode]
    sent_spans = split_sentences_with_offsets(req.text)
    if not sent_spans:
        return {
            "mode": req.mode,
            "adapter": cfg["adapter_name"],
            "suggestions": [],
            "blocked_count": 0,
            "voice_preserved": 1.0,
            "elapsed_ms": 0,
        }

    all_suggestions = []
    blocked_count = 0
    total_tokens = 0
    touched_tokens = 0

    for idx, (sent_text, s_start, s_end) in enumerate(sent_spans):
        # Skip very short fragments (1-2 words) that lack sentence context.
        if len(sent_text.split()) < 3:
            total_tokens += len(sent_text.split())
            continue
        try:
            raw_pred = call_llama_edit(sent_text, req.mode)
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Model inference failed: {exc}")

        res = postprocessor.process(sent_text, raw_pred, mode=cfg["tag"])
        sent_toks = max(1, len(sent_text.split()))
        total_tokens += sent_toks

        for s_idx, sug in enumerate(res["suggestions"]):
            if not sug["accepted"]:
                blocked_count += 1
                continue
            touched_tokens += max(1, sug["tok_end"] - sug["tok_start"])
            all_suggestions.append(
                {
                    "id": f"s{idx}_{s_idx}",
                    "char_start": s_start + sug["char_start"],
                    "char_end": s_start + sug["char_end"],
                    "orig_text": sug["orig_text"],
                    "replacement": sug["replacement"],
                    "label": sug["label"],
                    "ui_group": sug["ui_group"],
                    "errant_tag": sug["errant_tag"],
                }
            )

    edit_ratio = min(1.0, touched_tokens / max(1, total_tokens))
    return {
        "mode": req.mode,
        "adapter": cfg["adapter_name"],
        "suggestions": all_suggestions,
        "blocked_count": blocked_count,
        "voice_preserved": round(1.0 - edit_ratio, 3),
        "elapsed_ms": int((time.time() - t0) * 1000),
    }


@app.post("/api/check-stream")
def check_text_stream(req: CheckRequest):
    """Stream suggestions sentence by sentence as NDJSON so long drafts show live progress."""
    cfg = MODE_CONFIG[req.mode]
    sent_spans = split_sentences_with_offsets(req.text)

    def event_stream():
        t0 = time.time()
        total = len(sent_spans)
        blocked_count = 0
        total_tokens = 0
        touched_tokens = 0

        yield json.dumps({"type": "start", "total": total, "mode": req.mode, "adapter": cfg["adapter_name"]}) + "\n"

        for idx, (sent_text, s_start, s_end) in enumerate(sent_spans):
            sent_suggestions = []
            if len(sent_text.split()) < 3:
                total_tokens += len(sent_text.split())
            else:
                try:
                    raw_pred = call_llama_edit(sent_text, req.mode)
                except Exception as exc:
                    yield json.dumps({"type": "error", "detail": f"Model inference failed: {exc}"}) + "\n"
                    return

                res = postprocessor.process(sent_text, raw_pred, mode=cfg["tag"])
                total_tokens += max(1, len(sent_text.split()))

                for s_idx, sug in enumerate(res["suggestions"]):
                    if not sug["accepted"]:
                        blocked_count += 1
                        continue
                    touched_tokens += max(1, sug["tok_end"] - sug["tok_start"])
                    sent_suggestions.append(
                        {
                            "id": f"s{idx}_{s_idx}",
                            "char_start": s_start + sug["char_start"],
                            "char_end": s_start + sug["char_end"],
                            "orig_text": sug["orig_text"],
                            "replacement": sug["replacement"],
                            "label": sug["label"],
                            "ui_group": sug["ui_group"],
                            "errant_tag": sug["errant_tag"],
                        }
                    )

            edit_ratio = min(1.0, touched_tokens / max(1, total_tokens))
            yield json.dumps(
                {
                    "type": "sentence",
                    "done": idx + 1,
                    "total": total,
                    "suggestions": sent_suggestions,
                    "blocked_count": blocked_count,
                    "voice_preserved": round(1.0 - edit_ratio, 3),
                    "elapsed_ms": int((time.time() - t0) * 1000),
                },
                ensure_ascii=False,
            ) + "\n"

        edit_ratio = min(1.0, touched_tokens / max(1, total_tokens))
        yield json.dumps(
            {
                "type": "done",
                "total": total,
                "blocked_count": blocked_count,
                "voice_preserved": round(1.0 - edit_ratio, 3),
                "elapsed_ms": int((time.time() - t0) * 1000),
            }
        ) + "\n"

    return StreamingResponse(event_stream(), media_type="application/x-ndjson")

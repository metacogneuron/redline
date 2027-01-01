"""
Redline Suite — CPU-Native 5-Engine FastAPI Server.

Runs five specialized CPU-native engines (ONNX Runtime INT8 + CTranslate2 INT8 + spaCy/SymSpell):
  - POST /api/check   : Instant pass (grammar, spelling, punctuation, idioms, passive voice,
                        conciseness, formality score, stronger synonyms, delivery, echoes, triage).
  - POST /api/rewrite : Selective Flan-T5-Base CTranslate2 INT8 structural rewrite.
  - GET  /api/health  : Reports loaded status of all engines and optional support link.
"""

import os
import sys
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.suite_pipeline import RedlineSuite

MODELS_DIR = Path(os.environ.get("REDLINE_MODELS_DIR", str(ROOT / "models")))
HF_REPO = os.environ.get("REDLINE_HF_REPO", "lazymonster/redline-suite")
AUTO_DOWNLOAD = os.environ.get("REDLINE_AUTO_DOWNLOAD", "0") == "1"
DONATE_URL = os.environ.get("REDLINE_DONATE_URL", "https://selar.com/showlove/metacogneuron").strip()
STATIC_DIR = Path(__file__).resolve().parent / "static"
WORD_ADDIN_DIR = ROOT / "integrations" / "word-addin"

app = FastAPI(title="Redline Writing Assistant")

# Allow browser extensions, Word Add-ins, and local tools to call the API cleanly.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
if WORD_ADDIN_DIR.exists():
    app.mount("/word", StaticFiles(directory=str(WORD_ADDIN_DIR), html=True), name="word_addin")

suite = RedlineSuite(MODELS_DIR, hf_repo=HF_REPO if AUTO_DOWNLOAD else None)


class CheckRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=12000)
    mode: str = Field("standard", pattern="^(standard|academic|concise|casual)$")


class RewriteRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2500)
    mode: str = Field("standard", pattern="^(standard|academic|concise|casual|fuse|split)$")


@app.get("/")
def index():
    suite_html = STATIC_DIR / "index_suite.html"
    if suite_html.exists():
        return FileResponse(str(suite_html))
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/health")
def health():
    status = suite.loaded_status()
    return {
        "status": "ok" if status["engine1_rules"] else "degraded",
        "engines": status,
        "architecture": "redline-suite-5engine-cpu",
        "donate_url": DONATE_URL,
    }


@app.post("/api/check")
def check_text(req: CheckRequest):
    try:
        return suite.check_instant(req.text, mode=req.mode)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Check failed: {exc}")


@app.post("/api/rewrite")
def rewrite_text(req: RewriteRequest):
    try:
        return suite.rewrite_span(req.text, mode=req.mode)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Rewrite failed: {exc}")

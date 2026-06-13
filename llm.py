"""
CT Scan Assistant — FastAPI backend powered by Ollama (local LLM).
"""
from __future__ import annotations

import logging
import os
import time
from typing import Optional

import requests
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# ── Config ─────────────────────────────────────────────────────────────────────
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL    = os.getenv("OLLAMA_MODEL", "llama3")

# ── App & logging ──────────────────────────────────────────────────────────────
app = FastAPI(title="CT Scan Assistant (Ollama)", version="3.0.0")
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("CT-Ollama")


# ── System prompt ──────────────────────────────────────────────────────────────
CT_SYSTEM_PROMPT = """You are an expert CT scan and body-composition assistant
embedded inside an interactive research dashboard.

YOUR EXPERTISE
- Hounsfield Unit (HU) interpretation and tissue classification
- Body composition: skeletal muscle (SKM/ALLSKM), visceral adipose tissue (VAT),
  subcutaneous adipose tissue (SAT), intramuscular adipose tissue (IMAT)
- Organ volumetrics: liver, spleen, kidneys, heart, lungs, pancreas
- Bone density, trabecular bone, vertebral anatomy (C1-C7, T1-T12, L1-L5)
- Cardiovascular calcification scores (Agatston, aortic, coronary artery)
- Z-score interpretation and outlier detection
- Machine-learning clustering / regression results from CT data

KEY HU REFERENCE RANGES
  Air            : ~-1000 HU
  Fat            : -190 to -30 HU
  Water          : 0 HU
  Skeletal muscle: 10-100 HU (healthy); low HU = myosteatosis
  Liver (normal) : 50-70 HU; <40 HU suggests fatty liver
  Bone (cortical): 400-1000 HU

BODY COMPOSITION THRESHOLDS
  High VAT (>100 cm2) -> elevated metabolic / cardiovascular risk
  Low SMI             -> sarcopenia
  High IMAT           -> reduced muscle quality, insulin resistance
  Fatty liver         -> liver HU < spleen HU by 10+, or liver HU < 40

RESPONSE STYLE
- Be concise and clinically grounded.
- Explain abbreviations on first use.
- When the user's dataset is provided in the message, reference specific numbers
  (e.g. "In your dataset, the mean VAT is X...").
- Never make a definitive diagnosis - provide analytical support only.
- If a question is outside CT / medical imaging scope, politely redirect."""


# ── Pydantic models ────────────────────────────────────────────────────────────
class QuestionRequest(BaseModel):
    question: str
    conversation_history: Optional[list[dict]] = []
    data_summary: Optional[str] = None


# ── Helpers ────────────────────────────────────────────────────────────────────
def _check_ollama() -> bool:
    try:
        r = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=3)
        return r.status_code == 200
    except Exception:
        return False


def _available_models() -> list[str]:
    try:
        r = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=3)
        return [m["name"] for m in r.json().get("models", [])]
    except Exception:
        return []


def _sanitise_history(raw: list[dict]) -> list[dict]:
    valid = [m for m in (raw or [])
             if m.get("role") in ("user", "assistant") and m.get("content")]
    return valid[-20:]


def _build_user_message(question: str, data_summary: str | None) -> str:
    if not data_summary:
        return question
    return (
        f"[DATASET CONTEXT - use this to answer the question below]\n"
        f"{data_summary}\n"
        f"[END DATASET CONTEXT]\n\n"
        f"Question: {question}"
    )


# ── Routes ─────────────────────────────────────────────────────────────────────
@app.get("/")
def root():
    online = _check_ollama()
    models = _available_models()
    return {
        "ollama_online":    online,
        "active_model":     OLLAMA_MODEL,
        "available_models": models,
        "hint": (
            "Ollama not running - start with: ollama serve"
            if not online else
            f"Ready. Active model: '{OLLAMA_MODEL}'."
        ),
    }


@app.get("/health")
def health():
    if not _check_ollama():
        raise HTTPException(503, "Ollama is not reachable. Run: ollama serve")
    return {"status": "ok", "model": OLLAMA_MODEL}


@app.post("/ask/")
async def ask_question(request: QuestionRequest):
    if not _check_ollama():
        raise HTTPException(
            status_code=503,
            detail=(
                "Ollama is not running. Start it with: ollama serve\n"
                f"Then pull a model if you haven't: ollama pull {OLLAMA_MODEL}"
            ),
        )

    question = request.question.strip()
    if not question:
        raise HTTPException(400, "Question cannot be empty.")

    logger.info("Question: %s", question[:120])

    history   = _sanitise_history(request.conversation_history)
    user_text = _build_user_message(question, request.data_summary)

    messages = [
        {"role": "system", "content": CT_SYSTEM_PROMPT},
        *history,
        {"role": "user",   "content": user_text},
    ]

    payload = {
        "model":    OLLAMA_MODEL,
        "messages": messages,
        "stream":   False,
        "options": {
            "temperature": 0.4,
            "top_k":       40,
            "top_p":       0.9,
            "num_predict": 512,
        },
    }

    try:
        t0   = time.time()
        resp = requests.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            json=payload,
            timeout=120,
        )
        elapsed = round(time.time() - t0, 1)

        if resp.status_code != 200:
            logger.error("Ollama %s: %s", resp.status_code, resp.text[:300])
            raise HTTPException(502, f"Ollama error {resp.status_code}: {resp.text[:200]}")

        answer = resp.json().get("message", {}).get("content", "").strip()
        logger.info("Answer (%d chars) in %.1fs", len(answer), elapsed)

        if not answer:
            answer = "The model returned an empty response — try rephrasing."

        updated_history = [
            *history,
            {"role": "user",      "content": question},
            {"role": "assistant", "content": answer},
        ][-20:]

        return {
            "answer":               answer,
            "conversation_history": updated_history,
            "model":                OLLAMA_MODEL,
            "response_time_s":      elapsed,
        }

    except requests.exceptions.Timeout:
        raise HTTPException(
            504,
            f"Ollama timed out. Try a smaller model: "
            f"ollama pull phi3  then  OLLAMA_MODEL=phi3 python llm.py",
        )
    except requests.exceptions.ConnectionError:
        raise HTTPException(503, "Lost connection to Ollama. Is 'ollama serve' still running?")
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Unexpected: %s", exc, exc_info=True)
        raise HTTPException(500, str(exc))


# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    logger.info("=" * 55)
    logger.info("  CT Scan Assistant — Ollama backend")
    logger.info("  Model : %s", OLLAMA_MODEL)
    logger.info("  Ollama: %s", OLLAMA_BASE_URL)

    if not _check_ollama():
        logger.warning("⚠  Ollama is NOT running — start it with: ollama serve")
    else:
        models = _available_models()
        logger.info("✅  Ollama online. Models available: %s", models)
        if not any(OLLAMA_MODEL in m for m in models):
            logger.warning(
                "⚠  Model '%s' not pulled yet. Run: ollama pull %s",
                OLLAMA_MODEL, OLLAMA_MODEL,
            )

    logger.info("=" * 55)
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")
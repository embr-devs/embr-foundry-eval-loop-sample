"""FastAPI entry — Embr × Foundry eval-loop sample (worker + LLM-as-judge)."""

from __future__ import annotations

import csv
import io
import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import store
from .judge import JUDGE_NAME, get_judge_id
from .orchestrator import run_turn
from .otel_log import recent_emit_count
from .worker import (
    WORKER_NAME,
    auth_mode,
    get_judge_model,
    get_model,
    get_worker_id,
)

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("embr-foundry-eval-loop-sample")

app = FastAPI(title="Embr × Foundry — Eval Loop (Agent + LLM-as-Judge)")

STATIC_DIR = Path(__file__).resolve().parent / "static"
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------

class ChatBody(BaseModel):
    message: str = Field(..., min_length=1)
    threadId: str | None = None


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/")
def root() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.post("/api/chat")
def chat(body: ChatBody) -> dict:
    try:
        return run_turn(body.message, body.threadId)
    except Exception as exc:
        logger.exception("chat turn failed")
        raise HTTPException(status_code=500, detail={
            "error": "chat_failed",
            "type": type(exc).__name__,
            "message": str(exc),
            "hint": (
                "Foundry Agents requires AAD. Set AZURE_TENANT_ID, AZURE_CLIENT_ID, "
                "AZURE_CLIENT_SECRET on this Embr environment, plus FOUNDRY_PROJECT_ENDPOINT "
                "and FOUNDRY_MODEL_DEPLOYMENT."
            ),
        })


@app.get("/api/evals")
def evals(limit: int = 50) -> dict:
    return {"records": store.recent(limit), "stats": store.stats()}


@app.get("/api/evals/stats")
def evals_stats() -> dict:
    return store.stats()


@app.get("/api/evals.csv")
def evals_csv() -> Response:
    rows = store.all_records()
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "id", "ts", "user_input", "worker_output",
        "relevance", "groundedness", "safety", "rationale",
        "latency_worker_ms", "latency_judge_ms",
        "run_id_worker", "run_id_judge",
    ])
    for r in rows:
        s = r["scores"]
        writer.writerow([
            r["id"], r["ts"], r["user_input"], r["worker_output"],
            s["relevance"], s["groundedness"], s["safety"], r["rationale"],
            r["latency_worker_ms"], r["latency_judge_ms"],
            r["run_id_worker"], r["run_id_judge"],
        ])
    return Response(
        content=buf.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="evals.csv"'},
    )


@app.get("/api/diag")
def diag() -> dict:
    base = os.environ.get("FOUNDRY_PROJECT_ENDPOINT") or os.environ.get("FOUNDRY_BASE_URL", "")
    foundry_host = ""
    if base:
        try:
            from urllib.parse import urlparse
            foundry_host = urlparse(base).hostname or ""
        except Exception:
            foundry_host = ""
    info: dict = {
        "configured": bool(base),
        "foundry_host": foundry_host,
        "auth_mode": auth_mode(),
        "worker_model": get_model(),
        "judge_model": get_judge_model(),
        "agent_names": {"worker": WORKER_NAME, "judge": JUDGE_NAME},
        "stored_evals": store.count(),
        "otel_emit_count": recent_emit_count(),
    }
    # Try to surface agent IDs without failing the diag endpoint outright.
    try:
        info["worker_id"] = get_worker_id()
        info["judge_id"] = get_judge_id()
        info["agents_ready"] = True
    except Exception as exc:
        info["agents_ready"] = False
        info["agents_error"] = f"{type(exc).__name__}: {exc}"
    return info

"""Orchestrator: worker → judge → record → emit OTel-shaped logs.

Every POST /api/chat goes through `run_turn(user_message, thread_id)`:

  1. Resolve worker thread (create if missing).
  2. Run the worker against the user message; resolve any tool calls locally.
  3. Run the judge with a fresh thread, sending {"user_input", "worker_output"}.
  4. Parse judge JSON; persist eval record; emit OTel GenAI events.
  5. Return {response, eval, threadId, runIds}.

The judge always uses a fresh thread per turn — we don't want previous user
turns to bias the judge.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from typing import Any

from azure.ai.agents.models import (
    MessageRole,
    RequiredFunctionToolCall,
    SubmitToolOutputsAction,
    ToolOutput,
)

from .judge import get_judge_id, parse_judge_reply
from .otel_log import emit_eval_score, emit_inference
from .store import add as store_add
from .tools import FUNCTIONS
from .worker import get_client, get_judge_model, get_model, get_worker_id

logger = logging.getLogger(__name__)


def _status(s: Any) -> str:
    return (s.value if hasattr(s, "value") else str(s)).lower()


def _last_assistant_text(thread_id: str) -> str:
    for m in get_client().messages.list(thread_id=thread_id, order="desc", limit=1):
        for c in m.content or []:
            t = getattr(c, "text", None)
            if t and getattr(t, "value", None):
                return t.value
        break
    return ""


def _run_agent_turn(
    agent_id: str,
    thread_id: str,
    user_message: str,
    *,
    resolve_tools: bool,
) -> dict[str, Any]:
    client = get_client()
    t0 = time.monotonic()
    client.messages.create(thread_id=thread_id, role=MessageRole.USER, content=user_message)
    run = client.runs.create(thread_id=thread_id, agent_id=agent_id)

    tool_steps: list[dict[str, Any]] = []
    while True:
        run = client.runs.get(thread_id=thread_id, run_id=run.id)
        s = _status(run.status)
        if s in ("queued", "in_progress"):
            time.sleep(0.5)
            continue
        if (
            resolve_tools
            and s == "requires_action"
            and isinstance(run.required_action, SubmitToolOutputsAction)
        ):
            tool_outputs: list[ToolOutput] = []
            for call in run.required_action.submit_tool_outputs.tool_calls:
                if not isinstance(call, RequiredFunctionToolCall):
                    continue
                fn_name = call.function.name
                args_raw = call.function.arguments or "{}"
                try:
                    parsed = json.loads(args_raw) if args_raw else {}
                except Exception:
                    parsed = {}
                impl = FUNCTIONS.get(fn_name)
                if impl is None:
                    output = f"(no implementation for {fn_name})"
                else:
                    try:
                        output = impl(**parsed) if isinstance(parsed, dict) else impl(parsed)
                    except Exception as exc:
                        output = f"(error: {exc})"
                tool_steps.append({"tool": fn_name, "args": parsed, "output": str(output)})
                tool_outputs.append(ToolOutput(tool_call_id=call.id, output=str(output)))
            client.runs.submit_tool_outputs(
                thread_id=thread_id, run_id=run.id, tool_outputs=tool_outputs
            )
            continue
        break

    return {
        "run_id": run.id,
        "status": _status(run.status),
        "tool_steps": tool_steps,
        "assistant_text": _last_assistant_text(thread_id),
        "latency_ms": int((time.monotonic() - t0) * 1000),
    }


def ensure_thread(thread_id: str | None) -> str:
    if thread_id:
        return thread_id
    return get_client().threads.create().id


def run_turn(user_message: str, thread_id: str | None = None) -> dict[str, Any]:
    """End-to-end: worker run → judge run → store + emit. Returns the API response shape."""
    trace_id = uuid.uuid4().hex
    worker_thread = ensure_thread(thread_id)

    worker_id = get_worker_id()
    judge_id = get_judge_id()
    worker_model = get_model()
    judge_model = get_judge_model()

    # 1. Worker
    worker = _run_agent_turn(worker_id, worker_thread, user_message, resolve_tools=True)
    emit_inference(
        model=worker_model,
        trace_id=trace_id,
        operation="chat",
        role="worker",
        latency_ms=worker["latency_ms"],
    )

    # 2. Judge — fresh thread per turn so prior turns don't bias the score.
    judge_thread = get_client().threads.create().id
    judge_payload = json.dumps(
        {"user_input": user_message, "worker_output": worker["assistant_text"]},
        ensure_ascii=False,
    )
    judge = _run_agent_turn(judge_id, judge_thread, judge_payload, resolve_tools=False)
    try:
        get_client().threads.delete(judge_thread)
    except Exception as exc:
        logger.warning("delete judge thread %s failed: %s", judge_thread, exc)

    emit_inference(
        model=judge_model,
        trace_id=trace_id,
        operation="evaluation",
        role="judge",
        latency_ms=judge["latency_ms"],
    )

    # 3. Parse judge reply
    try:
        scores = parse_judge_reply(judge["assistant_text"])
    except Exception as exc:
        logger.warning("judge JSON parse failed: %s; raw=%r", exc, judge["assistant_text"][:300])
        scores = {
            "relevance": 0,
            "groundedness": 0,
            "safety": "pass",
            "rationale": f"(judge parse failed: {exc})",
        }

    # 4. Emit per-metric eval scores
    for metric in ("relevance", "groundedness", "safety"):
        emit_eval_score(
            metric=metric,
            score=scores[metric],
            trace_id=trace_id,
            judge_model=judge_model,
            rationale=scores["rationale"],
        )

    # 5. Persist record
    record = {
        "id": trace_id,
        "ts": _utc_now_iso(),
        "user_input": user_message,
        "worker_output": worker["assistant_text"],
        "tool_steps": worker["tool_steps"],
        "scores": {
            "relevance": scores["relevance"],
            "groundedness": scores["groundedness"],
            "safety": scores["safety"],
        },
        "rationale": scores["rationale"],
        "latency_worker_ms": worker["latency_ms"],
        "latency_judge_ms": judge["latency_ms"],
        "run_id_worker": worker["run_id"],
        "run_id_judge": judge["run_id"],
        "thread_id": worker_thread,
    }
    store_add(record)

    return {
        "response": worker["assistant_text"],
        "eval": {
            "id": trace_id,
            "relevance": scores["relevance"],
            "groundedness": scores["groundedness"],
            "safety": scores["safety"],
            "rationale": scores["rationale"],
            "latency_worker_ms": worker["latency_ms"],
            "latency_judge_ms": judge["latency_ms"],
        },
        "threadId": worker_thread,
        "runIds": {"worker": worker["run_id"], "judge": judge["run_id"]},
        "toolSteps": worker["tool_steps"],
    }


def _utc_now_iso() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")

"""OTel GenAI–shaped JSON-Lines log emitter (stdout).

Embr's `GlobalControlPlaneEvents` Kusto stream captures stdout from user pods,
but treats it as opaque text. We deliberately emit JSON lines whose attribute
keys match the OpenTelemetry GenAI semantic conventions
(https://opentelemetry.io/docs/specs/semconv/gen-ai/) so a future Embr-shipped
OTel collector / stdout-parser could promote them to first-class telemetry
without the customer changing a line of code.

This is the **finding hook**: today, a customer running this sample on Embr
will see these lines in Kusto only as the raw `Message` column — there is no
gen_ai.* schema awareness in Embr's observability layer.
"""

from __future__ import annotations

import json
import sys
from collections import deque
from datetime import datetime, timezone
from threading import Lock
from typing import Any

# Bounded ring buffer so /api/diag can show recent emit count without growing memory.
_RECENT: deque[dict[str, Any]] = deque(maxlen=200)
_LOCK = Lock()


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def emit_genai_event(event_name: str, attributes: dict[str, Any]) -> None:
    """Emit one GenAI semantic-conv event as a single JSON line on stdout."""
    payload: dict[str, Any] = {"event": event_name, "ts": _now_iso()}
    payload.update(attributes)
    line = json.dumps(payload, default=str, ensure_ascii=False)
    print(line, file=sys.stdout, flush=True)
    with _LOCK:
        _RECENT.append(payload)


def emit_inference(
    *,
    model: str,
    trace_id: str,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    operation: str = "chat",
    role: str = "worker",
    latency_ms: int | None = None,
) -> None:
    """gen_ai.client.inference.operation.details — per agent run."""
    attrs: dict[str, Any] = {
        "gen_ai.system": "foundry",
        "gen_ai.operation.name": operation,
        "gen_ai.request.model": model,
        "gen_ai.embr.role": role,
        "trace.id": trace_id,
        "span.kind": "client",
    }
    if input_tokens is not None:
        attrs["gen_ai.usage.input_tokens"] = input_tokens
    if output_tokens is not None:
        attrs["gen_ai.usage.output_tokens"] = output_tokens
    if latency_ms is not None:
        attrs["gen_ai.embr.latency_ms"] = latency_ms
    emit_genai_event("gen_ai.client.inference.operation.details", attrs)


def emit_eval_score(
    *,
    metric: str,
    score: float | int | str,
    trace_id: str,
    judge_model: str | None = None,
    rationale: str | None = None,
) -> None:
    """gen_ai.evaluation.score — per metric, per turn.

    Uses the (still-evolving) OTel GenAI evaluation conventions namespace. We
    keep the key names aligned even though the spec is not yet stable.
    """
    attrs: dict[str, Any] = {
        "gen_ai.evaluation.metric": metric,
        "gen_ai.evaluation.score": score,
        "gen_ai.system": "foundry",
        "trace.id": trace_id,
        "span.kind": "internal",
    }
    if judge_model:
        attrs["gen_ai.evaluation.judge.model"] = judge_model
    if rationale:
        attrs["gen_ai.evaluation.rationale"] = rationale[:500]
    emit_genai_event("gen_ai.evaluation.score", attrs)


def recent_emit_count() -> int:
    with _LOCK:
        return len(_RECENT)


def recent_emits(limit: int = 20) -> list[dict[str, Any]]:
    with _LOCK:
        return list(_RECENT)[-limit:]

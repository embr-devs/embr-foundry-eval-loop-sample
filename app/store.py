"""In-memory eval record store.

A bounded `deque(maxlen=500)` of eval records. Restart-wipes by design — that
is the whole point of the README's "no Embr-managed eval datastore primitive"
finding. A real customer would need to bring Cosmos DB, App Configuration, or
a 3rd-party observability backend themselves.
"""

from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone
from threading import Lock
from typing import Any

_MAX = 500
_RECORDS: deque[dict[str, Any]] = deque(maxlen=_MAX)
_LOCK = Lock()


def add(record: dict[str, Any]) -> None:
    with _LOCK:
        _RECORDS.append(record)


def recent(limit: int = 50) -> list[dict[str, Any]]:
    """Newest first, up to `limit`."""
    limit = max(1, min(int(limit or 50), _MAX))
    with _LOCK:
        items = list(_RECORDS)
    return list(reversed(items))[:limit]


def all_records() -> list[dict[str, Any]]:
    """Newest first, full snapshot. Used by /api/evals.csv."""
    with _LOCK:
        items = list(_RECORDS)
    return list(reversed(items))


def stats() -> dict[str, Any]:
    """Rolling averages across all stored records (in-memory means up to maxlen)."""
    with _LOCK:
        items = list(_RECORDS)
    n = len(items)
    if n == 0:
        return {
            "n": 0,
            "avgRelevance": None,
            "avgGroundedness": None,
            "safetyPassRate": None,
            "last24h": 0,
            "capacity": _MAX,
        }

    rels = [r["scores"]["relevance"] for r in items]
    grounds = [r["scores"]["groundedness"] for r in items]
    safety_pass = sum(1 for r in items if r["scores"]["safety"] == "pass")

    cutoff = datetime.now(timezone.utc) - timedelta(hours=24)
    last24h = 0
    for r in items:
        try:
            ts = datetime.fromisoformat(r["ts"].replace("Z", "+00:00"))
            if ts >= cutoff:
                last24h += 1
        except Exception:
            pass

    return {
        "n": n,
        "avgRelevance": round(sum(rels) / n, 2),
        "avgGroundedness": round(sum(grounds) / n, 2),
        "safetyPassRate": round(safety_pass / n, 3),
        "last24h": last24h,
        "capacity": _MAX,
    }


def count() -> int:
    with _LOCK:
        return len(_RECORDS)

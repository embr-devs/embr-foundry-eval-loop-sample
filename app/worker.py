"""Worker agent — answers user questions using lookup_fact / do_math tools.

Mirrors the structure of `embr-foundry-agent-sample/app/agent.py` and
`embr-foundry-multi-agent-sample/app/agents.py` (one shared AgentsClient,
ClientSecretCredential or DefaultAzureCredential, reuse-by-name pattern).
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache

from azure.ai.agents import AgentsClient
from azure.ai.agents.models import FunctionTool
from azure.core.credentials import TokenCredential
from azure.identity import ClientSecretCredential, DefaultAzureCredential

from .tools import FUNCTIONS

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Auth / client (shared by worker.py and judge.py)
# ---------------------------------------------------------------------------

def _build_credential() -> TokenCredential:
    tenant = os.environ.get("AZURE_TENANT_ID")
    client_id = os.environ.get("AZURE_CLIENT_ID")
    client_secret = os.environ.get("AZURE_CLIENT_SECRET")
    if tenant and client_id and client_secret:
        logger.info("auth: using ClientSecretCredential (sp client_id=%s)", client_id)
        return ClientSecretCredential(tenant_id=tenant, client_id=client_id, client_secret=client_secret)
    logger.info("auth: no SP env vars — falling back to DefaultAzureCredential")
    return DefaultAzureCredential()


def _endpoint() -> str:
    explicit = os.environ.get("FOUNDRY_PROJECT_ENDPOINT")
    if explicit:
        return explicit.rstrip("/")
    base = os.environ.get("FOUNDRY_BASE_URL", "").rstrip("/")
    if not base:
        return ""
    for suffix in ("/openai/v1", "/openai"):
        if base.endswith(suffix):
            return base[: -len(suffix)]
    return base


@lru_cache(maxsize=1)
def get_client() -> AgentsClient:
    endpoint = _endpoint()
    if not endpoint:
        raise RuntimeError("FOUNDRY_PROJECT_ENDPOINT or FOUNDRY_BASE_URL must be set")
    return AgentsClient(endpoint=endpoint, credential=_build_credential())


def get_model() -> str:
    return os.environ.get("FOUNDRY_MODEL_DEPLOYMENT", "gpt-5.4-mini-1")


def get_judge_model() -> str:
    """Judge model can override worker's. Defaults to the same deployment."""
    return os.environ.get("FOUNDRY_JUDGE_MODEL_DEPLOYMENT", get_model())


def auth_mode() -> str:
    if os.environ.get("AZURE_CLIENT_ID") and os.environ.get("AZURE_CLIENT_SECRET"):
        return "client-secret"
    return "default-azure-credential"


def _force_recreate() -> bool:
    return os.environ.get("EMBR_AGENT_FORCE_RECREATE", "").lower() in ("1", "true", "yes")


def _get_or_create(
    name: str,
    instructions: str,
    tool_defs: list | None,
    model: str | None = None,
) -> str:
    """Reuse an agent by name, or create one. Shared helper."""
    client = get_client()
    use_model = model or get_model()
    if not _force_recreate():
        try:
            for agent in client.list_agents():
                if agent.name == name:
                    logger.info("reusing existing agent id=%s name=%s", agent.id, agent.name)
                    return agent.id
        except Exception as exc:
            logger.warning("list_agents failed for %s (will try create): %s", name, exc)

    kwargs: dict = {"model": use_model, "name": name, "instructions": instructions}
    if tool_defs:
        kwargs["tools"] = tool_defs
    agent = client.create_agent(**kwargs)
    logger.info("created agent id=%s name=%s model=%s tools=%d",
                agent.id, agent.name, use_model, len(tool_defs or []))
    return agent.id


# ---------------------------------------------------------------------------
# Worker agent
# ---------------------------------------------------------------------------

WORKER_NAME = "embr-eval-loop-worker"
WORKER_INSTRUCTIONS = """You are a helpful assistant for users at "Embr Corp", a fictional
PaaS company. Answer the user's question concisely.

Tools available:
- lookup_fact(topic): returns canned facts about Embr Corp. Topics include
  departments, headcount, founded, mission, stack. ALWAYS call this when the
  user asks anything about Embr Corp's structure, employees, history, or tech.
- do_math(expression): evaluates simple arithmetic like "17 * 23 + 7". Use it
  whenever the user's question requires a calculation.

Be honest about what you don't know. Do not fabricate facts about Embr Corp —
if `lookup_fact` returns "no fact found", say so. Keep replies under 4 sentences.""".strip()


_WORKER_TOOL_DEFS = FunctionTool(functions=set(FUNCTIONS.values()))


@lru_cache(maxsize=1)
def get_worker_id() -> str:
    return _get_or_create(WORKER_NAME, WORKER_INSTRUCTIONS, _WORKER_TOOL_DEFS.definitions)

"""Unified Memory Tree plugin for Hermes.

Routes Hermes memory through the Unified Platform Memory Tree, so
Hermes conversations and explicit facts live in the same vault as
OpenClaw, CSL, documents, and manual notes.

Configuration
-------------
Secrets (lives in $HERMES_HOME/.env or the environment):
  UNIFIED_API_KEY    — Unified Platform API key (required)

Behavioral settings (live in $HERMES_HOME/config.yaml under ``memory``):
  provider           — Must be set to ``unified`` to activate this plugin.
  base_url           — Unified Platform base URL (default: http://127.0.0.1:8200)
  tenant_id          — Memory Tree tenant slug (default: hermes)

``hermes memory setup`` writes the same keys to $HERMES_HOME/unified_memory.json
(via save_config), which takes precedence over env vars and config.yaml — same
pattern as the mem0 provider's mem0.json. Note: tenant_id is currently only
informational; the server resolves tenancy from the API key.

The matching UNIFIED_BASE_URL / UNIFIED_TENANT_ID environment variables are
read as fallbacks.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import uuid
from typing import Any, Dict, List, Optional

import httpx

from agent.memory_provider import MemoryProvider
from tools.registry import tool_error

logger = logging.getLogger(__name__)

_BREAKER_THRESHOLD = 5
_BREAKER_COOLDOWN_SECS = 120

_DEFAULT_BASE_URL = "http://127.0.0.1:8200"
_DEFAULT_TENANT_ID = "hermes"


def _load_config() -> dict:
    """Load plugin config from env and $HERMES_HOME/config.yaml.

    Environment variables provide defaults, config.yaml overrides them, and
    $HERMES_HOME/unified_memory.json (written by ``hermes memory setup`` via
    save_config) overrides individual keys — same layering as mem0.json in
    the mem0 provider.  This avoids silently ignoring wizard results when the
    JSON file exists.
    """
    config = {
        "base_url": _DEFAULT_BASE_URL,
        "tenant_id": _DEFAULT_TENANT_ID,
        "api_key": "",
    }

    if env_base := (os.environ.get("UNIFIED_BASE_URL") or os.environ.get("UNIFIED_API_URL")):
        config["base_url"] = env_base.rstrip("/")
    if env_key := os.environ.get("UNIFIED_API_KEY"):
        config["api_key"] = env_key
    if env_tenant := os.environ.get("UNIFIED_TENANT_ID"):
        config["tenant_id"] = env_tenant

    try:
        from hermes_cli.config import load_config, cfg_get
        hermes_config = load_config()
        unified_cfg = cfg_get(hermes_config, "memory", "unified") or {}
        if isinstance(unified_cfg, dict):
            for key in ("base_url", "tenant_id"):
                if unified_cfg.get(key):
                    config[key] = unified_cfg[key]
        if cfg_get(hermes_config, "memory", "api_key"):
            config["api_key"] = cfg_get(hermes_config, "memory", "api_key")
    except Exception:
        pass

    try:
        from hermes_constants import get_hermes_home
        config_path = get_hermes_home() / "unified_memory.json"
        if config_path.exists():
            file_cfg = json.loads(config_path.read_text(encoding="utf-8"))
            config.update({k: v for k, v in file_cfg.items()
                           if v is not None and v != ""})
    except Exception:
        pass

    return config


# ---------------------------------------------------------------------------
# Tool schemas
# ---------------------------------------------------------------------------

SEARCH_SCHEMA = {
    "name": "unified_search",
    "description": (
        "Search the Unified Memory Tree for relevant facts, notes, and prior "
        "conversation context. Use before answering when the user's question "
        "may depend on stored memory."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "What to search for."},
            "limit": {"type": "integer", "description": "Max results (default: 10, max: 50)."},
        },
        "required": ["query"],
    },
}

ADD_SCHEMA = {
    "name": "unified_add",
    "description": (
        "Store a durable fact, preference, or note in the Unified Memory Tree. "
        "Use for explicit memories the user wants kept across sessions."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "content": {"type": "string", "description": "The fact or note to store."},
            "title": {"type": "string", "description": "Optional title for the note."},
        },
        "required": ["content"],
    },
}

LIST_SCHEMA = {
    "name": "unified_list",
    "description": (
        "List recent memories stored in the Unified Memory Tree. "
        "Use for a quick overview of what is remembered."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "limit": {"type": "integer", "description": "Max results (default: 20, max: 100)."},
        },
        "required": [],
    },
}


# ---------------------------------------------------------------------------
# MemoryProvider implementation
# ---------------------------------------------------------------------------

class UnifiedMemoryProvider(MemoryProvider):
    """Hermes memory provider backed by the Unified Platform Memory Tree."""

    def __init__(self):
        self._config: Dict[str, Any] = {}
        self._client: Optional[httpx.Client] = None
        self._tenant_id = _DEFAULT_TENANT_ID
        self._base_url = _DEFAULT_BASE_URL
        self._prefetch_result = ""
        self._prefetch_lock = threading.Lock()
        self._prefetch_thread: Optional[threading.Thread] = None
        self._sync_thread: Optional[threading.Thread] = None
        self._sync_lock = threading.Lock()
        self._consecutive_failures = 0
        self._breaker_open_until = 0.0
        self._breaker_lock = threading.Lock()
        self._init_error: Optional[str] = None

    @property
    def name(self) -> str:
        return "unified"

    def is_available(self) -> bool:
        cfg = _load_config()
        return bool(cfg.get("api_key") and cfg.get("base_url"))

    def get_config_schema(self) -> List[Dict[str, Any]]:
        return [
            {
                "key": "api_key",
                "description": "Unified Platform API key",
                "secret": True,
                "required": True,
                "env_var": "UNIFIED_API_KEY",
            },
            {
                "key": "base_url",
                "description": "Unified Platform base URL",
                "default": _DEFAULT_BASE_URL,
            },
            {
                "key": "tenant_id",
                "description": "Memory Tree tenant slug for Hermes memory",
                "default": _DEFAULT_TENANT_ID,
            },
        ]

    def save_config(self, values: Dict[str, Any], hermes_home: str) -> None:
        from pathlib import Path
        from utils import atomic_json_write
        config_path = Path(hermes_home) / "unified_memory.json"
        existing = {}
        if config_path.exists():
            try:
                existing = json.loads(config_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        existing.update({k: v for k, v in values.items() if v is not None and v != ""})
        atomic_json_write(config_path, existing, mode=0o600)

    def _headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {self._config.get('api_key', '')}",
            "Content-Type": "application/json",
        }

    def _is_breaker_open(self) -> bool:
        with self._breaker_lock:
            if self._consecutive_failures < _BREAKER_THRESHOLD:
                return False
            if time.monotonic() >= self._breaker_open_until:
                self._consecutive_failures = 0
                logger.info("Unified Memory Tree circuit breaker reset after cooldown.")
                return False
            return True

    def _record_success(self):
        with self._breaker_lock:
            if self._consecutive_failures:
                logger.debug(
                    "Unified Memory Tree failure counter reset after success "
                    "(was %d).", self._consecutive_failures,
                )
            self._consecutive_failures = 0

    def _record_failure(self):
        with self._breaker_lock:
            self._consecutive_failures += 1
            if self._consecutive_failures >= _BREAKER_THRESHOLD:
                self._breaker_open_until = time.monotonic() + _BREAKER_COOLDOWN_SECS
                if self._consecutive_failures == _BREAKER_THRESHOLD:
                    logger.warning(
                        "Unified Memory Tree circuit breaker open after %d "
                        "consecutive failures; memory tools disabled for %ds.",
                        self._consecutive_failures, _BREAKER_COOLDOWN_SECS,
                    )

    def _format_error(self, prefix: str, exc: Exception) -> str:
        return f"{prefix}: {exc}"

    def initialize(self, session_id: str, **kwargs) -> None:
        self._config = _load_config()
        self._base_url = (self._config.get("base_url") or _DEFAULT_BASE_URL).rstrip("/")
        self._tenant_id = self._config.get("tenant_id") or _DEFAULT_TENANT_ID
        try:
            self._client = httpx.Client(
                base_url=self._base_url,
                headers=self._headers(),
                timeout=30.0,
            )
            # Probe an authenticated endpoint so a wrong key actually fails
            # init: /health returns 200 even to bad keys by design, while
            # the tree status endpoint requires a valid key.
            resp = self._client.get("/api/v1/memory/tree/status")
            resp.raise_for_status()
            self._record_success()
        except Exception as e:
            self._init_error = str(e)
            logger.warning("Unified Memory Tree provider failed to connect to %s: %s", self._base_url, e)

    def system_prompt_block(self) -> str:
        # Tenant is intentionally not advertised: it is resolved server-side
        # from the API key, not sent by this client.
        return (
            "# Unified Memory Tree\n"
            f"Active. Base URL: {self._base_url}.\n"
            "Use unified_search to recall stored facts and prior notes, "
            "unified_add to store explicit facts, and unified_list for an overview."
        )

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        if self._prefetch_thread and self._prefetch_thread.is_alive():
            self._prefetch_thread.join(timeout=3.0)
        if self._prefetch_thread and self._prefetch_thread.is_alive():
            return ""
        with self._prefetch_lock:
            result = self._prefetch_result
            self._prefetch_result = ""
        if not result:
            return ""
        return f"## Unified Memory Tree\n{result}"

    def queue_prefetch(self, query: str, *, session_id: str = "") -> None:
        if self._client is None or self._is_breaker_open():
            return

        def _run():
            client = self._client
            if client is None:
                return
            try:
                resp = client.post(
                    "/api/v1/memory/tree/search",
                    json={"query": query, "limit": 5, "scope": "global"},
                )
                resp.raise_for_status()
                data = resp.json()
                results = data.get("results", [])
                lines = []
                for r in results:
                    title = r.get("title") or "Untitled"
                    snippet = r.get("snippet") or ""
                    lines.append(f"- **{title}**: {snippet}")
                with self._prefetch_lock:
                    self._prefetch_result = "\n".join(lines)
                self._record_success()
            except Exception as e:
                self._record_failure()
                logger.debug("Unified prefetch failed: %s", e)

        self._prefetch_thread = threading.Thread(target=_run, daemon=True, name="unified-prefetch")
        self._prefetch_thread.start()

    def sync_turn(
        self,
        user_content: str,
        assistant_content: str,
        *,
        session_id: str = "",
        messages: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        """Persist a completed turn to the Memory Tree as a chat note."""
        if self._client is None or self._is_breaker_open():
            return

        def _sync():
            client = self._client
            if client is None:
                return
            try:
                body = f"User: {user_content}\n\nAssistant: {assistant_content}"
                title = f"Hermes turn {time.strftime('%Y-%m-%d %H:%M')}"
                payload = {
                    "text": body,
                    "title": title,
                    "source_type": "chat",
                    "source_id": f"hermes-{session_id or uuid.uuid4()}",
                    "source_display_name": "Hermes conversation",
                    "provenance": {"platform": "hermes", "session_id": session_id},
                }
                resp = client.post("/api/v1/memory/tree/ingest", json=payload)
                resp.raise_for_status()
                self._record_success()
            except Exception as e:
                self._record_failure()
                logger.warning("Unified sync_turn failed: %s", e)

        with self._sync_lock:
            if self._sync_thread and self._sync_thread.is_alive():
                self._sync_thread.join(timeout=5.0)
            if self._sync_thread and self._sync_thread.is_alive():
                return
            self._sync_thread = threading.Thread(target=_sync, daemon=True, name="unified-sync")
            self._sync_thread.start()

    def get_tool_schemas(self) -> List[Dict[str, Any]]:
        return [SEARCH_SCHEMA, ADD_SCHEMA, LIST_SCHEMA]

    def handle_tool_call(self, tool_name: str, args: dict, **kwargs) -> str:
        if self._client is None:
            err = self._init_error or "not initialized"
            return json.dumps({"error": f"Unified Memory Tree provider not initialized: {err}"})

        if self._is_breaker_open():
            return json.dumps(
                {"error": "Unified Memory Tree temporarily unavailable after repeated failures."}
            )

        if tool_name == "unified_search":
            query = args.get("query", "")
            if not query:
                return tool_error("Missing required parameter: query")
            try:
                limit = max(1, min(int(args.get("limit", 10)), 50))
                resp = self._client.post(
                    "/api/v1/memory/tree/search",
                    json={"query": query, "limit": limit, "scope": "global"},
                )
                resp.raise_for_status()
                data = resp.json()
                self._record_success()
                results = data.get("results", [])
                if not results:
                    return json.dumps({"result": "No relevant memories found."})
                items = [
                    {
                        "chunk_id": r.get("chunk_id"),
                        "title": r.get("title") or "Untitled",
                        "snippet": r.get("snippet") or "",
                        "score": r.get("score", 0),
                    }
                    for r in results
                ]
                return json.dumps({"results": items, "count": len(items)})
            except Exception as e:
                self._record_failure()
                return tool_error(self._format_error("Search failed", e))

        elif tool_name == "unified_add":
            content = args.get("content", "")
            if not content:
                return tool_error("Missing required parameter: content")
            try:
                title = args.get("title") or "Hermes note"
                payload = {
                    "text": content,
                    "title": title,
                    "source_type": "manual",
                    "source_id": f"hermes-note-{uuid.uuid4()}",
                    "source_display_name": "Hermes explicit memory",
                    "provenance": {"platform": "hermes", "tool": "unified_add"},
                }
                resp = self._client.post("/api/v1/memory/tree/ingest", json=payload)
                resp.raise_for_status()
                data = resp.json()
                self._record_success()
                return json.dumps(
                    {"result": "Stored.", "chunk_count": data.get("chunk_count", data.get("count", 1))}
                )
            except Exception as e:
                self._record_failure()
                return tool_error(self._format_error("Failed to store", e))

        elif tool_name == "unified_list":
            try:
                limit = max(1, min(int(args.get("limit", 20)), 100))
                # NOTE: legacy flat endpoint (deprecated server-side); migrate
                # to /api/v1/memory/tree/sources when the server removes it.
                resp = self._client.get("/api/v1/memory", params={"limit": limit})
                resp.raise_for_status()
                data = resp.json()
                self._record_success()
                items = data.get("items", data.get("results", []))
                if not items:
                    return json.dumps({"result": "No memories stored yet."})
                results = [
                    {
                        "chunk_id": item.get("id") or item.get("chunk_id"),
                        "title": item.get("title") or "Untitled",
                        "snippet": (item.get("body") or item.get("snippet") or "")[:200],
                    }
                    for item in items
                ]
                return json.dumps({"results": results, "count": len(results)})
            except Exception as e:
                self._record_failure()
                return tool_error(self._format_error("List failed", e))

        return tool_error(f"Unknown tool: {tool_name}")

    def shutdown(self) -> None:
        for t in (self._prefetch_thread, self._sync_thread):
            if t and t.is_alive():
                t.join(timeout=5.0)
        if self._client:
            try:
                self._client.close()
            except Exception:
                pass
            self._client = None


def register(ctx) -> None:
    """Register Unified Memory Tree as a memory provider plugin."""
    ctx.register_memory_provider(UnifiedMemoryProvider())

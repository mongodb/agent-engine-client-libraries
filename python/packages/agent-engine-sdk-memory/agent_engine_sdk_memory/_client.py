"""HTTP client for the Memory Server API.

Implements MemoryEngineProtocol by making HTTP calls to the memory server,
providing a clean HTTP interface to the standalone memory-server service.
"""

from __future__ import annotations

import logging
import warnings
from collections.abc import Callable, Mapping
from datetime import datetime
from typing import Any, cast

import httpx

from agent_engine_sdk_memory._transport import (
    is_missing_memory,
    malformed_body_as_server_error,
    raise_for_status,
)
from agent_engine_sdk_memory._wire import (
    custom_retrieve_body,
    custom_save_body,
    quote_path_segment,
    utc_iso,
)
from agent_engine_sdk_memory.errors import MemoryConnectionError
from agent_engine_sdk_memory.models import (
    ContextResponse,
    CreateEpisodicResult,
    CreateProceduralResult,
    CreateSemanticResult,
    CreateTaxonomicResult,
    CustomMemoryRetrieveResult,
    CustomMemorySaveResult,
    DeleteResult,
    FormatStyle,
    MemoryChunk,
    SourceSpec,
    WriteTurnResult,
)
from agent_engine_sdk_memory.validation import (
    require_positive_max_tokens,
    require_session_for_stm,
    require_valid_format_style,
    require_valid_sources,
)

logger = logging.getLogger(__name__)

__all__ = ["MemoryClient"]

# Headers injected into every request so the memory server can identify
# the calling agent and the active execution. Both the current and legacy
# names are sent during the rename transition; the server prefers the
# X-Agent-Engine-* name.
_HEADER_AGENT_ID = "X-Agent-Engine-Agent-Id"
_HEADER_AGENT_ID_LEGACY = "X-Agentic-Agent-Id"
_HEADER_EXECUTION_ID = "X-Agent-Engine-Execution-Id"
_HEADER_EXECUTION_ID_LEGACY = "X-Agentic-Execution-Id"


def _require_session_id(session_id: str | None) -> str:
    """Return a non-empty session ID or raise before issuing an HTTP request."""
    if not session_id or not session_id.strip():
        raise ValueError("session_id is required for memory server requests")
    return session_id.strip()


_CREATE_EPISODIC_EXTRA_FIELDS = (
    "snapshot_ref_id",
    "summary_type",
    "source_agent",
    "participants",
    "tags",
    "extraction_source",
    "embedding",
    "skip_embedding",
)


def _require_object(value: Any) -> dict[str, Any]:
    """Return a decoded JSON object, raising ``TypeError`` for any other shape.

    Call it inside ``malformed_body_as_server_error``, which turns the
    ``TypeError`` into ``MemoryServerError``. Without it a list body would be
    returned as a record, and an empty one would look like a missing record.
    """
    if not isinstance(value, dict):
        raise TypeError(f"expected a JSON object, got {type(value).__name__}")
    return cast("dict[str, Any]", value)


def _require_list(value: Any, item_type: type) -> list[Any]:
    """Return ``value`` if it is a list of ``item_type``, else raise ``TypeError``.

    Same contract as ``_require_object``: an explicit ``null`` or a list of the
    wrong items becomes ``MemoryServerError`` instead of failing later in the
    caller's code.
    """
    if not isinstance(value, list):
        raise TypeError(f"expected a list, got {type(value).__name__}")
    items = cast("list[Any]", value)
    if not all(isinstance(item, item_type) for item in items):
        raise TypeError(f"expected a list of {item_type.__name__}")
    return items


class MemoryClient:
    """
    HTTP client for Memory Server that implements MemoryEngineProtocol.

    Usage:
        client = MemoryClient("http://127.0.0.1:8081")

        # Write conversation turn
        client.write_turn(
            session_id="thread_123",
            role="user",
            content="Hello",
            org_id="org_1",
            user_id="user_1",
        )

        # Build context
        context = client.build_context(
            query="What did we discuss?",
            session_id="thread_123",
            org_id="org_1",
            user_id="user_1",
        )
    """

    def __init__(
        self,
        base_url: str,
        timeout: float = 30.0,
        static_headers: dict[str, str] | None = None,
        api_prefix: str = "/api/v1/memory",
        execution_id_provider: Callable[[], str | None] | None = None,
        transport: httpx.BaseTransport | None = None,
        ca_bundle: str | bool | None = None,
        http_client: httpx.Client | None = None,
    ):
        """
        Initialize memory client.

        Args:
            base_url: Memory server base URL (e.g., "http://127.0.0.1:8081")
            timeout: Request timeout in seconds (default: 30.0)
            static_headers: Pod-level identity headers set at construction time
                (e.g. X-Agent-Engine-Agent-Id from APP_ID env var). Defensively
                copied so caller mutations after construction have no effect.
            api_prefix: URL path prefix for memory endpoints. Defaults to
                "/api/v1/memory" (OE proxy route). Use "/api/v1" when
                connecting directly to the memory server.
            execution_id_provider: Optional callable returning the current
                execution id (or None). Read on every request so per-request
                execution-id semantics are preserved without this package
                depending on any execution-context source.
            transport: Optional httpx transport. Defaults to None (the standard
                network transport); inject an httpx.MockTransport to unit-test
                CRUD without a live server. Ignored if http_client is provided.
            ca_bundle: Path to CA certificate bundle for verifying HTTPS connections.
                If None, uses system default CA bundle. Set to False to disable
                SSL verification (not recommended). Ignored if http_client is provided.
            http_client: Optional pre-configured httpx.Client. If provided, takes
                precedence over timeout/transport/ca_bundle parameters. Use this to
                inject a fully-configured mTLS client (e.g., from
                agent_engine_runner_shared.tls_client.create_httpx_client_with_tls).
        """
        self._base_url = base_url.rstrip("/")
        self._api_prefix = "/" + api_prefix.strip("/")

        # Use injected client if provided, otherwise create one
        if http_client is not None:
            self._client = http_client
        else:
            # Configure SSL verification: ca_bundle can be path (str),
            # False (disable), or None (system default)
            verify: bool | str = True if ca_bundle is None else ca_bundle
            self._client = httpx.Client(
                timeout=timeout, transport=transport, verify=verify
            )
        self._static_headers: dict[str, str] = dict(static_headers or {})
        self._execution_id_provider = execution_id_provider
        logger.info(f"MemoryClient initialized: {self._base_url}")

    def _request_headers(self) -> dict[str, str]:
        """Return identity headers for a single request.

        Static pod-level headers (set at construction) are merged with the
        execution_id from the optional caller-supplied provider. The provider
        is read on every request so per-request execution-id semantics are
        preserved; agent_engine_sdk_memory imports nothing from the platform stack.
        """
        headers = dict(self._static_headers)
        if self._execution_id_provider is not None:
            if execution_id := self._execution_id_provider():
                headers[_HEADER_EXECUTION_ID] = execution_id
                headers[_HEADER_EXECUTION_ID_LEGACY] = execution_id
        return headers

    def _send(
        self, send: Callable[..., httpx.Response], url: str, **kwargs: Any
    ) -> httpx.Response:
        """Issue one request, raising ``MemoryConnectionError`` when the memory
        server cannot be reached.

        Callers check the response themselves, so a lookup can treat 404 as
        "not found" before ``raise_for_status`` maps any other failure to a
        typed ``MemoryAPIError``.
        """
        try:
            return send(url, **kwargs)
        except httpx.TransportError as exc:
            raise MemoryConnectionError(str(exc), status=None) from exc

    def close(self) -> None:
        """Close the underlying HTTP client."""
        self._client.close()

    def __enter__(self) -> MemoryClient:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    # =========================================================================
    # Short-Term Memory (STM)
    # =========================================================================

    def write_turn(
        self,
        session_id: str,
        role: str,
        org_id: str,
        user_id: str,
        project_id: str,
        content: str | None = None,
        tokens: int | None = None,
        stop_reason: str | None = None,
        model_name: str | None = None,
        tool_calls: list[dict[str, Any]] | None = None,
        tool_call_id: str | None = None,
        tool_name: str | None = None,
        is_error: bool = False,
        metadata: dict[str, Any] | None = None,
        occurred_at: datetime | None = None,
        **kwargs: Any,
    ) -> WriteTurnResult:
        """Write a conversation turn to short-term memory."""
        body: dict[str, Any] = {
            "session_id": _require_session_id(session_id),
            "role": role,
            "org_id": org_id,
            "user_id": user_id,
            "project_id": project_id,
            "content": content,
            "tokens": tokens,
            "stop_reason": stop_reason,
            "model_name": model_name,
            "tool_calls": tool_calls,
            "tool_call_id": tool_call_id,
            "tool_name": tool_name,
            "is_error": is_error,
        }
        if metadata is not None:
            body["metadata"] = metadata
        if occurred_at is not None:
            body["occurred_at"] = utc_iso(occurred_at)

        resp = self._send(
            self._client.post,
            f"{self._base_url}{self._api_prefix}/stm/turns",
            json=body,
            headers=self._request_headers(),
        )
        raise_for_status(resp)
        with malformed_body_as_server_error(resp, "write_turn"):
            return WriteTurnResult.model_validate(resp.json())

    # =========================================================================
    # Context Building
    # =========================================================================

    def build_context(
        self,
        query: str,
        session_id: str,
        org_id: str,
        user_id: str,
        project_id: str,
        visibility: str | None = None,
        metadata_filter: dict[str, Any] | None = None,
        enabled_sources: set[str] | None = None,
        format_style: FormatStyle | str | None = None,
        top_k: int = 50,
        max_tokens: int | None = None,
        include_memories: bool = False,
        include_unset: bool = False,
        **kwargs: Any,
    ) -> ContextResponse:
        """Build formatted context from memories."""
        require_positive_max_tokens(max_tokens)
        require_valid_format_style(format_style)
        body: dict[str, Any] = {
            "query": query,
            "session_id": _require_session_id(session_id),
            "org_id": org_id,
            "user_id": user_id,
            "visibility": visibility,
            "project_id": project_id,
            "enabled_sources": list(enabled_sources) if enabled_sources else None,
            "format_style": format_style,
            "top_k": top_k,
            "include_memories": include_memories,
        }
        if metadata_filter:
            body["metadata_filter"] = metadata_filter
        if include_unset:
            body["include_unset"] = True
        if max_tokens is not None:
            body["max_tokens"] = max_tokens

        resp = self._send(
            self._client.post,
            f"{self._base_url}{self._api_prefix}/retrieval/context",
            json=body,
            headers=self._request_headers(),
        )
        raise_for_status(resp)
        with malformed_body_as_server_error(resp, "build_context"):
            return ContextResponse.model_validate(resp.json())

    def build_context2(
        self,
        query: str,
        sources: list[SourceSpec],
        org_id: str,
        user_id: str,
        project_id: str,
        session_id: str | None = None,
        visibility: str | None = None,
        rerank: bool = False,
        max_tokens: int | None = None,
        format_style: FormatStyle | str | None = None,
        include_memories: bool = False,
        **kwargs: Any,
    ) -> ContextResponse:
        """Build context from an explicit, per-source-configured set of sources.

        Unlike ``build_context``, each source in ``sources`` carries its own
        retrieval mode, metadata filter, and candidate count; results are merged
        cross-source and optionally reranked. ``session_id`` is only required
        when the ``stm`` source is requested.
        """
        require_positive_max_tokens(max_tokens)
        require_valid_format_style(format_style)
        specs = require_valid_sources(sources)
        require_session_for_stm(specs, session_id)
        body: dict[str, Any] = {
            "query": query,
            "org_id": org_id,
            "user_id": user_id,
            "project_id": project_id,
            "sources": [spec.model_dump(exclude_none=True) for spec in specs],
            "rerank": rerank,
            "include_memories": include_memories,
        }
        if session_id is not None:
            body["session_id"] = session_id
        if visibility is not None:
            body["visibility"] = visibility
        if max_tokens is not None:
            body["max_tokens"] = max_tokens
        if format_style is not None:
            body["format_style"] = format_style

        resp = self._send(
            self._client.post,
            f"{self._base_url}{self._api_prefix}/retrieval/context-from-sources",
            json=body,
            headers=self._request_headers(),
        )
        raise_for_status(resp)
        with malformed_body_as_server_error(resp, "build_context2"):
            return ContextResponse.model_validate(resp.json())

    # =========================================================================
    # Semantic Memory
    # =========================================================================

    def create_semantic(
        self,
        label: str,
        text: str,
        org_id: str,
        user_id: str,
        project_id: str,
        source: str = "agent",
        visibility: str = "private",
        agent_id: str | None = None,
        embedding: list[float] | None = None,
        metadata: dict[str, Any] | None = None,
        upsert: bool = False,
        idempotency_key: str | None = None,
        **kwargs: Any,
    ) -> CreateSemanticResult:
        """Create a semantic memory."""
        # Back-compat: `contextual_metadata` was renamed to `metadata`. Forward a
        # value passed under the old name so pre-rename callers keep working, and
        # warn so they migrate before the fallback is removed.
        if "contextual_metadata" in kwargs:
            warnings.warn(
                "`contextual_metadata` is deprecated for create_semantic; use "
                "`metadata`. The value is being forwarded to `metadata`.",
                DeprecationWarning,
                stacklevel=2,
            )
            if metadata is None:
                metadata = kwargs.pop("contextual_metadata")
            else:
                kwargs.pop("contextual_metadata")
        body = {
            "label": label,
            "text": text,
            "org_id": org_id,
            "user_id": user_id,
            "source": source,
            "visibility": visibility,
            "project_id": project_id,
            "agent_id": agent_id,
            "embedding": embedding,
            "metadata": metadata,
            "upsert": upsert,
            "idempotency_key": idempotency_key,
        }

        resp = self._send(
            self._client.post,
            f"{self._base_url}{self._api_prefix}/semantic",
            json=body,
            headers=self._request_headers(),
        )
        raise_for_status(resp)
        with malformed_body_as_server_error(resp, "create_semantic"):
            return CreateSemanticResult.model_validate(resp.json())

    def fetch_semantic_memories(
        self,
        query: str,
        org_id: str,
        project_id: str,
        user_id: str | None = None,
        visibility: str | None = None,
        top_k: int = 50,
        include_history: bool = False,
        metadata_filter: dict[str, Any] | None = None,
        include_unset: bool = False,
        **kwargs: Any,
    ) -> list[MemoryChunk]:
        """Search semantic memories."""
        body: dict[str, Any] = {
            "query": query,
            "org_id": org_id,
            "project_id": project_id,
            "user_id": user_id,
            "visibility": visibility,
            "top_k": top_k,
            "include_history": include_history,
        }
        if metadata_filter:
            body["metadata_filter"] = metadata_filter
        if include_unset:
            body["include_unset"] = True

        resp = self._send(
            self._client.post,
            f"{self._base_url}{self._api_prefix}/retrieval/semantic",
            json=body,
            headers=self._request_headers(),
        )
        raise_for_status(resp)
        with malformed_body_as_server_error(resp, "fetch_semantic_memories"):
            memories_data = _require_list(
                _require_object(resp.json()).get("memories"), dict
            )
            return [MemoryChunk.model_validate(m) for m in memories_data]

    def get_semantic(
        self,
        org_id: str,
        project_id: str,
        label: str | None = None,
        id: str | None = None,
        user_id: str | None = None,
        visibility: str | None = None,
        **kwargs: Any,
    ) -> Any | None:
        """Get semantic memory by label or ID."""
        params = {"org_id": org_id, "project_id": project_id}
        if user_id:
            params["user_id"] = user_id
        if visibility:
            params["visibility"] = visibility
        if label:
            params["label"] = label

        # If ID provided, use direct endpoint
        if id:
            id_params: dict[str, Any] = {"org_id": org_id, "project_id": project_id}
            if user_id:
                id_params["user_id"] = user_id
            if visibility:
                id_params["visibility"] = visibility
            resp = self._send(
                self._client.get,
                f"{self._base_url}{self._api_prefix}/semantic/{quote_path_segment(id)}",
                params=id_params,
                headers=self._request_headers(),
            )
        else:
            # Otherwise list with label filter
            resp = self._send(
                self._client.get,
                f"{self._base_url}{self._api_prefix}/semantic",
                params=params,
                headers=self._request_headers(),
            )

        if is_missing_memory(resp):
            return None
        raise_for_status(resp)

        with malformed_body_as_server_error(resp, "get_semantic"):
            data = _require_object(resp.json())
            if id:
                return data
            # The list endpoint was called: its first match is the record. An
            # envelope without entries is malformed, not a record.
            entries = _require_list(data.get("entries"), dict)
            return entries[0] if entries else None

    def withdraw_semantic(
        self,
        org_id: str,
        project_id: str,
        memory_id: str,
        *,
        if_user_id: str | None = None,
        if_visibility: str | None = None,
    ) -> dict[str, Any]:
        """Retire a semantic lineage while retaining its authorized history."""
        params: dict[str, Any] = {"org_id": org_id, "project_id": project_id}
        if if_user_id is not None:
            params["if_user_id"] = if_user_id
            params["user_id"] = if_user_id
        if if_visibility is not None:
            params["if_visibility"] = if_visibility
        resp = self._send(
            self._client.post,
            f"{self._base_url}{self._api_prefix}/semantic/"
            f"{quote_path_segment(memory_id)}/withdraw",
            params=params,
            headers=self._request_headers(),
            json={
                "org_id": org_id,
                "project_id": project_id,
                "user_id": if_user_id,
                "visibility": if_visibility,
            },
        )
        raise_for_status(resp)
        with malformed_body_as_server_error(resp, "withdraw_semantic"):
            return _require_object(resp.json())

    def withdraw_procedural(
        self,
        org_id: str,
        project_id: str,
        memory_id: str,
        *,
        if_user_id: str | None = None,
        if_visibility: str | None = None,
    ) -> dict[str, Any]:
        """Retire a procedural lineage while retaining its authorized history."""
        params: dict[str, Any] = {"org_id": org_id, "project_id": project_id}
        if if_user_id is not None:
            params["if_user_id"] = if_user_id
            params["user_id"] = if_user_id
        if if_visibility is not None:
            params["if_visibility"] = if_visibility
        resp = self._send(
            self._client.post,
            f"{self._base_url}{self._api_prefix}/procedural/"
            f"{quote_path_segment(memory_id)}/withdraw",
            params=params,
            headers=self._request_headers(),
            json={
                "org_id": org_id,
                "project_id": project_id,
                "user_id": if_user_id,
                "visibility": if_visibility,
            },
        )
        raise_for_status(resp)
        with malformed_body_as_server_error(resp, "withdraw_procedural"):
            return _require_object(resp.json())

    def get_semantic_history(
        self,
        org_id: str,
        project_id: str,
        memory_id: str,
        *,
        user_id: str | None = None,
        visibility: str | None = None,
        limit: int | None = None,
        cursor: str | None = None,
    ) -> dict[str, Any] | None:
        """Read predecessors for a current or withdrawn semantic reference."""
        params: dict[str, Any] = {"org_id": org_id, "project_id": project_id}
        if user_id is not None:
            params["user_id"] = user_id
        if visibility is not None:
            params["visibility"] = visibility
        if limit is not None:
            params["limit"] = limit
        if cursor is not None:
            params["cursor"] = cursor
        resp = self._send(
            self._client.get,
            f"{self._base_url}{self._api_prefix}/semantic/"
            f"{quote_path_segment(memory_id)}/history",
            params=params,
            headers=self._request_headers(),
        )
        if is_missing_memory(resp):
            return None
        raise_for_status(resp)
        with malformed_body_as_server_error(resp, "get_semantic_history"):
            return _require_object(resp.json())

    def get_procedural_history(
        self,
        org_id: str,
        project_id: str,
        memory_id: str,
        *,
        user_id: str | None = None,
        visibility: str | None = None,
        limit: int | None = None,
        cursor: str | None = None,
    ) -> dict[str, Any] | None:
        """Read predecessors for a current or withdrawn procedural reference."""
        params: dict[str, Any] = {"org_id": org_id, "project_id": project_id}
        if user_id is not None:
            params["user_id"] = user_id
        if visibility is not None:
            params["visibility"] = visibility
        if limit is not None:
            params["limit"] = limit
        if cursor is not None:
            params["cursor"] = cursor
        resp = self._send(
            self._client.get,
            f"{self._base_url}{self._api_prefix}/procedural/"
            f"{quote_path_segment(memory_id)}/history",
            params=params,
            headers=self._request_headers(),
        )
        if is_missing_memory(resp):
            return None
        raise_for_status(resp)
        with malformed_body_as_server_error(resp, "get_procedural_history"):
            return _require_object(resp.json())

    def update_semantic(
        self,
        org_id: str,
        project_id: str,
        label: str,
        text: str | None = None,
        source: str | None = None,
        visibility: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Update semantic memory."""
        # First get the memory ID by label
        memory = self.get_semantic(org_id=org_id, project_id=project_id, label=label)
        if not memory:
            raise ValueError(f"Semantic memory not found: {label}")

        memory_id = memory.get("id") or memory.get("_id")

        body = {
            "org_id": org_id,
            "project_id": project_id,
            "text": text,
            "source": source,
            "visibility": visibility,
        }

        resp = self._send(
            self._client.patch,
            f"{self._base_url}{self._api_prefix}/semantic/{quote_path_segment(memory_id)}",
            json=body,
            headers=self._request_headers(),
        )
        raise_for_status(resp)
        with malformed_body_as_server_error(resp, "update_semantic"):
            return _require_object(resp.json())

    # =========================================================================
    # Episodic Memory
    # =========================================================================

    def create_episodic(
        self,
        title: str,
        content: str,
        summary_text: str,
        org_id: str,
        user_id: str,
        session_id: str,
        project_id: str,
        visibility: str = "private",
        agent_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> CreateEpisodicResult:
        """Create an episodic memory."""
        body: dict[str, Any] = {
            "title": title,
            "content": content,
            "summary_text": summary_text,
            "org_id": org_id,
            "user_id": user_id,
            "session_id": _require_session_id(session_id),
            "visibility": visibility,
            "project_id": project_id,
            "agent_id": agent_id,
        }
        if metadata is not None:
            body["metadata"] = metadata
        for field in _CREATE_EPISODIC_EXTRA_FIELDS:
            if field in kwargs:
                body[field] = kwargs[field]

        resp = self._send(
            self._client.post,
            f"{self._base_url}{self._api_prefix}/episodic",
            json=body,
            headers=self._request_headers(),
        )
        raise_for_status(resp)
        with malformed_body_as_server_error(resp, "create_episodic"):
            return CreateEpisodicResult.model_validate(resp.json())

    def fetch_episodic_memories(
        self,
        query: str,
        org_id: str,
        project_id: str,
        user_id: str | None = None,
        visibility: str | None = None,
        session_id: str | None = None,
        top_k: int = 50,
        metadata_filter: dict[str, Any] | None = None,
        include_unset: bool = False,
        **kwargs: Any,
    ) -> list[MemoryChunk]:
        """Search episodic memories."""
        body: dict[str, Any] = {
            "query": query,
            "org_id": org_id,
            "project_id": project_id,
            "user_id": user_id,
            "visibility": visibility,
            "session_id": session_id,
            "top_k": top_k,
        }
        if metadata_filter:
            body["metadata_filter"] = metadata_filter
        if include_unset:
            body["include_unset"] = True

        resp = self._send(
            self._client.post,
            f"{self._base_url}{self._api_prefix}/retrieval/episodic",
            json=body,
            headers=self._request_headers(),
        )
        raise_for_status(resp)
        with malformed_body_as_server_error(resp, "fetch_episodic_memories"):
            memories_data = _require_list(
                _require_object(resp.json()).get("memories"), dict
            )
            return [MemoryChunk.model_validate(m) for m in memories_data]

    def list_episodic(
        self,
        org_id: str,
        project_id: str,
        user_id: str | None = None,
        session_id: str | None = None,
        visibility: str | None = None,
        limit: int = 20,
        **kwargs: Any,
    ) -> list[Any]:
        """List episodic memories."""
        # Omit optional filters when unset rather than sending them. httpx
        # serializes a None or blank value as an empty query param
        # (`session_id=`), not by dropping it, so an unset filter would still
        # reach the server as a blank value. A bound/ambient session is no longer
        # inherited for episodic reads, so session_id arrives unset here
        # unless the caller passed one explicitly; user_id is likewise unset on
        # broad-visibility reads. Blank or whitespace-only values count as unset,
        # matching identity._normalize, so omitting them keeps "unset"
        # unambiguous instead of a blank the server might treat as a filter.
        params: dict[str, Any] = {
            "org_id": org_id,
            "project_id": project_id,
            "limit": limit,
        }
        if user_id and user_id.strip():
            params["user_id"] = user_id
        if session_id and session_id.strip():
            params["session_id"] = session_id
        if visibility and visibility.strip():
            params["visibility"] = visibility

        resp = self._send(
            self._client.get,
            f"{self._base_url}{self._api_prefix}/episodic",
            params=params,
            headers=self._request_headers(),
        )
        raise_for_status(resp)
        with malformed_body_as_server_error(resp, "list_episodic"):
            return _require_list(_require_object(resp.json()).get("entries"), dict)

    # =========================================================================
    # Taxonomic Memory
    # =========================================================================

    def create_taxonomic(
        self,
        domain: str,
        term: str,
        definition: str,
        org_id: str,
        user_id: str,
        project_id: str,
        related_terms: list[str] | None = None,
        query_expansion: bool = True,
        visibility: str = "org",
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> CreateTaxonomicResult:
        """Create a taxonomic memory."""
        body: dict[str, Any] = {
            "domain": domain,
            "term": term,
            "definition": definition,
            "org_id": org_id,
            "user_id": user_id,
            "project_id": project_id,
            "related_terms": related_terms,
            "query_expansion": query_expansion,
            "visibility": visibility,
        }
        if metadata is not None:
            body["metadata"] = metadata

        resp = self._send(
            self._client.post,
            f"{self._base_url}{self._api_prefix}/taxonomic",
            json=body,
            headers=self._request_headers(),
        )
        raise_for_status(resp)
        with malformed_body_as_server_error(resp, "create_taxonomic"):
            return CreateTaxonomicResult.model_validate(resp.json())

    def fetch_taxonomic_memories(
        self,
        query: str,
        org_id: str,
        project_id: str,
        domain: str | None = None,
        visibility: str | None = None,
        top_k: int = 50,
        user_id: str | None = None,
        **kwargs: Any,
    ) -> list[MemoryChunk]:
        """Search taxonomic memories."""
        body = {
            "query": query,
            "org_id": org_id,
            "project_id": project_id,
            "user_id": user_id,
            "domain": domain,
            "visibility": visibility,
            "top_k": top_k,
        }

        resp = self._send(
            self._client.post,
            f"{self._base_url}{self._api_prefix}/retrieval/taxonomic",
            json=body,
            headers=self._request_headers(),
        )
        raise_for_status(resp)
        with malformed_body_as_server_error(resp, "fetch_taxonomic_memories"):
            memories_data = _require_list(
                _require_object(resp.json()).get("memories"), dict
            )
            return [MemoryChunk.model_validate(m) for m in memories_data]

    def get_taxonomic(
        self,
        org_id: str,
        project_id: str,
        domain: str | None = None,
        term: str | None = None,
        user_id: str | None = None,
        visibility: str | None = None,
        **kwargs: Any,
    ) -> Any | None:
        """Get taxonomic memory by domain and term."""
        params: dict[str, Any] = {
            "org_id": org_id,
            "project_id": project_id,
            "domain": domain,
        }
        if user_id:
            params["user_id"] = user_id
        if visibility:
            params["visibility"] = visibility

        resp = self._send(
            self._client.get,
            f"{self._base_url}{self._api_prefix}/taxonomic",
            params=params,
            headers=self._request_headers(),
        )
        if is_missing_memory(resp):
            return None
        raise_for_status(resp)

        with malformed_body_as_server_error(resp, "get_taxonomic"):
            entries = _require_list(_require_object(resp.json()).get("entries"), dict)
            # Filter by term if provided
            if term:
                for entry in entries:
                    if entry.get("term") == term:
                        return entry
                return None
            return entries[0] if entries else None

    def get_distinct_domains(
        self,
        org_id: str,
        project_id: str,
        visibility: str | None = None,
        **kwargs: Any,
    ) -> list[str]:
        """Get distinct taxonomic domains."""
        params: dict[str, Any] = {"org_id": org_id, "project_id": project_id}
        if visibility:
            params["visibility"] = visibility
        resp = self._send(
            self._client.get,
            f"{self._base_url}{self._api_prefix}/taxonomic/domains",
            params=params,
            headers=self._request_headers(),
        )
        raise_for_status(resp)
        with malformed_body_as_server_error(resp, "get_distinct_domains"):
            return _require_list(_require_object(resp.json()).get("domains"), str)

    # =========================================================================
    # Procedural Memory
    # =========================================================================

    def create_procedural(
        self,
        *,
        procedure: str,
        description: str,
        content: str,
        org_id: str,
        user_id: str,
        steps: list[dict[str, Any]] | None = None,
        resources: list[dict[str, Any]] | None = None,
        allowed_tools: list[str] | None = None,
        compatibility: str | None = None,
        license: str | None = None,
        trigger_conditions: list[str] | None = None,
        tags: list[str] | None = None,
        visibility: str = "private",
        project_id: str,
        agent_id: str | None = None,
        extraction_source: str | None = None,
        source_format: str | None = None,
        source_path: str | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> CreateProceduralResult:
        """Create a procedural memory.

        The server's create route always creates; it has no update-existing
        semantics, so this client does not carry an ``update_existing`` flag.
        Callers that need update-or-create do the lookup-then-update themselves.
        """
        body: dict[str, Any] = {
            "procedure": procedure,
            "description": description,
            "content": content,
            "org_id": org_id,
            "user_id": user_id,
            "steps": steps,
            "resources": resources,
            "allowed_tools": allowed_tools,
            "compatibility": compatibility,
            "license": license,
            "trigger_conditions": trigger_conditions,
            "tags": tags,
            "visibility": visibility,
            "project_id": project_id,
            "agent_id": agent_id,
            "extraction_source": extraction_source,
            "source_format": source_format,
            "source_path": source_path,
        }
        if metadata is not None:
            body["metadata"] = metadata

        resp = self._send(
            self._client.post,
            f"{self._base_url}{self._api_prefix}/procedural",
            json=body,
            headers=self._request_headers(),
        )
        raise_for_status(resp)
        with malformed_body_as_server_error(resp, "create_procedural"):
            return CreateProceduralResult.model_validate(resp.json())

    def get_procedural(
        self,
        org_id: str,
        project_id: str,
        *,
        id: str | None = None,
        procedure: str | None = None,
        user_id: str | None = None,
        visibility: str | None = None,
        include_deleted: bool = False,
        **kwargs: Any,
    ) -> Any | None:
        """Get a procedural memory by ID or procedure name."""
        if id:
            id_params: dict[str, Any] = {
                "org_id": org_id,
                "project_id": project_id,
                "include_deleted": include_deleted,
            }
            if user_id:
                id_params["user_id"] = user_id
            if visibility:
                id_params["visibility"] = visibility
            resp = self._send(
                self._client.get,
                f"{self._base_url}{self._api_prefix}/procedural/{quote_path_segment(id)}",
                params=id_params,
                headers=self._request_headers(),
            )
        else:
            params: dict[str, Any] = {
                "org_id": org_id,
                "project_id": project_id,
                "include_deleted": include_deleted,
            }
            if user_id:
                params["user_id"] = user_id
            if visibility:
                params["visibility"] = visibility
            if procedure:
                params["procedure"] = procedure
            resp = self._send(
                self._client.get,
                f"{self._base_url}{self._api_prefix}/procedural",
                params=params,
                headers=self._request_headers(),
            )

        if is_missing_memory(resp):
            return None
        raise_for_status(resp)

        with malformed_body_as_server_error(resp, "get_procedural"):
            data = _require_object(resp.json())
            if id:
                return data
            # The list endpoint was called; an envelope without entries is
            # malformed, not a record.
            entries = _require_list(data.get("entries"), dict)
            if procedure:
                for entry in entries:
                    if entry.get("procedure") == procedure:
                        return entry
                return None
            return entries[0] if entries else None

    def update_procedural(
        self,
        org_id: str,
        project_id: str,
        *,
        id: str | None = None,
        procedure: str | None = None,
        description: str | None = None,
        content: str | None = None,
        steps: list[dict[str, Any]] | None = None,
        resources: list[dict[str, Any]] | None = None,
        allowed_tools: list[str] | None = None,
        trigger_conditions: list[str] | None = None,
        tags: list[str] | None = None,
        visibility: str | None = None,
        user_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        idempotency_key: str | None = None,
        if_user_id: str | None = None,
        if_visibility: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Update a procedural memory.

        ``user_id`` is required and must name the memory's owner, matching
        ``create_procedural``: procedural memories are user-owned, and writes
        without an owner identity are rejected.

        Behavior edits return the stored successor synchronously. Reuse an
        ``idempotency_key`` with the same target and payload for retries.
        Omitting the key starts a new logical edit. Metadata and embedding
        maintenance keep the existing version.

        ``if_user_id`` and ``if_visibility`` condition the update on the
        stored owner and visibility. A scope mismatch leaves the record unchanged.
        """
        if not user_id:
            raise ValueError("user_id is required to update procedural memory")
        memory_id = id
        if not memory_id and procedure:
            # Identity is org/project/owner/name. Resolve by name without a
            # visibility filter so an update can change visibility. OE still
            # requires user_id (or visibility) on proxied GETs.
            existing = self.get_procedural(
                org_id=org_id,
                project_id=project_id,
                procedure=procedure,
                user_id=user_id,
            )
            if not existing:
                raise ValueError(f"Procedural memory not found: {procedure}")
            memory_id = existing.get("id") or existing.get("_id")

        body: dict[str, Any] = {
            "org_id": org_id,
            "description": description,
            "content": content,
            "steps": steps,
            "resources": resources,
            "allowed_tools": allowed_tools,
            "trigger_conditions": trigger_conditions,
            "tags": tags,
            "visibility": visibility,
            "project_id": project_id,
            # OE enforces write identity from body fields; memory-server's
            # update model ignores this.
            "user_id": user_id,
        }
        if metadata is not None:
            body["metadata"] = metadata
        if idempotency_key is not None:
            body["idempotency_key"] = idempotency_key

        resp = self._send(
            self._client.patch,
            f"{self._base_url}{self._api_prefix}/procedural/{quote_path_segment(memory_id)}",
            json=body,
            headers=self._request_headers(),
            params={
                key: value
                for key, value in {
                    "if_user_id": if_user_id,
                    "if_visibility": if_visibility,
                }.items()
                if value is not None
            },
        )
        raise_for_status(resp)
        with malformed_body_as_server_error(resp, "update_procedural"):
            return _require_object(resp.json())

    def delete_procedural(
        self,
        org_id: str,
        project_id: str,
        *,
        id: str | None = None,
        procedure: str | None = None,
        user_id: str | None = None,
        visibility: str | None = None,
        soft: bool = True,
        **kwargs: Any,
    ) -> DeleteResult:
        """Delete a procedural memory.

        ``user_id`` is required and must name the memory's owner, matching
        ``create_procedural``: procedural memories are user-owned, and writes
        without an owner identity are rejected.
        """
        if not user_id:
            raise ValueError("user_id is required to delete procedural memory")
        memory_id = id
        if not memory_id and procedure:
            # The OE proxy rejects identity-less lookups; scope the name
            # resolution the same way the caller scopes the delete.
            existing = self.get_procedural(
                org_id=org_id,
                project_id=project_id,
                procedure=procedure,
                user_id=user_id,
                visibility=visibility,
            )
            if not existing:
                raise ValueError(f"Procedural memory not found: {procedure}")
            memory_id = existing.get("id") or existing.get("_id")

        # OE applies its identity rule to DELETE query params too.
        params: dict[str, Any] = {
            "org_id": org_id,
            "project_id": project_id,
            "soft": soft,
            "user_id": user_id,
        }
        if visibility:
            params["visibility"] = visibility

        resp = self._send(
            self._client.delete,
            f"{self._base_url}{self._api_prefix}/procedural/{quote_path_segment(memory_id)}",
            params=params,
            headers=self._request_headers(),
        )
        raise_for_status(resp)
        with malformed_body_as_server_error(resp, "delete_procedural"):
            return DeleteResult.model_validate(resp.json())

    def discover_procedures(
        self,
        query: str,
        org_id: str,
        project_id: str,
        *,
        user_id: str | None = None,
        visibility: str | None = None,
        tags: list[str] | None = None,
        top_k: int = 10,
        similarity_threshold: float = 0.0,
        metadata_filter: dict[str, Any] | None = None,
        include_history: bool = False,
        include_unset: bool = False,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        """Discover procedures matching a query (lightweight results)."""
        body: dict[str, Any] = {
            "query": query,
            "org_id": org_id,
            "user_id": user_id,
            "visibility": visibility,
            "project_id": project_id,
            "tags": tags,
            "top_k": top_k,
            "similarity_threshold": similarity_threshold,
        }
        if metadata_filter:
            body["metadata_filter"] = metadata_filter
        if include_unset:
            body["include_unset"] = True
        if include_history:
            body["include_history"] = True

        resp = self._send(
            self._client.post,
            f"{self._base_url}{self._api_prefix}/retrieval/procedural",
            json=body,
            headers=self._request_headers(),
        )
        raise_for_status(resp)
        with malformed_body_as_server_error(resp, "discover_procedures"):
            memories_data = _require_list(
                _require_object(resp.json()).get("memories"), dict
            )
            results: list[dict[str, Any]] = []
            for m in memories_data:
                raw_meta = m.get("metadata")
                meta: dict[str, Any] = (
                    cast("dict[str, Any]", raw_meta)
                    if isinstance(raw_meta, dict)
                    else {}
                )
                item: dict[str, Any] = {
                    **meta,
                    "procedure": meta.get("procedure", ""),
                    "content": m.get("content", ""),
                    "score": m.get("similarity_score", 0.0),
                }
                if m.get("id") is not None:
                    item["id"] = m.get("id")
                ts = m.get("timestamp") or m.get("created_at") or m.get("updated_at")
                if ts is not None:
                    item["timestamp"] = ts
                results.append(item)
            return results

    def fetch_procedural_memories(
        self,
        query: str,
        org_id: str,
        project_id: str,
        *,
        user_id: str | None = None,
        visibility: str | None = None,
        tags: list[str] | None = None,
        top_k: int = 50,
        include_history: bool = False,
        **kwargs: Any,
    ) -> list[MemoryChunk]:
        """Fetch procedural memories by query (full content)."""
        body = {
            "query": query,
            "org_id": org_id,
            "user_id": user_id,
            "visibility": visibility,
            "project_id": project_id,
            "tags": tags,
            "top_k": top_k,
            "include_history": include_history,
        }

        resp = self._send(
            self._client.post,
            f"{self._base_url}{self._api_prefix}/retrieval/procedural",
            json=body,
            headers=self._request_headers(),
        )
        raise_for_status(resp)
        with malformed_body_as_server_error(resp, "fetch_procedural_memories"):
            memories_data = _require_list(
                _require_object(resp.json()).get("memories"), dict
            )
            return [MemoryChunk.model_validate(m) for m in memories_data]

    # =========================================================================
    # Custom Types
    # =========================================================================

    def create_custom(
        self,
        *,
        memory_type: str,
        content: str,
        metadata: Mapping[str, Any] | None = None,
        contextual_metadata: dict[str, Any] | None = None,
        tags: Mapping[str, Any] | None = None,
    ) -> CustomMemorySaveResult:
        """Save a custom-type memory. Identity is stamped by the platform."""
        body = custom_save_body(
            content=content,
            metadata=metadata,
            contextual_metadata=contextual_metadata,
            tags=tags,
        )

        resp = self._send(
            self._client.post,
            f"{self._base_url}{self._api_prefix}/types/{quote_path_segment(memory_type)}",
            json=body,
            headers=self._request_headers(),
        )
        raise_for_status(resp)
        with malformed_body_as_server_error(resp, "create_custom"):
            return CustomMemorySaveResult.model_validate(resp.json())

    def retrieve_custom(
        self,
        *,
        memory_type: str,
        query: str,
        metadata_filter: Mapping[str, Any] | None = None,
        top_k: int = 10,
        tags: Mapping[str, Any] | None = None,
    ) -> CustomMemoryRetrieveResult:
        """Retrieve custom-type memories by query with equality metadata filters."""
        body = custom_retrieve_body(
            query=query, top_k=top_k, metadata_filter=metadata_filter, tags=tags
        )

        resp = self._send(
            self._client.post,
            f"{self._base_url}{self._api_prefix}"
            f"/types/{quote_path_segment(memory_type)}/retrieve",
            json=body,
            headers=self._request_headers(),
        )
        raise_for_status(resp)
        with malformed_body_as_server_error(resp, "retrieve_custom"):
            return CustomMemoryRetrieveResult.model_validate(resp.json())

    # =========================================================================
    # Bootstrap (no-op for HTTP client)
    # =========================================================================

    def bootstrap(self) -> None:
        """No-op for HTTP client - server handles bootstrap."""
        pass

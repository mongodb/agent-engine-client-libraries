"""Shared HTTP transport base for the in-package memory runtimes.

Owns the mechanics every runtime shares: the bounded retry loop, the typed
error mapping, the ``memories`` extraction, the httpx client construction, and
the context-manager lifecycle. The composing runtime supplies only its
per-operation request bodies and (via the ``headers`` argument) its auth
header. This module is private and exports nothing into the package root.
"""

from __future__ import annotations

import random
import time
from collections.abc import Generator
from contextlib import contextmanager
from types import TracebackType
from typing import Any, cast

import httpx

from agent_engine_sdk_memory.errors import (
    MemoryAuthError,
    MemoryBadRequestError,
    MemoryConnectionError,
    MemoryNotProvisionedError,
    MemoryServerError,
)

_MAX_ATTEMPTS = 3  # initial + 2 retries
_BASE_DELAY = 0.2  # seconds
_RETRYABLE_STATUS = frozenset({502, 503, 504})

_NOT_PROVISIONED_CODES = {
    "AGENT_NOT_DEPLOYED",
    "NO_WORKSPACE_ENDPOINT",
    "PROJECT_RUNTIME_FAILED",
}


def error_parts(resp: httpx.Response) -> tuple[str | None, str, str | None]:
    """Return ``(code, message, response_text)`` from an error body.

    The gateway puts ``code`` at the top level. A direct memory-server
    ``HTTPException`` nests it under ``detail`` (``{"detail": {"code": ...}}``).
    A string ``detail`` is FastAPI's message; a list there is a validation
    error and stays raw JSON.
    """
    try:
        parsed = resp.json()
    except ValueError:
        parsed = None
    if not isinstance(parsed, dict):
        return None, resp.text, resp.text
    body = cast("dict[str, Any]", parsed)
    detail = body.get("detail")
    nested: dict[str, Any] = (
        cast("dict[str, Any]", detail) if isinstance(detail, dict) else {}
    )
    code = body.get("code") or nested.get("code") or None
    if not isinstance(code, str) or not code:
        code = None
    message = (
        body.get("error")
        or body.get("message")
        or nested.get("message")
        or nested.get("error")
        or (detail if isinstance(detail, str) else None)
        or resp.text
    )
    if not isinstance(message, str) or not message:
        message = resp.text
    return code, message, None


def is_missing_memory(resp: httpx.Response) -> bool:
    """True when a 404 names a missing memory, not an unmatched route.

    A domain miss is ``{"detail": "Semantic memory not found"}`` or
    ``{"detail": "Semantic memory not found: <id>"}`` (same shape for the other
    kinds) or a gateway envelope with ``code`` ``NOT_FOUND``. FastAPI's own
    router 404 is exactly ``{"detail": "Not Found"}``, and an un-upgraded pod
    answers history that way. That, a non-JSON body, and any other 404 are not
    a missing memory: they must surface as an error.
    """
    if resp.status_code != 404:
        return False
    try:
        parsed = resp.json()
    except ValueError:
        return False
    if not isinstance(parsed, dict):
        return False
    body = cast("dict[str, Any]", parsed)
    code = body.get("code")
    if code == "NOT_FOUND":
        return True
    detail = body.get("detail")
    if isinstance(detail, dict):
        nested = cast("dict[str, Any]", detail)
        code = nested.get("code")
        return isinstance(code, str) and code == "NOT_FOUND"
    if not isinstance(detail, str):
        return False
    head = detail.lower().split(":", 1)[0].strip()
    return head.endswith("memory not found")


def raise_for_status(resp: httpx.Response) -> None:
    """Map a non-success response to a typed ``MemoryAPIError``."""
    if resp.is_success:
        return

    code, message, response_text = error_parts(resp)

    status = resp.status_code
    if status in (401, 403):
        raise MemoryAuthError(
            message, status=status, code=code, response_text=response_text
        )
    if code in _NOT_PROVISIONED_CODES:
        raise MemoryNotProvisionedError(
            message, status=status, code=code, response_text=response_text
        )
    if 400 <= status < 500:
        raise MemoryBadRequestError(
            message, status=status, code=code, response_text=response_text
        )
    # The memory server puts ``str(exception)`` into a 5xx ``detail``, which can
    # carry connection strings or other internals. Agents log these messages,
    # so a server error names only its status; a non-JSON body (a proxy page)
    # stays on ``response_text`` for debugging.
    raise MemoryServerError(
        f"memory server error (HTTP {status})",
        status=status,
        code=code,
        response_text=response_text,
    )


@contextmanager
def malformed_body_as_server_error(resp: httpx.Response, what: str) -> Generator[None]:
    """Map a failure to parse a 2xx body inside the block to ``MemoryServerError``.

    Wrap the code that reads ``resp.json()`` and validates it into result
    models. A non-JSON body, a payload of the wrong shape (``.get`` on a list,
    iteration over ``None``), or a pydantic ``ValidationError`` then reaches the
    caller as the SDK's typed server error instead of a raw ``ValueError``,
    ``TypeError`` or ``AttributeError``. ``what`` names the operation in the
    message (e.g. ``"create semantic"``).
    """
    try:
        yield
    except (ValueError, TypeError, AttributeError) as exc:
        # pydantic's ValidationError and json's JSONDecodeError both subclass
        # ValueError.
        raise MemoryServerError(
            f"the memory server returned a malformed {what} response",
            status=resp.status_code,
            response_text=resp.text,
        ) from exc


class _HttpTransport:
    """Shared HTTP mechanics for the in-package memory runtimes.

    Callers build per-operation request bodies and pass their auth header
    (if any) via the ``headers`` argument; everything else — retries, error
    mapping, response extraction, and lifecycle — lives here.
    """

    def __init__(
        self,
        *,
        base_url: str,
        timeout: float = 30.0,
        headers: dict[str, str] | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._client = httpx.Client(
            base_url=base_url.rstrip("/"),
            timeout=timeout,
            headers=headers or {},
            transport=transport,
        )

    def _sleep_backoff(self, attempt: int) -> None:
        time.sleep(_BASE_DELAY * (2**attempt) + random.uniform(0, _BASE_DELAY))

    def _request_with_retry(
        self, method: str, path: str, *, retry: bool = True, **kwargs: Any
    ) -> httpx.Response:
        """Issue a request, optionally retrying transport errors and 502/503/504.

        ``kwargs`` are forwarded unchanged to the httpx client on every attempt,
        so a write whose body already carries ``idempotency_key`` resends the
        same key on retry while read calls (which never set one) carry none on
        any attempt. ``retry=False`` makes a single attempt with no retries — for
        non-idempotent writes (CRUD creates) that carry no idempotency key, where
        a retry after the server committed could duplicate the record.
        """
        max_attempts = _MAX_ATTEMPTS if retry else 1
        for attempt in range(max_attempts):
            try:
                resp = self._client.request(method, path, **kwargs)
            except httpx.TransportError as exc:
                if attempt + 1 >= max_attempts:
                    raise MemoryConnectionError(str(exc), status=None) from exc
                self._sleep_backoff(attempt)
                continue
            if resp.status_code in _RETRYABLE_STATUS and attempt + 1 < max_attempts:
                self._sleep_backoff(attempt)
                continue
            return resp
        # Unreachable: the loop always returns or raises within max_attempts.
        raise MemoryConnectionError("retry loop exhausted", status=None)

    def _post(
        self,
        path: str,
        body: dict[str, Any],
        *,
        retry: bool = True,
        params: dict[str, Any] | None = None,
    ) -> httpx.Response:
        resp = self._request_with_retry(
            "POST", path, retry=retry, json=body, params=params
        )
        raise_for_status(resp)
        return resp

    def _get(self, path: str, params: dict[str, Any]) -> httpx.Response:
        """GET with the same retry loop and typed-error mapping as ``_post``."""
        resp = self._request_with_retry("GET", path, params=params)
        raise_for_status(resp)
        return resp

    def _get_optional(self, path: str, params: dict[str, Any]) -> httpx.Response | None:
        """GET that returns ``None`` when the memory itself is missing.

        A router 404 (an un-upgraded pod, or a route the backend does not
        have) is not a missing memory and still raises.
        """
        resp = self._request_with_retry("GET", path, params=params)
        if is_missing_memory(resp):
            return None
        raise_for_status(resp)
        return resp

    def _extract_list(
        self, resp: httpx.Response, key: str, what: str
    ) -> list[dict[str, Any]]:
        """Extract the list under ``key`` from a 200 response.

        A non-JSON body, a non-object payload, or a non-list value is surfaced
        as a typed ``MemoryServerError`` rather than a raw
        ``AttributeError``/``TypeError``; an absent or null value is treated as
        no results. ``what`` names the response in error messages (e.g.
        ``"search"`` or ``"taxonomic"``).
        """
        try:
            payload = resp.json()
        except ValueError as exc:
            raise MemoryServerError(
                f"the memory server returned a non-JSON {what} response",
                status=resp.status_code,
                response_text=resp.text,
            ) from exc
        if not isinstance(payload, dict):
            raise MemoryServerError(
                f"unexpected {what} response shape from the memory server",
                status=resp.status_code,
                response_text=resp.text,
            )
        value = cast("dict[str, Any]", payload).get(key)
        if value is None:
            return []
        if not isinstance(value, list):
            raise MemoryServerError(
                f"unexpected {what} response shape from the memory server",
                status=resp.status_code,
                response_text=resp.text,
            )
        return cast("list[dict[str, Any]]", value)

    def _json_object(self, resp: httpx.Response, what: str) -> dict[str, Any]:
        """Parse a 2xx body as a JSON object, mapping bad shapes to typed errors.

        A non-JSON body or a non-object payload on an otherwise successful
        response is surfaced as ``MemoryServerError`` rather than a raw
        ``ValueError``/``ValidationError`` escaping to the caller, keeping the
        success path inside the SDK's typed-error contract. ``what`` names the
        operation in the error message (e.g. ``"create semantic"``).
        """
        try:
            payload = resp.json()
        except ValueError as exc:
            raise MemoryServerError(
                f"the memory server returned a non-JSON {what} response",
                status=resp.status_code,
                response_text=resp.text,
            ) from exc
        if not isinstance(payload, dict):
            raise MemoryServerError(
                f"unexpected {what} response shape from the memory server",
                status=resp.status_code,
                response_text=resp.text,
            )
        return cast("dict[str, Any]", payload)

    def _memories(self, resp: httpx.Response) -> list[dict[str, Any]]:
        """Extract the ``memories`` list from a 200 search/discover response."""
        return self._extract_list(resp, "memories", "search")

    def _entries(self, resp: httpx.Response) -> list[dict[str, Any]]:
        """Extract the ``entries`` list from a 200 taxonomic-list response."""
        return self._extract_list(resp, "entries", "taxonomic")

    # Package-internal delegation surface used by _HttpMemoryRuntime and
    # _EmptyTenancyCrudClient (composition). Aliases without the leading
    # underscore satisfy pyright's reportPrivateUsage rule when delegates
    # reach across class boundaries.
    post = _post
    get = _get
    get_optional = _get_optional
    json_object = _json_object
    memories = _memories
    entries = _entries

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> _HttpTransport:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


__all__ = ["_HttpTransport"]

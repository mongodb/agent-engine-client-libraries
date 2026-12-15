"""The per-turn Orchestration Engine credential for the current execution.

The OE mints one token per ``/execute`` dispatch and verifies it on every
runtime callback. The runner holds it only in a ContextVar for the turn and
attaches it in the shared platform HTTP client, and only to requests whose
origin is the turn's OE, so no call site can forget it or send it elsewhere.

Mirrors TypeScript's ``agent-engine-runner-shared/src/execution_credential.ts``;
the origin-matching cases both runners must agree on live in
``shared-test-fixtures/execution_token_origin_cases.json``.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Optional, Union

import httpx

__all__ = [
    "EXECUTION_TOKEN_HEADER",
    "ExecutionCredential",
    "apply_execution_credential",
    "bind_execution_credential",
    "get_execution_credential",
    "strip_reserved_custom_headers",
]

EXECUTION_TOKEN_HEADER = "X-Agent-Engine-Execution-Token"
_RESERVED_HEADER_KEY = EXECUTION_TOKEN_HEADER.lower()


def _origin(url: Union[str, httpx.URL]) -> Optional[str]:
    """Normalized ``scheme://host:port``, or None for anything not absolute http(s).

    Explicit default ports collapse onto the implicit form so
    ``https://oe:443`` and ``https://oe`` compare equal, and a different port
    on the same host is a different origin.
    """
    try:
        parsed = url if isinstance(url, httpx.URL) else httpx.URL(url)
    except (httpx.InvalidURL, TypeError, ValueError):
        return None
    if parsed.scheme not in ("http", "https") or not parsed.host:
        return None
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    return f"{parsed.scheme}://{parsed.host}:{port}"


@dataclass(frozen=True)
class ExecutionCredential:
    """A turn's token plus the OE origins it may be presented to."""

    token: str
    trusted_origins: frozenset[str]

    def __repr__(self) -> str:
        # Invariant: dataclass reprs reach logs and tracebacks, so this one
        # never includes the token.
        return f"ExecutionCredential(token=<redacted>, trusted_origins={sorted(self.trusted_origins)!r})"

    @classmethod
    def for_oe(
        cls, token: Optional[str], *oe_urls: Optional[str]
    ) -> Optional["ExecutionCredential"]:
        """Build the credential for a dispatch, or None when there is nothing to send.

        ``oe_urls`` must already be trusted: the resolved service URL and the
        validated owner URL. An older OE, ``agentengine dev up``, and stage
        ``off`` send no token, and the runner then behaves exactly as before.
        """
        if not token:
            return None
        origins = frozenset(o for o in (_origin(u) for u in oe_urls if u) if o)
        if not origins:
            return None
        return cls(token=token, trusted_origins=origins)

    def trusts(self, url: Union[str, httpx.URL]) -> bool:
        origin = _origin(url)
        return origin is not None and origin in self.trusted_origins


_current_credential: ContextVar[Optional[ExecutionCredential]] = ContextVar(
    "current_execution_credential", default=None
)


def get_execution_credential() -> Optional[ExecutionCredential]:
    """Framework-internal. The credential bound to the current context, if any."""
    return _current_credential.get()


@contextmanager
def bind_execution_credential(credential: Optional[ExecutionCredential]) -> Iterator[None]:
    """Framework-internal. Bind ``credential`` for the dynamic extent of the block.

    Work that runs outside the turn's context — a heartbeat thread, a
    background task after the response, a callback redelivery — captures the
    credential when it is created and re-binds it here around its send. None
    still binds, so such work never inherits an unrelated caller's credential.
    """
    token = _current_credential.set(credential)
    try:
        yield
    finally:
        try:
            _current_credential.reset(token)
        except ValueError:
            # Invariant: reset never raises. An abandoned async generator is
            # finalized in another context, which drops this binding anyway,
            # and raising would replace the exception the block is exiting with.
            pass


def apply_execution_credential(headers: httpx.Headers, url: Union[str, httpx.URL]) -> None:
    """Set the reserved header on an outbound request, or make sure it is absent.

    A value already on the request is always removed first: whatever set it
    is not the runner's credential holder, and leaving it would let a tool,
    MCP server, or LLM URL receive (or forge) the credential.
    """
    headers.pop(EXECUTION_TOKEN_HEADER, None)
    credential = _current_credential.get()
    if credential is not None and credential.trusts(url):
        headers[EXECUTION_TOKEN_HEADER] = credential.token


def strip_reserved_custom_headers(
    headers: Optional[Mapping[str, str]],
) -> Optional[dict[str, str]]:
    """Drop a caller-supplied header that uses the reserved name, in any case."""
    if headers is None:
        return None
    return {k: v for k, v in headers.items() if k.lower() != _RESERVED_HEADER_KEY}

"""Shared request-body and URL-path helpers for HTTP memory clients.

Shared by the two HTTP CRUD clients (``MemoryClient`` and
``_EmptyTenancyCrudClient``) so both apply the same wire conventions.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any
from urllib.parse import quote


def utc_iso(moment: datetime | None) -> str | None:
    """``moment`` as an RFC 3339 UTC string; a naive datetime is taken as UTC."""
    if moment is None:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return moment.astimezone(UTC).isoformat().replace("+00:00", "Z")


def custom_save_body(
    *,
    content: str,
    metadata: Mapping[str, Any] | None,
    contextual_metadata: dict[str, Any] | None,
    tags: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    # The deprecated tags argument goes out under its own name: a platform
    # that predates the metadata fields accepts only that one.
    body: dict[str, Any] = {"content": content}
    if metadata is not None:
        body["metadata"] = dict(metadata)
    if tags is not None:
        body["tags"] = dict(tags)
    if contextual_metadata is not None:
        body["contextual_metadata"] = contextual_metadata
    return body


def custom_retrieve_body(
    *,
    query: str,
    top_k: int,
    metadata_filter: Mapping[str, Any] | None,
    tags: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {"query": query, "top_k": top_k}
    if metadata_filter is not None:
        body["metadata_filter"] = dict(metadata_filter)
    if tags is not None:
        body["tags"] = dict(tags)
    return body


def quote_path_segment(value: object) -> str:
    """URL-encode a value for interpolation as a single URL path segment.

    Memory ids are caller- or server-controlled strings; encoding keeps '?'
    and '#' from breaking the request's query string and '..' segments from
    traversing outside the memory route. Bare dot segments are
    refused outright: quote() leaves dots untouched, so an id of exactly '.'
    or '..' would survive encoding and collapse into a parent-path rewrite
    when the URL is parsed.
    """
    s = str(value)
    if not s or not s.strip():
        raise ValueError(f"Invalid memory id: empty or blank {s!r}")
    if s in (".", ".."):
        raise ValueError(f"Invalid memory id: bare dot segment {s!r}")
    return quote(s, safe="")

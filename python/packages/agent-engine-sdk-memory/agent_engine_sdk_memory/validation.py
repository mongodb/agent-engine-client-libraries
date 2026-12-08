"""Public validation helpers for Memory client callers."""

from __future__ import annotations

import math
from collections.abc import Mapping
from datetime import date, datetime
from typing import TYPE_CHECKING, cast

from agent_engine_sdk_memory._wire import utc_iso
from agent_engine_sdk_memory.errors import MemoryIdentityError
from agent_engine_sdk_memory.models import FormatStyle

if TYPE_CHECKING:
    from collections.abc import Sequence

    from agent_engine_sdk_memory.models import SourceSpec

__all__ = [
    "RunMetadataValue",
    "normalize_run_metadata",
    "require_positive_max_tokens",
    "require_session_for_stm",
    "require_valid_format_style",
    "require_valid_sources",
]

_MSG = "max_tokens must be a positive integer"

# The platform carries run metadata as JSON numbers, which are exact only up
# to this magnitude; a larger integer would come back as a different value
# after a pause or on a durable run.
_MAX_EXACT_INTEGER = 2**53 - 1

RunMetadataScalar = str | int | float | bool
RunMetadataValue = RunMetadataScalar | dict[str, RunMetadataScalar]


def require_positive_max_tokens(max_tokens: int | None) -> None:
    """Raise ``ValueError`` unless ``max_tokens`` is ``None`` or a positive ``int``.

    Rejects ``bool`` (a subclass of ``int``), floats (including NaN/inf), and
    other non-integers so invalid budgets never reach the wire. Type hints alone
    do not stop these at runtime.
    """
    if max_tokens is None:
        return
    # ``type(...) is int`` rejects bool; ``isinstance(..., int)`` would not.
    if type(max_tokens) is not int or max_tokens <= 0:
        raise ValueError(_MSG)


def require_valid_format_style(format_style: FormatStyle | str | None) -> None:
    """Raise ``ValueError`` unless ``format_style`` is ``None`` or a known style.

    The server coerces valid values case-insensitively but raises ``ValueError``
    on an unknown one, which its routes surface as a 500. Failing fast here
    turns a typo into a clear local error before any network I/O.
    """
    if format_style is None:
        return
    # FormatStyle members are str instances whose string content is the value,
    # so .lower() normalizes plain strings and enum members alike.
    try:
        FormatStyle(format_style.lower())
    except ValueError:
        valid = ", ".join(sorted(style.value for style in FormatStyle))
        raise ValueError(
            f"format_style must be one of: {valid}; got {format_style!r}"
        ) from None


def require_valid_sources(sources: Sequence[SourceSpec]) -> list[SourceSpec]:
    """Validate the per-source spec list for ``build_context_from_sources``.

    Returns the specs as a list. Raises ``ValueError`` if it is empty or lists a
    source more than once, mirroring the server's one-spec-per-source rule so a
    caller gets a clear local error instead of a 422. Shared by the public facade
    and the direct ``MemoryClient`` so both per-source paths reject the same
    inputs before any network I/O.
    """
    specs = list(sources)
    if not specs:
        raise ValueError("sources must contain at least one SourceSpec")
    # ``source`` is a string here because SourceSpec uses use_enum_values.
    seen = {spec.source for spec in specs}
    if len(seen) != len(specs):
        raise ValueError("each source may be listed at most once in 'sources'")
    return specs


def require_session_for_stm(
    sources: Sequence[SourceSpec], session_id: str | None
) -> None:
    """Reject a ``stm`` source spec unless a non-blank ``session_id`` is present.

    Short-term memory is scoped by conversation, so retrieving it without a
    session would silently return nothing. Raising ``MemoryIdentityError`` here
    (at the SDK boundary, before any network I/O) turns that into an explicit
    error instead of an empty result. A blank/whitespace ``session_id`` counts
    as unset, matching identity resolution elsewhere. Sources are strings here
    because SourceSpec uses use_enum_values.
    """
    if session_id and session_id.strip():
        return
    if any(spec.source == "stm" for spec in sources):
        raise MemoryIdentityError(
            "the 'stm' source requires a session_id; pass session_id= or bind "
            "one via the execution context"
        )


def normalize_run_metadata(metadata: object) -> dict[str, RunMetadataValue]:
    """Return ``metadata`` as the mapping stamped on a run's turns.

    Raises ``ValueError`` unless every key is a non-empty string and every
    value is one string, number, boolean or date, or a mapping of such keys
    to such values. The memory server checks a value against its declared
    type only when the project turns that check on, and the turns are written
    after the agent has answered, so a list or a deeper object would
    otherwise fail where the agent author cannot see it.

    A mapping value goes one level deep and is not empty. It is the form the
    memory server reads a declared key with one dot from: the declared key
    ``customer.tier`` is set as ``{"customer": {"tier": ...}}``.

    A key that starts with ``$`` or contains ``.`` is refused at both levels
    because the platform drops such keys when it stores a paused run, which
    would change the metadata of the turns recorded after the run continues.

    An integer beyond ±(2**53 - 1) is refused because the platform would
    round it when it stores a paused run or records a durable turn.

    A ``datetime`` becomes an RFC 3339 UTC string (naive taken as UTC) and a
    ``date`` an ISO 8601 date, the two forms the memory server reads as dates.
    """
    if not isinstance(metadata, Mapping):
        raise ValueError("run metadata must be a mapping of keys to values")
    normalized: dict[str, RunMetadataValue] = {}
    for key, value in cast("Mapping[object, object]", metadata).items():
        name = _run_metadata_key(key, parent=None)
        if not isinstance(value, Mapping):
            normalized[name] = _run_metadata_scalar(name, value, nestable=True)
            continue
        inner = cast("Mapping[object, object]", value)
        if not inner:
            raise ValueError(
                f"run metadata value for {name!r} must not be an empty mapping"
            )
        nested: dict[str, RunMetadataScalar] = {}
        for inner_key, inner_value in inner.items():
            inner_name = _run_metadata_key(inner_key, parent=name)
            nested[inner_name] = _run_metadata_scalar(
                f"{name}.{inner_name}", inner_value, nestable=False
            )
        normalized[name] = nested
    return normalized


def _run_metadata_key(key: object, *, parent: str | None) -> str:
    """Return ``key`` when the platform keeps it on a paused run."""
    if not isinstance(key, str) or not key:
        raise ValueError("run metadata keys must be non-empty strings")
    if key.startswith("$") or "." in key:
        message = f"run metadata key {key!r} must not start with '$' or contain '.'"
        if parent is None and "." in key and not key.startswith("$"):
            outer, _, rest = key.partition(".")
            if outer and rest and "." not in rest:
                message += (
                    f"; pass a key with one dot in nested form: "
                    f"{{{outer!r}: {{{rest!r}: ...}}}}"
                )
        raise ValueError(message)
    return key


def _run_metadata_scalar(
    path: str, value: object, *, nestable: bool
) -> RunMetadataScalar:
    """Return ``value`` in the form the memory server stores for ``path``."""
    if isinstance(value, datetime):
        return cast("str", utc_iso(value))
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, (str, bool)):
        return value
    if isinstance(value, int):
        if abs(value) > _MAX_EXACT_INTEGER:
            raise ValueError(
                f"run metadata value for {path!r} must be an integer between "
                f"-(2**53 - 1) and 2**53 - 1; pass a larger one as a string"
            )
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    allowed = "one string, number, boolean or date"
    if nestable:
        allowed += ", or a mapping of keys to such values"
    raise ValueError(
        f"run metadata value for {path!r} must be {allowed}; got {type(value).__name__}"
    )

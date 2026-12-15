"""422 bodies that must not echo a request value back to the caller."""

from __future__ import annotations

from typing import Any, Mapping, Sequence


def validation_errors_without_input(
    errors: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """The fields a redacting 422 handler may return.

    FastAPI's default body includes ``input`` and ``ctx``. On ``/execute``,
    ``input`` is the whole request, including the per-turn credential. The AER
    and Tool Pod handlers both decide this list; one copy is what keeps them
    from drifting apart.
    """
    shown = ("type", "loc", "msg")
    return [{key: error[key] for key in shown if key in error} for error in errors]

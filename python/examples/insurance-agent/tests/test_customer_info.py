"""Insurance example customer-info saves report the semantic-write outcome.

A queued write is accepted before it is saved. Memory off and a rejected
write must come back as statuses the model can relay, not as exceptions.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest
from agent_engine_sdk_memory import MemoryBadRequestError, MemoryNotSupportedError

from insurance_agent import main


class MemoryOff:
    """Memory whose semantic save raises, as the SDK does when memory is off."""

    def save_semantic(self, **kwargs: Any) -> Any:
        raise MemoryNotSupportedError("memory is not enabled for this agent")


class RejectedWrite:
    """Memory that rejects the write before queueing it."""

    def save_semantic(self, **kwargs: Any) -> Any:
        raise MemoryBadRequestError("label collision", status=409, code="conflict")


def _receipt(**overrides: Any) -> SimpleNamespace:
    fields: dict[str, Any] = {
        "id": None,
        "label": "user-1_name",
        "has_embedding": False,
        "acknowledged": True,
        "operation_id": "op-1",
        "operation_status": "queued",
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


class ReceiptMemory:
    def __init__(self, receipt: SimpleNamespace) -> None:
        self.receipt = receipt
        self.kwargs: dict[str, Any] | None = None

    def save_semantic(self, **kwargs: Any) -> SimpleNamespace:
        self.kwargs = kwargs
        return self.receipt


class StoredMemory:
    """get_semantic returns one finished customer fact and no related context."""

    def __init__(self, text: str | None) -> None:
        self.text = text

    def get_semantic(self, label: str, **kwargs: Any) -> dict[str, str] | None:
        if self.text is None or not label.endswith("_name"):
            return None
        return {"text": self.text}

    def build_context(self, **kwargs: Any) -> SimpleNamespace:
        return SimpleNamespace(formatted_context="")


def _save(monkeypatch: pytest.MonkeyPatch, memory: Any) -> dict[str, Any]:
    app = SimpleNamespace(get_current_user_id=lambda: "user-1", memory=memory)
    monkeypatch.setattr(main, "app", app)
    return json.loads(main.save_customer_info("name", "Max Marcon"))


def test_save_customer_info_with_memory_off_reports_memory_not_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = _save(monkeypatch, MemoryOff())

    assert result == {"status": "memory_not_enabled", "error": "Memory not enabled"}


def test_save_customer_info_rejected_write_reports_error_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = _save(monkeypatch, RejectedWrite())

    assert result["status"] == "rejected"
    assert result["info_key"] == "name"
    assert "label collision" in result["error"]


def test_save_customer_info_queued_write_is_pending_not_saved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    memory = ReceiptMemory(_receipt())
    result = _save(monkeypatch, memory)

    assert result == {
        "status": "pending",
        "message": "Write accepted and still processing. It is not saved yet.",
        "info_key": "name",
        "user_id": "user-1",
        "operation_status": "queued",
        "operation_id": "op-1",
    }
    assert memory.kwargs is not None
    assert memory.kwargs["label"] == "user-1_name"
    assert memory.kwargs["text"] == "Customer name: Max Marcon"


def test_save_customer_info_failed_operation_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = _save(monkeypatch, ReceiptMemory(_receipt(operation_status="failed")))

    assert result["status"] == "rejected"
    assert result["operation_status"] == "failed"
    assert result["user_id"] == "user-1"


def test_save_customer_info_unknown_non_terminal_status_is_pending(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = _save(
        monkeypatch,
        ReceiptMemory(_receipt(id="mem-1", operation_id=None, operation_status="processing")),
    )

    assert result["status"] == "pending"
    assert result["operation_status"] == "processing"
    assert result["user_id"] == "user-1"


def test_save_customer_info_completed_status_is_saved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = _save(
        monkeypatch,
        ReceiptMemory(_receipt(id=None, operation_id="op-1", operation_status="completed")),
    )

    assert result == {"status": "saved", "info_key": "name", "user_id": "user-1"}


def test_save_customer_info_unavailable_errors_report_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from agent_engine_sdk_memory import (
        MemoryConnectionError,
        MemoryNotProvisionedError,
        MemoryServerError,
    )

    cases: list[tuple[Exception, str]] = [
        (
            MemoryServerError("consolidation worker unavailable", status=503, code="unavailable"),
            "unavailable",
        ),
        (
            MemoryNotProvisionedError("project memory runtime is not yet reachable"),
            "not yet reachable",
        ),
        (
            MemoryConnectionError("failed to connect to memory service"),
            "failed to connect",
        ),
    ]
    for exc, expected_fragment in cases:

        class UnavailableMemory:
            def save_semantic(self, **kwargs: Any) -> Any:
                raise exc

        result = _save(monkeypatch, UnavailableMemory())

        assert result["status"] == "unavailable"
        assert result["info_key"] == "name"
        assert expected_fragment in result["error"]


def test_save_customer_info_unacknowledged_receipt_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = _save(
        monkeypatch,
        ReceiptMemory(_receipt(acknowledged=False, operation_status="queued")),
    )

    assert result["status"] == "rejected"
    assert result["operation_status"] == "queued"
    assert result["user_id"] == "user-1"


def test_save_customer_info_non_503_server_error_reraises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from agent_engine_sdk_memory import MemoryServerError

    class InternalErrorMemory:
        def save_semantic(self, **kwargs: Any) -> Any:
            raise MemoryServerError("internal error", status=500, code="internal")

    with pytest.raises(MemoryServerError):
        _save(monkeypatch, InternalErrorMemory())


def test_save_customer_info_inline_completion_is_saved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = _save(
        monkeypatch,
        ReceiptMemory(_receipt(id="mem-1", operation_id=None, operation_status=None)),
    )

    assert result == {"status": "saved", "info_key": "name", "user_id": "user-1"}


def test_recall_without_a_visible_fact_uses_conditional_processing_note(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = SimpleNamespace(get_current_user_id=lambda: "user-1", memory=StoredMemory(None))
    monkeypatch.setattr(main, "app", app)

    result = json.loads(main.recall_customer_info())

    assert result["found"] is False
    assert result["user_id"] == "user-1"
    assert "if a detail was accepted as pending" in result["message"].lower()
    assert "may still be processing" in result["message"].lower()
    assert "cannot confirm" in result["message"].lower()


def test_recall_includes_a_fact_with_conditional_processing_note(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = SimpleNamespace(
        get_current_user_id=lambda: "user-1",
        memory=StoredMemory("Customer name: Max Marcon"),
    )
    monkeypatch.setattr(main, "app", app)

    result = json.loads(main.recall_customer_info())

    assert result["found"] is True
    assert "name: Max Marcon" in result["profile"]
    assert "if a detail was accepted as pending" in result["processing_note"].lower()
    assert "cannot confirm" in result["processing_note"].lower()


def test_system_prompt_covers_pending_unavailable_and_unsaved_statuses() -> None:
    prompt = main.SYSTEM_PROMPT.lower()
    assert "returns `pending`" in prompt
    assert "returns `unavailable`, tell the customer you could not confirm" in prompt
    assert "any other status besides `saved`" in prompt
    assert "`error`" in prompt

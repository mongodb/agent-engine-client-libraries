"""Tests for in_agent_sandbox, which LLM builders use to skip the missing-key
check only where model calls never run."""

from __future__ import annotations

import pytest

from agent_engine_runner_shared import in_agent_sandbox


def test_in_agent_sandbox_is_true_in_the_agent_sandbox(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RUNNER_MODE", "aer")
    assert in_agent_sandbox() is True


def test_in_agent_sandbox_is_false_in_the_tool_sandbox(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RUNNER_MODE", "tool")
    assert in_agent_sandbox() is False


def test_in_agent_sandbox_is_false_when_runner_mode_is_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A plain local run has no RUNNER_MODE. It must not count as the agent
    # sandbox, or an LLM builder would skip its missing-key check there.
    monkeypatch.delenv("RUNNER_MODE", raising=False)
    assert in_agent_sandbox() is False


def test_in_agent_sandbox_is_false_when_runner_mode_is_unknown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RUNNER_MODE", "tool_function")
    assert in_agent_sandbox() is False

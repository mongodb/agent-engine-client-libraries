from __future__ import annotations

import asyncio
import importlib
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import HTTPException

from agent_engine_runner_shared.models import ExecuteRequest, StreamingResult

pytestmark = pytest.mark.asyncio


async def test_a_turn_longer_than_runner_execution_timeout_completes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from agent_engine_runner_shared.server import aer

    monkeypatch.setenv("RUNNER_EXECUTION_TIMEOUT", "0.05")
    importlib.reload(aer)
    try:
        runtime = Mock()
        runtime.build_graph = AsyncMock(return_value=None)
        runtime._memory_writer = None
        server = aer.AERServer(runtime)
        server._send_stream_chunk = AsyncMock()
        server._send_callback_body = AsyncMock()

        async def _slow_turn(*_args: Any) -> StreamingResult:
            await asyncio.sleep(0.3)
            return StreamingResult(content="finished", messages=[])

        server._execute_via_agent_stream = _slow_turn

        outcome: tuple[Any, ...]
        try:
            response = await server._handle_execute(
                ExecuteRequest(
                    execution_id="exec-long-turn",
                    message="hi",
                    platform_api_url="http://oe:8000",
                )
            )
            outcome = ("returned", response.status, response.result)
        except HTTPException as exc:
            outcome = ("raised", exc.status_code, exc.detail)
    finally:
        monkeypatch.delenv("RUNNER_EXECUTION_TIMEOUT")
        importlib.reload(aer)

    assert outcome == ("returned", "completed", "finished")

"""A lost durable attempt lease is reported as a runtime loss, not a failure.

When a durable turn's attempt lease is superseded (a stale fence), this worker
can no longer report an outcome. The work itself did not fail: the caller can
retry the turn. The AER tags the ERROR callback with
``metadata.error_code == "runtime_lost"`` so the platform records a retryable
runtime loss instead of an uncoded error.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import HTTPException

from agent_engine_runner_shared.generated.workflow.v1.common_pb2 import (
    WORKFLOW_ERROR_CODE_CONFLICT,
    WORKFLOW_ERROR_CODE_STALE_FENCE,
)
from agent_engine_runner_shared.models import ExecuteRequest
from agent_engine_runner_shared.secure_wrapper import LLMInvocationError
from agent_engine_runner_shared.server.chunk_types import (
    LLM_CREDENTIAL_REJECTED_ERROR_CODE,
    LLM_INVOCATION_ERROR_SOURCE,
    RUNTIME_LOST_ERROR_CODE,
)
from agent_engine_runner_shared.workflow import WorkflowClientError

pytestmark = pytest.mark.asyncio


def _make_server() -> Any:
    from agent_engine_runner_shared.server.aer import AERServer

    runtime = Mock()
    runtime.build_graph = AsyncMock(return_value=None)
    server = AERServer(runtime)
    server._send_stream_chunk = AsyncMock()
    server._send_callback_body = AsyncMock()
    return server


async def _run_failing_stream(server: Any, error: Exception) -> HTTPException:
    async def _stream(_agent, _ctx, _agent_input, _oe_url, _execution_id):
        raise error

    server._execute_via_agent_stream = _stream

    with pytest.raises(HTTPException) as exc_info:
        await server._handle_execute(
            ExecuteRequest(
                execution_id="exec-runtime-lost",
                message="hi",
                platform_api_url="http://oe:8000",
            )
        )
    return exc_info.value


async def test_stale_attempt_fence_is_reported_as_runtime_lost() -> None:
    server = _make_server()

    failure = await _run_failing_stream(
        server,
        WorkflowClientError(
            WORKFLOW_ERROR_CODE_STALE_FENCE,
            "stale workflow fence: attempt lease is no longer current",
        ),
    )

    assert failure.status_code == 500
    assert server._send_callback_body.await_count == 1
    callback = server._send_callback_body.await_args.args[1]
    assert callback["status"] == "ERROR"
    assert callback["metadata"] == {"error_code": RUNTIME_LOST_ERROR_CODE}


async def test_lost_attempt_supersedes_a_classified_cause() -> None:
    """The loss decides the record even when the underlying failure was coded.

    ``_report_failure`` re-raises the settlement failure ``from`` the worker's
    own error, so a credential rejection is still in the chain; neither
    outcome reached the platform, and only the loss is retryable.
    """
    server = _make_server()
    credential_rejection = LLMInvocationError(
        "provider rejected the configured API key",
        source=LLM_INVOCATION_ERROR_SOURCE,
        error_code=LLM_CREDENTIAL_REJECTED_ERROR_CODE,
    )
    try:
        raise credential_rejection
    except LLMInvocationError as original:
        try:
            raise WorkflowClientError(
                WORKFLOW_ERROR_CODE_STALE_FENCE,
                "stale workflow fence: attempt lease is no longer current",
            ) from original
        except WorkflowClientError as lost:
            await _run_failing_stream(server, lost)

    assert server._send_callback_body.await_count == 1
    callback = server._send_callback_body.await_args.args[1]
    assert callback["status"] == "ERROR"
    assert callback["metadata"] == {"error_code": RUNTIME_LOST_ERROR_CODE}


async def test_other_workflow_failures_stay_uncoded() -> None:
    server = _make_server()

    await _run_failing_stream(
        server,
        WorkflowClientError(WORKFLOW_ERROR_CODE_CONFLICT, "workflow conflict"),
    )

    callback = server._send_callback_body.await_args.args[1]
    assert (callback.get("metadata") or {}).get("error_code") is None

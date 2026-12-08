"""Run metadata set through ``app.memory`` reaches the turns the AER records."""

from __future__ import annotations

import asyncio
import contextvars
import logging
from datetime import date
from typing import Any
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest
from agent_engine_sdk import StreamEvent
from agent_engine_sdk_memory import Memory, MemoryNotSupportedError

from agent_engine_runner_shared.context import RunMetadataState
from agent_engine_runner_shared.memory_appbound import AppBoundRuntime
from agent_engine_runner_shared.models import ExecuteRequest, InterruptResult
from agent_engine_runner_shared.server.aer import AERServer

_CARRIER_KEY = "agent_engine_run_metadata"


def _memory() -> Memory:
    return Memory(runtime=AppBoundRuntime(MagicMock()))


class _Result:
    """A finished agent run that streams one assistant message."""

    def __await__(self):
        async def _noop() -> None:
            return None

        return _noop().__await__()

    async def __aiter__(self):
        yield StreamEvent(
            data={"response": "Done.", "messages": [{"role": "assistant", "content": "Done."}]},
            event="result",
        )


def _server(agent_step: Any) -> tuple[AERServer, list[Any]]:
    """An AER whose agent runs ``agent_step(ctx)`` and then completes or suspends.

    ``agent_step`` returns an ``InterruptResult`` to suspend the run, or None
    to let it complete. The returned list collects the ``RequestContext`` the
    framework adapter was handed.
    """
    runtime = Mock()
    runtime.build_graph = AsyncMock(return_value=None)
    runtime.org_id = None
    runtime._graph_builder = Mock()
    runtime._memory_writer = Mock()
    runtime.write_turn_async = Mock()
    server = AERServer(runtime)
    server._send_stream_chunk = AsyncMock()
    server._send_callback_body = AsyncMock()
    seen_contexts: list[Any] = []
    run_agent = server._execute_via_agent_stream

    async def _stream(agent, ctx, agent_input, oe_url, execution_id):
        seen_contexts.append(ctx)
        outcome = await agent_step(ctx)
        if outcome is not None:
            return outcome
        finished = Mock()
        finished.execute = Mock(return_value=_Result())
        return await run_agent(finished, ctx, agent_input, oe_url, execution_id)

    server._execute_via_agent_stream = _stream
    return server, seen_contexts


def _request(execution_id: str = "exec-1", **overrides: Any) -> ExecuteRequest:
    fields: dict[str, Any] = {
        "execution_id": execution_id,
        "message": "File a claim",
        "platform_api_url": "http://oe:8000",
        "user_id": "user-1",
        "session_id": "session-1",
    }
    fields.update(overrides)
    return ExecuteRequest(**fields)


def _suspension() -> InterruptResult:
    return InterruptResult(
        suspend_payload={"suspend_reason": "Need approval", "suspend_context": {}},
        messages=[{"role": "assistant", "content": "Checking your policy..."}],
        metadata={"checkpoint_id": "ckpt-1"},
    )


def _recorded_metadata(server: AERServer) -> Any:
    server.runtime.write_turn_async.assert_called_once()
    return server.runtime.write_turn_async.call_args.kwargs["metadata"]


async def test_metadata_set_during_run_is_stamped_on_the_recorded_turn() -> None:
    async def _agent(ctx):
        _memory().set_run_metadata({"tenant": "acme", "due": date(2026, 12, 6), "tier": 2})

    server, _ = _server(_agent)

    result = await server._handle_execute(_request())

    assert result.status == "completed"
    assert _recorded_metadata(server) == {"tenant": "acme", "due": "2026-12-06", "tier": 2}


async def test_run_without_metadata_records_turn_with_none() -> None:
    async def _agent(ctx):
        return None

    server, _ = _server(_agent)

    await server._handle_execute(_request())

    assert _recorded_metadata(server) is None


async def test_metadata_set_in_copied_context_reaches_the_recorded_turn() -> None:
    # Framework nodes run agent code in a copied context, where a plain
    # ContextVar.set would be invisible to the frame that records the turn.
    async def _agent(ctx):
        contextvars.copy_context().run(_memory().set_run_metadata, {"tenant": "acme"})

    server, _ = _server(_agent)

    await server._handle_execute(_request())

    assert _recorded_metadata(server) == {"tenant": "acme"}


async def test_changing_an_inner_object_after_set_does_not_change_the_recorded_turn() -> None:
    async def _agent(ctx):
        customer = {"tier": "gold"}
        _memory().set_run_metadata({"product": "apple", "customer": customer})
        customer["tier"] = "bronze"

    server, _ = _server(_agent)

    await server._handle_execute(_request())

    assert _recorded_metadata(server) == {"product": "apple", "customer": {"tier": "gold"}}


def test_changing_the_inner_object_returned_by_get_does_not_change_later_reads() -> None:
    state = RunMetadataState()
    held = {"product": "apple", "customer": {"tier": "gold"}}
    state.set(held)

    held["customer"]["tier"] = "bronze"
    read = state.get()
    assert read is not None
    read["customer"]["tier"] = "silver"

    assert state.get() == {"product": "apple", "customer": {"tier": "gold"}}


async def test_second_set_replaces_the_first() -> None:
    async def _agent(ctx):
        _memory().set_run_metadata({"tenant": "acme"})
        _memory().set_run_metadata({"region": "eu"})

    server, _ = _server(_agent)

    await server._handle_execute(_request())

    assert _recorded_metadata(server) == {"region": "eu"}


async def test_empty_mapping_clears_the_metadata() -> None:
    async def _agent(ctx):
        _memory().set_run_metadata({"tenant": "acme"})
        _memory().set_run_metadata({})

    server, _ = _server(_agent)

    await server._handle_execute(_request())

    assert _recorded_metadata(server) is None


async def test_concurrent_runs_keep_their_own_metadata() -> None:
    both_set = asyncio.Barrier(2)

    def _agent_for(tenant: str):
        async def _agent(ctx):
            _memory().set_run_metadata({"tenant": tenant})
            await both_set.wait()

        return _agent

    first, _ = _server(_agent_for("acme"))
    second, _ = _server(_agent_for("globex"))

    await asyncio.gather(
        first._handle_execute(_request("exec-a")),
        second._handle_execute(_request("exec-b", session_id="session-2")),
    )

    assert _recorded_metadata(first) == {"tenant": "acme"}
    assert _recorded_metadata(second) == {"tenant": "globex"}


def test_set_outside_an_agent_run_is_refused() -> None:
    with pytest.raises(MemoryNotSupportedError, match="only inside an agent run"):
        _memory().set_run_metadata({"tenant": "acme"})


async def test_suspended_run_stamps_pre_suspend_turn_and_reports_metadata_for_resume() -> None:
    async def _agent(ctx):
        _memory().set_run_metadata({"tenant": "acme"})
        return _suspension()

    server, _ = _server(_agent)

    result = await server._handle_execute(_request())

    assert result.status == "suspended"
    assert _recorded_metadata(server) == {"tenant": "acme"}
    callback = server._send_callback_body.call_args.args[1]
    assert callback["metadata"] == {"checkpoint_id": "ckpt-1", _CARRIER_KEY: {"tenant": "acme"}}


async def test_suspended_run_without_metadata_reports_only_adapter_state() -> None:
    async def _agent(ctx):
        return _suspension()

    server, _ = _server(_agent)

    await server._handle_execute(_request())

    callback = server._send_callback_body.call_args.args[1]
    assert callback["metadata"] == {"checkpoint_id": "ckpt-1"}


async def test_resumed_run_keeps_metadata_without_the_agent_setting_it_again() -> None:
    async def _agent(ctx):
        return None

    server, seen_contexts = _server(_agent)

    await server._handle_execute(
        _request(
            resume=True,
            metadata={"checkpoint_id": "ckpt-1", _CARRIER_KEY: {"tenant": "acme"}},
        )
    )

    assert _recorded_metadata(server) == {"tenant": "acme"}
    assert seen_contexts[0].metadata == {"checkpoint_id": "ckpt-1"}


async def test_nested_metadata_carried_across_a_pause_is_restored_on_resume(
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def _agent(ctx):
        return None

    server, _ = _server(_agent)
    carried = {"product": "apple", "customer": {"tier": "gold"}}

    with caplog.at_level(logging.WARNING):
        await server._handle_execute(
            _request(resume=True, metadata={"checkpoint_id": "ckpt-1", _CARRIER_KEY: carried})
        )

    assert _recorded_metadata(server) == {"product": "apple", "customer": {"tier": "gold"}}
    assert "unreadable" not in caplog.text


async def test_resumed_run_that_suspends_again_reports_the_metadata_again() -> None:
    async def _agent(ctx):
        return _suspension()

    server, _ = _server(_agent)

    await server._handle_execute(
        _request(
            resume=True,
            metadata={"checkpoint_id": "ckpt-0", _CARRIER_KEY: {"tenant": "acme"}},
        )
    )

    callback = server._send_callback_body.call_args.args[1]
    assert callback["metadata"] == {"checkpoint_id": "ckpt-1", _CARRIER_KEY: {"tenant": "acme"}}


@pytest.mark.parametrize(
    "carried",
    [{"tenant": {"nested": {"deep": "acme"}}}, {"$tenant": "acme"}, ["acme"], "acme"],
    ids=["two-levels-of-nesting", "reserved-key", "list", "string"],
)
async def test_resumed_run_drops_carried_metadata_the_agent_could_not_have_set(
    carried: Any,
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def _agent(ctx):
        return None

    server, seen_contexts = _server(_agent)

    with caplog.at_level(logging.WARNING):
        await server._handle_execute(
            _request(resume=True, metadata={"checkpoint_id": "ckpt-1", _CARRIER_KEY: carried})
        )

    assert _recorded_metadata(server) is None
    assert seen_contexts[0].metadata == {"checkpoint_id": "ckpt-1"}
    assert "Run metadata carried across the suspension is unreadable" in caplog.text

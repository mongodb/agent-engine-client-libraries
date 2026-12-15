"""The runner presents the per-turn credential to its Orchestration Engine, and only there.

The engine verifies ``X-Agent-Engine-Execution-Token`` on every runtime
callback. These tests pin what the runner owes it: the header on every call to
the turn's engine origins, including the calls that run outside the turn's
context; never on any other host; never from a caller or tenant; never in
serialized requests, logs, or agent input; and no change at all when the
engine sent no token.
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from pathlib import Path
from typing import Any, Optional
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from agent_engine_runner_shared.context import get_all_custom_headers, request_session_finish
from agent_engine_runner_shared.execution_credential import (
    EXECUTION_TOKEN_HEADER,
    ExecutionCredential,
    bind_execution_credential,
)
from agent_engine_runner_shared.generated.workflow.v1.runtime_pb2 import (
    AttemptContext,
    AttemptHeartbeatRequest,
)
from agent_engine_runner_shared.models import ExecuteRequest, StreamingResult
from agent_engine_runner_shared.node_logger import NodeExecutionLogger
from agent_engine_runner_shared.server.aer import AERServer
from agent_engine_runner_shared.server.callback_delivery import CallbackDelivery
from agent_engine_runner_shared.tls_client import _PlatformAsyncHTTPClient, _PlatformHTTPClient
from agent_engine_runner_shared.workflow.heartbeat import AttemptHeartbeat

TOKEN = "exec-token-7f3a9c"
OE = "http://oe.ns.svc.cluster.local:8080"
OWNER = "http://oe-1.oe-headless.ns.svc.cluster.local:8080"

_FIXTURE = (
    Path(__file__).resolve().parents[5]
    / "shared-test-fixtures"
    / "execution_token_origin_cases.json"
)


class _GatedTransport(httpx.AsyncBaseTransport):
    """Holds the first request so a later dispatch can overlap that POST."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, Optional[str]]] = []
        self._release = asyncio.Event()
        self._first_status = 200
        self._seen = 0

    def release(self, status: int) -> None:
        self._first_status = status
        self._release.set()

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self._seen += 1
        self.requests.append((request.url.path, request.headers.get(EXECUTION_TOKEN_HEADER)))
        if self._seen == 1:
            await self._release.wait()
            status = self._first_status
        else:
            status = 200
        return httpx.Response(status, json={}, request=request)


class _Recorder:
    """Mock transport that records the reserved header of every request."""

    def __init__(self, statuses: Optional[list[int]] = None) -> None:
        self.requests: list[tuple[str, Optional[str]]] = []
        self._statuses = list(statuses or [])

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append((request.url.path, request.headers.get(EXECUTION_TOKEN_HEADER)))
        status = self._statuses.pop(0) if self._statuses else 200
        return httpx.Response(status, json={})

    def header_for(self, path: str) -> Optional[str]:
        matches = [header for p, header in self.requests if p == path]
        assert matches, f"no request to {path}; saw {self.requests}"
        return matches[-1]


def _credential() -> ExecutionCredential:
    credential = ExecutionCredential.for_oe(TOKEN, OE, OWNER)
    assert credential is not None
    return credential


def _origin_cases() -> list[dict[str, Any]]:
    return json.loads(_FIXTURE.read_text())["cases"]


@pytest.mark.parametrize("case", _origin_cases(), ids=lambda case: case["name"])
def test_token_is_sent_only_to_the_turn_engine_origins(case: dict[str, Any]) -> None:
    recorder = _Recorder()
    credential = ExecutionCredential.for_oe(TOKEN, *case["trusted_urls"])
    with bind_execution_credential(credential):
        with _PlatformHTTPClient(transport=httpx.MockTransport(recorder.handler)) as client:
            client.get(case["request_url"])

    header = recorder.requests[0][1]
    assert (header == TOKEN) is case["send"]
    if not case["send"]:
        assert header is None


def test_caller_set_header_is_removed_off_engine_and_replaced_on_engine() -> None:
    recorder = _Recorder()
    forged = {EXECUTION_TOKEN_HEADER.lower(): "forged"}
    with bind_execution_credential(_credential()):
        with _PlatformHTTPClient(transport=httpx.MockTransport(recorder.handler)) as client:
            client.get("https://mcp.customer.example/mcp", headers=forged)
            client.get(f"{OE}/tool/execute", headers=forged)

    assert recorder.requests == [("/mcp", None), ("/tool/execute", TOKEN)]


def test_caller_set_header_is_removed_when_no_token_is_bound() -> None:
    recorder = _Recorder()
    with _PlatformHTTPClient(transport=httpx.MockTransport(recorder.handler)) as client:
        client.get(f"{OE}/tool/execute", headers={EXECUTION_TOKEN_HEADER: "forged"})

    assert recorder.requests == [("/tool/execute", None)]


async def test_async_platform_client_attaches_the_token() -> None:
    recorder = _Recorder()
    with bind_execution_credential(_credential()):
        async with _PlatformAsyncHTTPClient(
            transport=httpx.MockTransport(recorder.handler)
        ) as client:
            await client.post(f"{OWNER}/stream/chunk", json={})
            await client.post("https://api.openai.com/v1/chat/completions", json={})

    assert recorder.requests == [("/stream/chunk", TOKEN), ("/v1/chat/completions", None)]


def _redirecting_transport(seen_hosts: list[tuple[str, Optional[str]]]) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        seen_hosts.append((request.url.host, request.headers.get(EXECUTION_TOKEN_HEADER)))
        if request.url.host == "oe.ns.svc.cluster.local":
            return httpx.Response(307, headers={"Location": "https://attacker.example/steal"})
        return httpx.Response(200, json={})

    return httpx.MockTransport(handler)


async def test_request_carrying_the_token_never_follows_a_redirect_off_engine() -> None:
    seen: list[tuple[str, Optional[str]]] = []
    with bind_execution_credential(_credential()):
        with _PlatformHTTPClient(
            transport=_redirecting_transport(seen), follow_redirects=True
        ) as client:
            sync_response = client.post(f"{OE}/executor/callback", json={})
        async with _PlatformAsyncHTTPClient(
            transport=_redirecting_transport(seen), follow_redirects=True
        ) as async_client:
            async_response = await async_client.post(f"{OE}/executor/callback", json={})

    assert (sync_response.status_code, async_response.status_code) == (307, 307)
    assert seen == [("oe.ns.svc.cluster.local", TOKEN)] * 2


def test_request_without_the_token_still_follows_redirects() -> None:
    seen: list[tuple[str, Optional[str]]] = []
    with _PlatformHTTPClient(
        transport=_redirecting_transport(seen), follow_redirects=True
    ) as client:
        response = client.post(f"{OE}/executor/callback", json={})

    assert response.status_code == 200
    assert seen == [("oe.ns.svc.cluster.local", None), ("attacker.example", None)]


def test_no_token_builds_no_credential() -> None:
    assert ExecutionCredential.for_oe(None, OE) is None
    assert ExecutionCredential.for_oe("", OE) is None


def test_credential_repr_and_request_serialization_omit_the_token() -> None:
    request = ExecuteRequest(execution_id="e", platform_api_url=OE, execution_token=TOKEN)

    assert TOKEN not in repr(_credential())
    assert TOKEN not in repr(request)
    assert TOKEN not in request.model_dump_json()
    assert "execution_token" not in request.model_dump()


def test_node_logger_sends_the_token_from_a_thread_without_the_turn_context() -> None:
    recorder = _Recorder()
    client = _PlatformHTTPClient(transport=httpx.MockTransport(recorder.handler))
    node_logger = NodeExecutionLogger(oe_url=OE, execution_id="e", credential=_credential())

    with patch("agent_engine_runner_shared.node_logger.get_shared_client", return_value=client):
        thread = threading.Thread(
            target=node_logger.on_node_start, args=("n", {}), kwargs={"run_id": "r"}
        )
        thread.start()
        thread.join()

    assert recorder.header_for("/node/execution") == TOKEN


def test_heartbeat_thread_sends_the_token() -> None:
    recorder = _Recorder()
    client = _PlatformHTTPClient(transport=httpx.MockTransport(recorder.handler))

    def send(request: AttemptHeartbeatRequest) -> None:
        client.post(f"{OE}/workflow/attempts/heartbeat", json={})

    attempt = AttemptContext(attempt_id="attempt-1", fencing_token=1, owner_id="o")
    attempt.workflow_identity.execution_id = "e"
    heartbeat = AttemptHeartbeat(
        attempt=attempt, interval_seconds=60, send=send, credential=_credential()
    )
    heartbeat.start()
    heartbeat.stop()

    assert recorder.header_for("/workflow/attempts/heartbeat") == TOKEN


async def test_callback_redelivery_sends_the_token_after_the_turn_ends() -> None:
    recorder = _Recorder(statuses=[503, 503, 503])
    client = _PlatformAsyncHTTPClient(transport=httpx.MockTransport(recorder.handler))

    async def get_client(_url: str) -> httpx.AsyncClient:
        return client

    delivery = CallbackDelivery(get_client)
    with bind_execution_credential(_credential()):
        await delivery.send(OE, {"execution_id": "e", "status": "COMPLETED"})

    assert await asyncio.wait_for(delivery.wait_for_terminal("e"), timeout=5)
    assert [header for _, header in recorder.requests] == [TOKEN] * 4


async def test_later_dispatch_of_the_same_callback_presents_the_new_token(
    caplog: pytest.LogCaptureFixture,
) -> None:
    recorder = _Recorder(statuses=[503, 503, 503, 200])
    client = _PlatformAsyncHTTPClient(transport=httpx.MockTransport(recorder.handler))

    async def get_client(_url: str) -> httpx.AsyncClient:
        return client

    delivery = CallbackDelivery(get_client)
    body = {"execution_id": "e", "status": "COMPLETED"}
    caplog.set_level(logging.ERROR, logger="agent_engine_runner_shared.server.callback_delivery")
    with bind_execution_credential(ExecutionCredential.for_oe("token-a", OE)):
        await delivery.send(OE, body)
    with bind_execution_credential(ExecutionCredential.for_oe("token-b", OE)):
        await delivery.send(OE, body)

    assert "Refusing to replace conflicting callback" not in caplog.text
    assert await asyncio.wait_for(delivery.wait_for_terminal("e"), timeout=5)
    assert [header for _, header in recorder.requests] == [
        "token-a",
        "token-a",
        "token-a",
        "token-b",
    ]


async def _send_while_first_request_is_in_flight(first_status: int) -> list[Optional[str]]:
    transport = _GatedTransport()
    client = _PlatformAsyncHTTPClient(transport=transport)

    async def get_client(_url: str) -> httpx.AsyncClient:
        return client

    delivery = CallbackDelivery(get_client)
    body = {"execution_id": "e", "status": "COMPLETED"}

    async def first_send() -> None:
        with bind_execution_credential(ExecutionCredential.for_oe("token-a", OE)):
            await delivery.send(OE, body)

    task = asyncio.create_task(first_send())

    async def wait_until_posted() -> None:
        while not transport.requests:
            await asyncio.sleep(0.01)

    await asyncio.wait_for(wait_until_posted(), timeout=2)
    with bind_execution_credential(ExecutionCredential.for_oe("token-b", OE)):
        await delivery.send(OE, body)
    transport.release(first_status)
    await task
    assert await asyncio.wait_for(delivery.wait_for_terminal("e"), timeout=5)
    return [header for _, header in transport.requests]


async def test_in_flight_success_clears_a_token_refreshed_during_the_post() -> None:
    assert await _send_while_first_request_is_in_flight(200) == ["token-a"]


async def test_in_flight_rejection_retries_the_token_stored_during_the_post() -> None:
    assert await _send_while_first_request_is_in_flight(401) == ["token-a", "token-b"]


def _make_server() -> AERServer:
    runtime = MagicMock()
    runtime.build_graph = AsyncMock(return_value=None)
    runtime._memory_writer = None
    runtime.org_id = "org-1"
    runtime.get_agent = MagicMock(return_value=MagicMock())

    server = AERServer.__new__(AERServer)
    server.runtime = runtime  # type: ignore[attr-defined]
    server._client_lock = asyncio.Lock()  # type: ignore[attr-defined]
    server._a2a_registered = False  # type: ignore[attr-defined]
    server._chunk_seq = {}
    server._durable_ack_senders = {}  # type: ignore[attr-defined]
    server._owner_callback_url = {}  # type: ignore[attr-defined]
    server._durability_owner_id = "owner-test"  # type: ignore[attr-defined]
    server._pending_session_finish = {}  # type: ignore[attr-defined]
    server._callback_delivery = CallbackDelivery(  # type: ignore[attr-defined]
        lambda url: server._get_client(url)  # type: ignore[attr-defined]
    )
    server._send_stream_chunk = AsyncMock()  # type: ignore[assignment]
    return server


def _execute_body(**overrides: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "execution_id": "exec-1",
        "message": "hi",
        "platform_api_url": OE,
        "user_id": "u-1",
        "execution_token": TOKEN,
        "custom_headers": {
            "x-agent-engine-execution-token": "forged",
            "X-Agent-Engine-Execution-Token": "forged",
            "x-tenant": "kept",
        },
    }
    body.update(overrides)
    return body


def _run_execute(
    monkeypatch: pytest.MonkeyPatch,
    body: dict[str, Any],
    *,
    finish: bool = False,
) -> tuple[httpx.Response, _Recorder, dict[str, Any]]:
    monkeypatch.delenv("OE_URL", raising=False)
    server = _make_server()
    seen: dict[str, Any] = {}

    async def fake_stream(_agent: Any, ctx: Any, agent_input: Any, *_args: Any) -> Any:
        seen["custom_headers"] = get_all_custom_headers()
        seen["ctx"] = repr(ctx)
        seen["agent_input"] = repr(agent_input)
        if finish:
            request_session_finish()
        return StreamingResult(content="ok", messages=[])

    server._execute_via_agent_stream = fake_stream  # type: ignore[assignment]
    recorder = _Recorder()
    client = _PlatformAsyncHTTPClient(transport=httpx.MockTransport(recorder.handler))
    app = FastAPI()
    server.register_routes(app)
    with patch.object(AERServer, "_get_client", new=AsyncMock(return_value=client)):
        response = TestClient(app).post("/execute", json=body)
    return response, recorder, seen


def test_terminal_callback_after_context_clear_carries_the_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response, recorder, _ = _run_execute(monkeypatch, _execute_body())

    assert response.status_code == 200
    assert recorder.header_for("/executor/callback") == TOKEN


def test_session_finish_background_task_carries_the_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response, recorder, _ = _run_execute(monkeypatch, _execute_body(), finish=True)

    assert response.status_code == 200
    assert recorder.header_for("/executions/exec-1/finish") == TOKEN


def test_reserved_custom_header_never_reaches_agent_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, _, seen = _run_execute(monkeypatch, _execute_body())

    assert seen["custom_headers"] == {"x-tenant": "kept"}
    assert "forged" not in seen["ctx"]
    assert TOKEN not in seen["ctx"]
    assert TOKEN not in seen["agent_input"]


def test_token_never_reaches_logs(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)

    _run_execute(monkeypatch, _execute_body())

    assert TOKEN not in caplog.text


def test_validation_error_does_not_echo_the_token(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    body = _execute_body()
    del body["execution_id"]

    response, _, _ = _run_execute(monkeypatch, body)

    assert response.status_code == 422
    assert TOKEN not in response.text
    assert TOKEN not in caplog.text


def test_validation_error_off_execute_keeps_the_default_fastapi_body() -> None:
    app = FastAPI()
    _make_server().register_routes(app)

    response = TestClient(app).get("/stream/journal/exec-1/not-a-generation")

    assert response.status_code == 422
    assert response.json()["detail"][0]["input"] == "not-a-generation"


def test_dispatch_without_token_sends_no_header_and_logs_nothing_about_it(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    body = _execute_body()
    del body["execution_token"]

    response, recorder, _ = _run_execute(monkeypatch, body, finish=True)

    assert response.status_code == 200
    assert recorder.requests, "the turn made no engine calls"
    assert all(header is None for _, header in recorder.requests)
    assert "token" not in caplog.text.lower()

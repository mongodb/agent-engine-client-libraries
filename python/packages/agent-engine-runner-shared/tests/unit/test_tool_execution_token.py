"""A tool pod presents the credential it was given, and only to its engine.

The engine derives a tool-scope token and sends it on the tool /execute body.
The pod must hold it the way the agent runner holds its own token: out of the
request object, out of custom headers, and on callbacks whose origin is the
engine. A dispatch with no token sends nothing.
"""

from __future__ import annotations

from types import SimpleNamespace

import httpx
import pytest

from agent_engine_runner_shared.context import get_current_custom_headers
from agent_engine_runner_shared.execution_credential import EXECUTION_TOKEN_HEADER
from agent_engine_runner_shared.models import ToolPodExecuteRequest
from agent_engine_runner_shared.server.tool import ToolServer
from agent_engine_runner_shared.tls_client import _PlatformHTTPClient

TOKEN = "tool-scope-token"
OE = "http://oe.ns.svc.cluster.local:8080"
OTHER = "https://mcp.customer.example/mcp"


def _runtime(tool: object) -> SimpleNamespace:
    return SimpleNamespace(
        _tools={"my_tool": tool},
        _tool_definitions={},
        agent_config=SimpleNamespace(feature_enabled=lambda name, default=False: default),
    )


def test_request_serialization_omits_the_token() -> None:
    request = ToolPodExecuteRequest(
        execution_id="e",
        tool_name="t",
        arguments={},
        session_id="s",
        execution_token=TOKEN,
    )

    assert request.execution_token == TOKEN
    assert "execution_token" not in request.model_dump()
    assert TOKEN not in repr(request)

    bare = ToolPodExecuteRequest(execution_id="e", tool_name="t", arguments={}, session_id="s")
    assert bare.execution_token is None


@pytest.mark.asyncio
async def test_execute_presents_the_token_only_to_the_engine() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen[request.url.path] = request.headers.get(EXECUTION_TOKEN_HEADER)
        return httpx.Response(200, json={})

    def tool() -> str:
        seen["custom_headers"] = dict(get_current_custom_headers())
        seen["request_token"] = request.execution_token
        with _PlatformHTTPClient(transport=httpx.MockTransport(handler)) as client:
            client.post(f"{OE}/tool/result")
            client.post(OTHER)
        return "ok"

    request = ToolPodExecuteRequest(
        execution_id="exec-1",
        tool_name="my_tool",
        arguments={},
        session_id="session-1",
        oe_url=OE,
        execution_token=TOKEN,
        custom_headers={
            "X-Agent-Engine-Execution-Token": "forged",
            "x-tenant": "kept",
        },
    )

    response = await ToolServer(_runtime(tool))._handle_execute(request)

    assert response.status == "success"
    assert seen["/tool/result"] == TOKEN
    assert seen["/mcp"] is None
    assert seen["custom_headers"] == {"x-tenant": "kept"}
    assert seen["request_token"] is None
    assert request.execution_token is None


@pytest.mark.asyncio
async def test_execute_without_a_token_sends_no_header() -> None:
    seen: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers.get(EXECUTION_TOKEN_HEADER))
        return httpx.Response(200, json={})

    def tool() -> str:
        with _PlatformHTTPClient(transport=httpx.MockTransport(handler)) as client:
            client.post(f"{OE}/tool/result", headers={EXECUTION_TOKEN_HEADER: "forged"})
        return "ok"

    request = ToolPodExecuteRequest(
        execution_id="exec-1",
        tool_name="my_tool",
        arguments={},
        session_id="session-1",
        oe_url=OE,
    )

    response = await ToolServer(_runtime(tool))._handle_execute(request)

    assert response.status == "success"
    assert seen == [None]

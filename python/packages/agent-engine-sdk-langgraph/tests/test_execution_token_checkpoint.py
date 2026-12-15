"""The per-turn execution token never reaches a LangGraph checkpoint.

Checkpoints outlive the turn and are restored into later turns, so a
credential that leaked into graph state would be replayed after the engine
stopped trusting it. The token enters through ``POST /execute``; the saver
is checked after that path runs, and again after a second turn restores it.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from agent_engine_runner_shared.server.aer import AERServer
from agent_engine_runner_shared.tls_client import _PlatformAsyncHTTPClient
from agent_engine_sdk_langgraph.runtime import App

TOKEN = "exec-token-7f3a9c"
OE = "http://oe.test:8080"


@pytest.fixture(autouse=True)
def _tool_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RUNNER_MODE", "tool")
    monkeypatch.delenv("OE_URL", raising=False)
    monkeypatch.delenv("APP_ID", raising=False)


class _Runtime:
    """The slice of TenantRuntime ``/execute`` uses, backed by the test App."""

    def __init__(self, app: App) -> None:
        self._app = app
        self.app_name = "Token Checkpoint Agent"
        self.app_version = "1.0.0"
        self.memory_enabled = False
        self._memory_writer = None

    def warm_up_agent(self) -> bool:
        return False

    def note_checkpoint_wire_workspace_id(self, _wire_workspace_id: str | None) -> None:
        return None

    async def build_graph(self, agent_input: Any, ctx: Any) -> Any:
        return await self._app.build_graph(agent_input, ctx)

    def get_agent(
        self, callbacks: list[Any] | None = None, *, graph: Any = None
    ) -> Any:
        return self._app.get_agent(callbacks=callbacks, graph=graph)


def test_token_is_absent_from_saved_checkpoint_and_restored_state() -> None:
    from langgraph.graph import END, MessagesState, StateGraph

    app = App(app_name="Token Checkpoint Agent")
    saver = InMemorySaver()
    restored_states: list[str] = []

    @app.entrypoint
    def build() -> Any:
        def node(state: MessagesState) -> dict:
            restored_states.append(repr(state))
            return {"messages": [AIMessage("ok")]}

        graph = StateGraph(MessagesState)
        graph.add_node("node", node)
        graph.set_entry_point("node")
        graph.add_edge("node", END)
        return graph.compile(checkpointer=saver)

    server = AERServer(_Runtime(app))
    api = FastAPI()
    server.register_routes(api)
    client = _PlatformAsyncHTTPClient(
        transport=httpx.MockTransport(lambda _request: httpx.Response(200, json={}))
    )

    def execute(execution_id: str, message: str) -> httpx.Response:
        return TestClient(api).post(
            "/execute",
            json={
                "execution_id": execution_id,
                "session_id": "s1",
                "message": message,
                "platform_api_url": OE,
                "user_id": "u1",
                "execution_token": TOKEN,
            },
        )

    with patch.object(AERServer, "_get_client", new=AsyncMock(return_value=client)):
        first = execute("e1", "hi")
        saved = repr(saver.storage) + repr(saver.writes)
        second = execute("e2", "again")

    assert first.status_code == 200, first.text
    assert second.status_code == 200, second.text
    assert saver.storage, "the turn saved no checkpoint"
    assert TOKEN not in saved
    assert TOKEN not in repr(saver.storage) + repr(saver.writes)
    assert len(restored_states) == 2
    assert "hi" in restored_states[1], "the second turn did not restore the first"
    assert TOKEN not in restored_states[1]

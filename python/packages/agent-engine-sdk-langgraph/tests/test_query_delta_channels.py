"""The history reader returns what LangGraph reports as the session state when
``messages`` lives in a ``DeltaChannel`` (deep agent sessions), where most
checkpoints hold no message list."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Annotated, Any, TypedDict

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.channels.delta import DeltaChannel
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import _messages_delta_reducer
from langgraph.types import Command, interrupt

from agent_engine_sdk_langgraph import query as query_module
from agent_engine_sdk_langgraph.query import LangGraphQueryPlugin

TURNS = 3
THREAD_ID = "sess-delta:ws-1"


class _DeltaState(TypedDict):
    messages: Annotated[list[Any], DeltaChannel(_messages_delta_reducer)]


class _InMemoryMongoSaver:
    """InMemorySaver with the attributes the query plugin reads off MongoDBSaver."""

    def __init__(self, saver: InMemorySaver) -> None:
        self._saver = saver
        self.checkpoint_collection = None
        self.writes_collection = None
        self.serde = saver.serde

    def alist(self, config: Any, **kwargs: Any) -> Any:
        return self._saver.alist(config, **kwargs)

    async def aget_tuple(self, config: Any) -> Any:
        return await self._saver.aget_tuple(config)

    async def aget_delta_channel_history(self, **kwargs: Any) -> Any:
        return await self._saver.aget_delta_channel_history(**kwargs)


@pytest.mark.anyio
async def test_returns_the_messages_langgraph_reports_as_session_state() -> None:
    saver = InMemorySaver()

    def respond(state: _DeltaState) -> dict[str, Any]:
        return {"messages": [AIMessage(f"reply {len(state['messages'])}")]}

    builder: StateGraph[Any] = StateGraph(_DeltaState)
    builder.add_node("respond", respond)
    builder.add_edge(START, "respond")
    builder.add_edge("respond", END)
    graph = builder.compile(checkpointer=saver)
    config: Any = {"configurable": {"thread_id": THREAD_ID}}
    for turn in range(TURNS):
        await graph.ainvoke({"messages": [HumanMessage(f"question {turn}")]}, config)
    expected = (await graph.aget_state(config)).values["messages"]

    plugin = LangGraphQueryPlugin(_InMemoryMongoSaver(saver), workspace_id="ws-1")  # type: ignore[arg-type]
    response = await plugin.get_messages_for_session("sess-delta")

    assert len(expected) == TURNS * 2
    assert [message.content for message in response.messages] == [
        message.content for message in expected
    ]
    assert all(message.timestamp for message in response.messages)


@pytest.mark.anyio
async def test_includes_the_output_of_a_resumed_sibling_while_the_other_is_interrupted() -> (
    None
):
    saver = InMemorySaver()

    def approval_node(name: str) -> Any:
        def node(state: _DeltaState) -> dict[str, Any]:
            answer = interrupt(f"approve {name}?")
            return {"messages": [AIMessage(f"{name}: {answer}")]}

        return node

    builder: StateGraph[Any] = StateGraph(_DeltaState)
    builder.add_node("a", approval_node("a"))
    builder.add_node("b", approval_node("b"))
    builder.add_edge(START, "a")
    builder.add_edge(START, "b")
    builder.add_edge("a", END)
    builder.add_edge("b", END)
    graph = builder.compile(checkpointer=saver)
    config: Any = {"configurable": {"thread_id": THREAD_ID}}

    await graph.ainvoke({"messages": [HumanMessage("go")]}, config)
    pending = (await graph.aget_state(config)).tasks
    interrupt_id_of_a = (
        next(task for task in pending if task.name == "a").interrupts[0].id
    )
    await graph.ainvoke(Command(resume={interrupt_id_of_a: "yes"}), config)
    expected = (await graph.aget_state(config)).values["messages"]

    plugin = LangGraphQueryPlugin(_InMemoryMongoSaver(saver), workspace_id="ws-1")  # type: ignore[arg-type]
    response = await plugin.get_messages_for_session("sess-delta")

    contents = [message.content for message in response.messages]
    assert "a: yes" in contents
    assert contents == [message.content for message in expected]


@pytest.mark.anyio
async def test_includes_messages_from_tasks_that_finished_while_a_sibling_is_interrupted_before_and_after_resume() -> (
    None
):
    saver = InMemorySaver()

    def finishes(state: _DeltaState) -> dict[str, Any]:
        return {
            "messages": [
                AIMessage("finished sibling"),
                AIMessage("finished sibling again"),
            ]
        }

    def finishes_too(state: _DeltaState) -> dict[str, Any]:
        return {"messages": [AIMessage("finished too")]}

    def pauses(state: _DeltaState) -> dict[str, Any]:
        answer = interrupt("approve?")
        return {"messages": [AIMessage(f"approved: {answer}")]}

    builder: StateGraph[Any] = StateGraph(_DeltaState)
    builder.add_node("finishes", finishes)
    builder.add_node("finishes_too", finishes_too)
    builder.add_node("pauses", pauses)
    builder.add_edge(START, "finishes")
    builder.add_edge(START, "finishes_too")
    builder.add_edge(START, "pauses")
    builder.add_edge("finishes", END)
    builder.add_edge("finishes_too", END)
    builder.add_edge("pauses", END)
    graph = builder.compile(checkpointer=saver)
    config: Any = {"configurable": {"thread_id": THREAD_ID}}
    plugin = LangGraphQueryPlugin(_InMemoryMongoSaver(saver), workspace_id="ws-1")  # type: ignore[arg-type]

    def contents(messages: list[Any]) -> list[Any]:
        return [message.content for message in messages]

    await graph.ainvoke({"messages": [HumanMessage("go")]}, config)
    suspended = (await graph.aget_state(config)).values["messages"]
    suspended_contents = contents(suspended)
    for content in (
        "finished sibling",
        "finished sibling again",
        "finished too",
    ):
        assert content in suspended_contents
    assert suspended_contents.index("finished sibling") + 1 == suspended_contents.index(
        "finished sibling again"
    )
    suspended_response = await plugin.get_messages_for_session("sess-delta")
    assert contents(suspended_response.messages) == suspended_contents

    await graph.ainvoke(Command(resume="yes"), config)
    resumed = (await graph.aget_state(config)).values["messages"]
    resumed_response = await plugin.get_messages_for_session("sess-delta")
    assert contents(resumed_response.messages) == contents(resumed)


class _StubSaver:
    """Lists a fixed set of checkpoints newest-first; cancelled-turn lookups find none."""

    def __init__(self, checkpoints: list[Any]) -> None:
        self._checkpoints = checkpoints
        self.checkpoint_collection = None
        self.writes_collection = None
        self.serde = None

    async def alist(self, config: Any, **kwargs: Any) -> Any:
        if kwargs.get("filter"):
            return
        for checkpoint in self._checkpoints:
            yield checkpoint


def _listed_checkpoint(
    checkpoint_id: str,
    timestamp: str,
    *,
    messages: list[Any] | None,
    namespace: str = "",
    messages_version: int | None = 1,
) -> SimpleNamespace:
    channel_values = {} if messages is None else {"messages": messages}
    channel_versions = (
        {} if messages_version is None else {"messages": messages_version}
    )
    return SimpleNamespace(
        config={
            "configurable": {"checkpoint_id": checkpoint_id, "checkpoint_ns": namespace}
        },
        checkpoint={
            "ts": timestamp,
            "channel_values": channel_values,
            "channel_versions": channel_versions,
        },
        metadata={},
        pending_writes=[],
        parent_config=None,
    )


class _RebuildSpy:
    def __init__(self) -> None:
        self.tips: list[Any] = []

    async def __call__(self, saver: Any, tip: Any, max_checkpoints: int) -> Any:
        self.tips.append(tip)
        return [AIMessage("rebuilt", id="rebuilt")], {0: "t0"}


def _plugin(checkpoints: list[Any]) -> LangGraphQueryPlugin:
    return LangGraphQueryPlugin(_StubSaver(checkpoints), workspace_id="ws-1")  # type: ignore[arg-type]


@pytest.mark.anyio
async def test_rebuild_starts_from_the_newest_root_checkpoint_not_a_newer_subgraph_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spy = _RebuildSpy()
    monkeypatch.setattr(query_module, "load_delta_messages", spy)
    plugin = _plugin(
        [
            _listed_checkpoint("sub", "t3", messages=None, namespace="subagent:1"),
            _listed_checkpoint("root", "t2", messages=None),
            _listed_checkpoint("older", "t1", messages=None),
        ]
    )

    await plugin.get_messages_for_session("sess-delta")

    assert [tip["configurable"]["checkpoint_id"] for tip in spy.tips] == ["root"]


@pytest.mark.anyio
async def test_cancelled_turn_marker_at_the_tip_still_rebuilds_the_delta_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spy = _RebuildSpy()
    monkeypatch.setattr(query_module, "load_delta_messages", spy)
    plugin = _plugin(
        [
            _listed_checkpoint("marker", "t2", messages=[HumanMessage("stopped")]),
            _listed_checkpoint("delta", "t1", messages=None),
        ]
    )

    response = await plugin.get_messages_for_session("sess-delta")

    assert [tip["configurable"]["checkpoint_id"] for tip in spy.tips] == ["marker"]
    assert [message.content for message in response.messages] == ["rebuilt"]


@pytest.mark.anyio
async def test_thread_without_a_messages_channel_skips_the_checkpoint_walk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spy = _RebuildSpy()
    monkeypatch.setattr(query_module, "load_delta_messages", spy)
    plugin = _plugin(
        [_listed_checkpoint("only", "t1", messages=None, messages_version=None)]
    )

    await plugin.get_messages_for_session("sess-delta")

    assert spy.tips == []


@pytest.mark.anyio
async def test_hung_checkpoint_walk_raises_instead_of_reporting_an_empty_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def hang(*_: Any) -> Any:
        await asyncio.sleep(3600)

    monkeypatch.setattr(query_module, "load_delta_messages", hang)
    monkeypatch.setattr(query_module, "_DELTA_REBUILD_BUDGET_SECONDS", 0.01)
    plugin = _plugin([_listed_checkpoint("tip", "t1", messages=None)])

    with pytest.raises(asyncio.TimeoutError):
        await plugin.get_messages_for_session("sess-delta")

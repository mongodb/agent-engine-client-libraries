"""Rebuilding delta-channel messages from a hand-built checkpoint chain."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from langchain_core.messages import AIMessage

from agent_engine_sdk_langgraph.delta_messages import load_delta_messages

MAX_CHECKPOINTS = 100


class _ChainSaver:
    """Serves a linear chain of checkpoints; ``checkpoints[i]`` is the parent of ``[i + 1]``."""

    def __init__(self, checkpoints: list[Any]) -> None:
        self._by_id = {cp.config["id"]: cp for cp in checkpoints}

    async def aget_tuple(self, config: Any) -> Any:
        return self._by_id.get(config["id"])

    async def aget_delta_channel_history(self, **_: Any) -> Any:
        return {}


def _chain(*steps: tuple[str, list[Any]]) -> list[Any]:
    """Each step is (timestamp, pending writes); the last one is the tip."""
    checkpoints: list[Any] = []
    for position, (timestamp, writes) in enumerate(steps):
        checkpoints.append(
            SimpleNamespace(
                config={"id": position},
                checkpoint={"ts": timestamp, "channel_values": {}},
                pending_writes=writes,
                parent_config={"id": position - 1} if position else None,
            )
        )
    return checkpoints


def _message_write(task_id: str, text: str) -> tuple[str, str, list[Any]]:
    return (task_id, "messages", [AIMessage(text, id=text)])


@pytest.mark.anyio
async def test_message_timestamp_is_the_first_checkpoint_where_it_exists() -> None:
    checkpoints = _chain(
        ("t1", [_message_write("a", "m0")]),
        ("t2", [_message_write("b", "m1")]),
        ("t3", [_message_write("c", "m2")]),
    )

    result = await load_delta_messages(
        _ChainSaver(checkpoints), checkpoints[-1].config, MAX_CHECKPOINTS
    )

    assert result is not None
    messages, timestamps = result
    assert [message.content for message in messages] == ["m0", "m1", "m2"]
    assert timestamps == {0: "t2", 1: "t3", 2: "t3"}

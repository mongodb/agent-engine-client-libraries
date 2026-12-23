"""Rebuild a session's messages when ``messages`` lives in a ``DeltaChannel``.

Deep agents store the conversation as a delta channel: most checkpoints hold no
message list, and the messages live in per-step ``checkpoint_writes`` that
LangGraph replays on read. The history reader replays them the same way.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, cast

from langchain_core.runnables import RunnableConfig
from langgraph.channels.delta import DeltaChannel
from langgraph.graph.message import _messages_delta_reducer

MESSAGES_CHANNEL = "messages"


def _new_messages_channel() -> DeltaChannel[Any]:
    return DeltaChannel(
        cast(Callable[[Any, Sequence[Any]], Any], _messages_delta_reducer)
    )


def _checkpoint_ts(checkpoint_tuple: Any) -> str:
    return str(checkpoint_tuple.checkpoint.get("ts") or "")


def _message_writes(checkpoint_tuple: Any) -> list[Any]:
    return [
        write
        for write in checkpoint_tuple.pending_writes or []
        if write[1] == MESSAGES_CHANNEL
    ]


async def _load_chain_oldest_first(
    saver: Any, tip: RunnableConfig, max_checkpoints: int
) -> list[Any]:
    chain: list[Any] = []
    cursor: RunnableConfig | None = tip
    while cursor is not None and len(chain) < max_checkpoints:
        checkpoint_tuple = await saver.aget_tuple(cursor)
        if checkpoint_tuple is None:
            break
        chain.append(checkpoint_tuple)
        cursor = checkpoint_tuple.parent_config
    chain.reverse()
    return chain


async def load_delta_messages(
    saver: Any, tip: RunnableConfig, max_checkpoints: int
) -> tuple[list[Any], dict[int, str]] | None:
    """Reconstruct the messages at ``tip`` and when each index first appeared.

    Returns ``None`` when the thread has no ``messages`` channel at all.
    """
    chain = await _load_chain_oldest_first(saver, tip, max_checkpoints)
    if not chain:
        return None

    history = (
        await saver.aget_delta_channel_history(
            config=chain[0].config, channels=[MESSAGES_CHANNEL]
        )
    ).get(MESSAGES_CHANNEL, {})
    channel = _new_messages_channel().from_checkpoint(history.get("seed"))
    channel.replay_writes(history.get("writes", []))

    first_appearance_by_index: dict[int, str] = {}

    def record_appearances(timestamp: str) -> list[Any] | None:
        messages = channel.get() if channel.is_available() else None
        for index in range(len(messages or [])):
            first_appearance_by_index.setdefault(index, timestamp)
        return messages

    for checkpoint_tuple in chain:
        stored = checkpoint_tuple.checkpoint.get("channel_values", {}).get(
            MESSAGES_CHANNEL
        )
        if stored is not None:
            channel = _new_messages_channel().from_checkpoint(stored)
        record_appearances(_checkpoint_ts(checkpoint_tuple))
        channel.replay_writes(_message_writes(checkpoint_tuple))

    messages = record_appearances(_checkpoint_ts(chain[-1]))
    return None if messages is None else (messages, first_appearance_by_index)

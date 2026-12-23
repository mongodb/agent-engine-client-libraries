"""Tool-reveal content blocks are an Anthropic request feature.

``tool_addition`` and ``tool_removal`` blocks reveal or withdraw a deferred tool
mid conversation. Only an Anthropic client understands them, so every other
provider would receive a block type it rejects or misreads.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from langchain_core.messages import BaseMessage

from agent_engine_sdk_langgraph.chat_model import unwrap_chat_model

REVEAL_BLOCK_TYPES = frozenset({"tool_addition", "tool_removal"})
_USER_ROLE_TYPES = frozenset({"human", "tool"})


def _carries_reveal(message: BaseMessage) -> bool:
    content = message.content
    return isinstance(content, list) and any(
        isinstance(block, dict) and block.get("type") in REVEAL_BLOCK_TYPES
        for block in content
    )


def _is_reveal_message(message: BaseMessage) -> bool:
    return message.type == "system" and _carries_reveal(message)


def place_for_anthropic(messages: list[BaseMessage]) -> list[BaseMessage]:
    """Return ``messages`` with each reveal message where Anthropic accepts it.

    The platform records a reveal as a system message ahead of the user turn it
    applies to, so it follows the previous assistant message. Anthropic accepts
    an in-place system message only after a user turn (a human or tool message),
    either last or before an assistant message; after an assistant message the
    gateway answers 400 ``role 'system' must follow a 'user' message``, and
    ``langchain-anthropic`` hoists it into ``system`` and raises ``Received
    multiple non-consecutive system messages.`` The same hoist and raise happen
    when a user message, not an assistant one, follows the reveal. Blocks in a
    user message are rejected too (``only permitted within role "system"
    messages``).

    A non-leading reveal therefore counts as placed only when a user-role
    message precedes it and an assistant message (or nothing) follows it.
    Otherwise it moves, together with any consecutive reveal messages, behind
    the run of user-role messages that follows the run, because consecutive
    reveals are emitted as consecutive in-place system turns. The block content
    is untouched and only the request order changes: the caller's list is not
    mutated and the response is converted from the model output alone. A run
    with no following user turn stays where it is.
    """
    placed = list(messages)
    index = 1
    while index < len(placed):
        if not _is_reveal_message(placed[index]):
            index += 1
            continue
        run_end = index
        while run_end < len(placed) and _is_reveal_message(placed[run_end]):
            run_end += 1
        preceded_by_user = placed[index - 1].type in _USER_ROLE_TYPES
        followed_by_assistant = run_end == len(placed) or placed[run_end].type == "ai"
        if preceded_by_user and followed_by_assistant:
            index = run_end
            continue
        end = run_end
        while end < len(placed) and placed[end].type in _USER_ROLE_TYPES:
            end += 1
        if end == run_end:
            index = run_end
            continue
        run = placed[index:run_end]
        del placed[index:run_end]
        placed[end - len(run) : end - len(run)] = run
        index = end
    return placed


def ensure_model_supports_reveal(llm: Any, messages: list[BaseMessage]) -> None:
    """Raise when a reveal block is present but the client cannot honor it.

    The Anthropic client appends the tool-change beta headers whenever the
    blocks are present and never consults the model, so a model whose profile
    sets ``mid_conversation_tools`` to false (Claude Sonnet 5, the CLI
    default) sends a request the provider rejects or ignores. The capability
    must be positively declared: an unknown model name, or a client old
    enough to lack profile machinery, fails here with this error instead of
    silently dropping the block downstream. A custom model name that does
    support the feature declares it on the client's ``profile``.

    A request with no reveal block is not checked: a model without the
    capability that never receives one is configured fine.
    """
    if not any(_carries_reveal(message) for message in messages):
        return
    client = unwrap_chat_model(llm)
    profile = getattr(client, "profile", None)
    if isinstance(profile, Mapping) and profile.get("mid_conversation_tools") is True:
        return
    model = getattr(client, "model", None)
    raise ValueError(
        f"Model {model!r} cannot receive a tool_addition or tool_removal "
        "block: its model profile does not declare mid-conversation tool "
        "changes (mid_conversation_tools). Use a model that supports them, "
        "declare the capability in the client's profile for a custom model "
        "name, or stop emitting reveal blocks for this agent."
    )


def strip(messages: list[BaseMessage]) -> list[BaseMessage]:
    """Return ``messages`` without tool-reveal blocks.

    A message left with no blocks is dropped. Keeping it would strand an empty
    system message mid conversation, which the Anthropic and Bedrock formatters
    reject with ``Received multiple non-consecutive system messages.`` An empty
    message carries no turn semantics, so dropping it changes nothing else the
    provider sees. Messages are rebuilt, never mutated, because the caller's
    list may be reused by the agent pod.
    """
    stripped: list[BaseMessage] = []
    for message in messages:
        content = message.content
        if not isinstance(content, list) or not any(
            isinstance(block, dict) and block.get("type") in REVEAL_BLOCK_TYPES
            for block in content
        ):
            stripped.append(message)
            continue
        kept = [
            block
            for block in content
            if not (isinstance(block, dict) and block.get("type") in REVEAL_BLOCK_TYPES)
        ]
        if kept:
            stripped.append(message.model_copy(update={"content": kept}))
    return stripped

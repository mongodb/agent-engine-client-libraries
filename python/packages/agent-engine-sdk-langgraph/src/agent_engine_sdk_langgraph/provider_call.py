"""Apply the provider-specific shape of one LLM request.

The adapter's normal work is provider-neutral: convert platform messages, call
the client, convert the response back. A provider can still require a request
shape that no earlier stage can express — a marker that has to sit on one
specific block, say, which a wrapped model loses long before the provider call.

Those rules live in one module per provider. The adapter calls
:func:`prepare_provider_call` and never names a provider itself, so this
dispatcher is also the place a second provider would be wired in.
"""

from __future__ import annotations

from typing import Any, NamedTuple

from langchain_core.messages import BaseMessage

from agent_engine_sdk import Message
from agent_engine_sdk_langgraph import anthropic_cache, tool_reveal_blocks
from agent_engine_sdk_langgraph.messages import platform_messages_to_lc


class PreparedCall(NamedTuple):
    """Messages and call options ready to hand to the provider client."""

    messages: list[BaseMessage]
    options: dict[str, Any]


def prepare_tools(llm: Any, tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the bound-tool dicts in the shape ``llm.bind_tools`` needs.

    Only a deferred tool is rewritten, into the Anthropic dict that keeps
    ``defer_loading`` through the client's conversion. Every other tool is
    returned unchanged on every provider: the Anthropic client's own
    conversion already binds a raw JSON Schema dict under its ``title``, an
    OpenAI function dict, and a native Anthropic declaration, and rewriting
    those breaks the shapes it does not build itself. A non-Anthropic client
    gets the dicts without ``defer_loading``: the flag is inert there (the
    tool is eagerly visible) and LangChain forwards it on function-shaped
    tools into requests whose tool schema rejects it.

    Raises:
        ValueError: A deferred tool has no description. Without one the
            Anthropic conversion rebuilds the tool and drops the flag, so the
            tool would load eagerly instead of deferring.
    """
    if not anthropic_cache.matches(llm):
        return [_without_defer_loading(tool) for tool in tools]
    return [_anthropic_tool(tool) for tool in tools]


def _without_defer_loading(tool: dict[str, Any]) -> dict[str, Any]:
    """Return ``tool`` without ``defer_loading``, or unchanged when absent.

    The flag is meaningful only to an Anthropic client. On any other
    transport the tool loads eagerly regardless, and LangChain forwards the
    field on function-shaped tool dicts into the provider request, where
    OpenAI Chat Completions rejects it as an unknown parameter.
    """
    if "defer_loading" not in tool:
        return tool
    shaped = dict(tool)
    del shaped["defer_loading"]
    return shaped


_ANTHROPIC_TOOL_OPTIONAL_KEYS = (
    "strict",
    "cache_control",
    "input_examples",
    "allowed_callers",
)
"""Anthropic tool keys the OpenAI-shape rebuild does not build itself.

The Anthropic client forwards a dict carrying ``name``, ``description`` and
``input_schema`` verbatim into the request, so a tool that already set one of
these options keeps it when it arrives in that shape. The rebuild from the
OpenAI shape would drop them otherwise, silently disabling strict schema
adherence or tool cache control, so they are carried over. Only keys the
Anthropic tool definition accepts are copied; anything else is dropped because
the API rejects unknown keys.
"""


def _deferred_function_tool(tool: dict[str, Any]) -> dict[str, Any]:
    """Convert a deferred OpenAI-shaped tool to the Anthropic dict.

    The secure proxy serializes a bound LangChain tool as
    ``{type, function: {name, description, parameters}}`` with ``defer_loading``
    on the outer object. The Anthropic client rebuilds a tool from ``function``
    and drops the flag, so the model would see the tool before it is revealed.
    """
    function = tool.get("function")
    if not isinstance(function, dict):
        return tool
    flat = dict(function)
    flat["defer_loading"] = True
    return _anthropic_tool(flat)


def _anthropic_tool(tool: dict[str, Any]) -> dict[str, Any]:
    """Rewrite one deferred tool into the Anthropic dict; pass the rest through.

    A tool that does not defer is returned unchanged: the Anthropic client's
    own conversion binds every other shape correctly, and a rebuild here would
    drop Anthropic tool keys it does not know about or lose the name and
    arguments of a shape it does not build itself.
    """
    if tool.get("defer_loading") is not True:
        return tool
    if "function" in tool:
        return _deferred_function_tool(tool)
    description = tool.get("description")
    if not description:
        raise ValueError(
            f"Deferred tool {tool.get('name')!r} needs a description: "
            "a deferred tool on an Anthropic client must have one."
        )
    if "parameters" not in tool and isinstance(tool.get("input_schema"), dict):
        # Already in Anthropic shape: forward it verbatim with the flag, so
        # Anthropic tool keys this module does not know about
        # (``eager_input_streaming`` and whatever comes next) survive; only
        # the flag itself would be missing.
        shaped = dict(tool)
        shaped["defer_loading"] = True
        return shaped
    parameters = tool.get("parameters")
    if not isinstance(parameters, dict):
        # A deferred tool with no declared arguments still needs an
        # input_schema or the conversion rebuilds it and drops the flag.
        parameters = {"type": "object", "properties": {}}
    shaped: dict[str, Any] = {
        "name": tool.get("name"),
        "description": description,
        "input_schema": parameters,
    }
    for key in _ANTHROPIC_TOOL_OPTIONAL_KEYS:
        value = tool.get(key)
        if value is not None:
            shaped[key] = value
    shaped["defer_loading"] = True
    return shaped


def prepare_provider_call(
    llm: Any, messages: list[Message], options: dict[str, Any]
) -> PreparedCall:
    """Return the provider's request shape for one call.

    The caller's ``options`` are never mutated, and a provider with no rules
    here gets them back unchanged.

    Raises:
        ValueError: The request carries a tool-reveal block and the Anthropic
            client's model does not declare mid-conversation tool support.
    """
    lc_messages = platform_messages_to_lc(messages)
    if anthropic_cache.matches(llm):
        tool_reveal_blocks.ensure_model_supports_reveal(llm, lc_messages)
        prepared_messages, prepared_options = anthropic_cache.prepare(
            llm, tool_reveal_blocks.place_for_anthropic(lc_messages), options
        )
        return PreparedCall(prepared_messages, prepared_options)
    return PreparedCall(tool_reveal_blocks.strip(lc_messages), dict(options))

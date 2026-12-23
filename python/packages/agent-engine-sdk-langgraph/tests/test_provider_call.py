"""Tool-reveal blocks reach only Anthropic clients."""

from unittest.mock import MagicMock

import pytest
from agent_engine_sdk import (
    LLMToolSchema,
    Message,
    TextBlock,
    ToolAdditionBlock,
)
from langchain_anthropic import ChatAnthropic
from langchain_aws import ChatAnthropicBedrock, ChatBedrock
from langchain_core.messages import HumanMessage
from pydantic import SecretStr

from agent_engine_sdk_langgraph.llm_adapter import LangChainLLMAdapter
from agent_engine_sdk_langgraph.provider_call import (
    prepare_provider_call,
    prepare_tools,
)


def _tool_reference(tool_name: str) -> dict[str, object]:
    """The provider's reveal-block shape: a nested ``tool_reference``.

    A flat ``name`` is not the contract (Holly emits the nested form, and the
    gateway probes verified it), and the reference must point at a tool the
    request declares as deferred, which the payload tests bind.
    """
    return {
        "type": "tool_addition",
        "tool": {"type": "tool_reference", "name": tool_name},
    }


_REVEAL = ToolAdditionBlock.model_validate(_tool_reference("lookup"))


def _messages() -> list[Message]:
    return [Message(role="system", content=[TextBlock(text="hi"), _REVEAL])]


def test_non_anthropic_client_never_receives_tool_reveal_blocks():
    prepared = prepare_provider_call(MagicMock(), _messages(), {})

    assert prepared.messages[0].content == [{"type": "text", "text": "hi"}]


def test_non_anthropic_message_left_with_only_a_reveal_block_is_dropped():
    only_reveal = [Message(role="system", content=[_REVEAL])]

    prepared = prepare_provider_call(MagicMock(), only_reveal, {})

    assert prepared.messages == []


def test_non_anthropic_strip_does_not_strand_an_empty_system_message():
    """An empty system message mid conversation crashes the Bedrock formatter.

    With a system prompt ahead of it, the leftover message raises
    ``Received multiple non-consecutive system messages.`` after the strip that
    was meant to spare the client.
    """
    messages = [
        Message(role="system", content=[TextBlock(text="You are helpful.")]),
        Message(role="user", content=[TextBlock(text="hi")]),
        Message(role="system", content=[_REVEAL]),
    ]

    prepared = prepare_provider_call(MagicMock(), messages, {})

    assert [(m.type, m.content) for m in prepared.messages] == [
        ("system", [{"type": "text", "text": "You are helpful."}]),
        ("human", [{"type": "text", "text": "hi"}]),
    ]


def test_anthropic_client_receives_tool_reveal_blocks_unchanged():
    langchain_anthropic = pytest.importorskip("langchain_anthropic")
    client = langchain_anthropic.ChatAnthropic(
        model_name="claude-haiku-5-5", api_key="test-key"
    )

    prepared = prepare_provider_call(client, _messages(), {})

    blocks = prepared.messages[0].content
    assert _tool_reference("lookup") in [
        {k: v for k, v in b.items() if k != "cache_control"} for b in blocks
    ]


def test_bedrock_request_payload_keeps_tool_reveal_blocks():
    """The Bedrock client sends a placed reveal in the position it accepts.

    The model is named without a version suffix on purpose: a version-suffixed
    Bedrock inference ID does not resolve to a model profile in
    ``langchain-aws``, and without the profile the formatter hoists the reveal
    into ``system`` and raises, so the reveal feature needs a resolvable model
    name on Bedrock. The payload must carry the reveal as a system turn after
    the user turn it applies to, as a nested ``tool_reference`` with the
    matching deferred declaration bound on the same request — a flat name with
    no declaration is not a request the provider accepts.
    """
    client = ChatAnthropicBedrock(
        model="anthropic.claude-haiku-5-5",
        region_name="us-east-1",
        aws_access_key_id="test-key",
        aws_secret_access_key="test-secret",
    )
    bound = client.bind_tools(
        prepare_tools(
            client, [_lookup_schema(name="lookup_capital").to_langchain_dict()]
        )
    )

    prepared = prepare_provider_call(bound, _reveal_conversation(), {})
    payload = bound.bound._get_request_payload(
        prepared.messages, **bound.kwargs, **prepared.options
    )

    assert [m["role"] for m in payload["messages"]] == [
        "user",
        "assistant",
        "user",
        "system",
    ]
    # The cache marker the SDK's own cache module stamps is not part of the
    # placement contract, so it is filtered before comparing, as elsewhere.
    blocks = [
        {k: v for k, v in block.items() if k != "cache_control"}
        for block in payload["messages"][-1]["content"]
    ]
    assert blocks == [_tool_reference("lookup_capital")]
    # The reference points at a tool this request declares as deferred.
    (tool,) = payload["tools"]
    assert tool["name"] == "lookup_capital"
    assert tool["defer_loading"] is True


def test_chat_bedrock_never_receives_tool_reveal_blocks():
    """``ChatBedrock`` is not Anthropic-shaped, so reveal blocks are stripped.

    Its message formatter raises on a system message holding the block, so passing it
    through would fail the call.
    """
    client = ChatBedrock(
        model_id="anthropic.claude-sonnet-4-5-20250929-v1:0",
        region_name="us-east-1",
        aws_access_key_id="test-key",
        aws_secret_access_key="test-secret",
    )
    messages = [Message(role="system", content=[TextBlock(text="hi"), _REVEAL])]

    prepared = prepare_provider_call(client, messages, {})

    assert prepared.messages[0].content == [{"type": "text", "text": "hi"}]


def _lookup_schema(**overrides: object) -> LLMToolSchema:
    fields: dict[str, object] = {
        "name": "lookup",
        "description": "Look up the capital of a country.",
        "parameters": {
            "type": "object",
            "properties": {"country": {"type": "string"}},
            "required": ["country"],
        },
        "defer_loading": True,
    }
    fields.update(overrides)
    return LLMToolSchema.model_validate(fields)


def _anthropic_client() -> ChatAnthropic:
    return ChatAnthropic(
        model="claude-sonnet-4-5-20250929",
        api_key=SecretStr("test-key"),
    )


def test_deferred_tool_declare_turn_payload_is_exact_anthropic_shape():
    """Lock the declare-turn request: no ``parameters``, no other extra keys.

    The Anthropic API rejects unknown tool keys, and a dict without
    ``input_schema`` or ``description`` is rebuilt by the client conversion,
    which drops ``defer_loading`` and loads the tool eagerly. Mirrors the
    adapter's path: shape, bind, then build the real request payload.
    """
    client = _anthropic_client()
    tool = _lookup_schema()

    bound = client.bind_tools(prepare_tools(client, [tool.to_langchain_dict()]))
    payload = bound.bound._get_request_payload(
        [HumanMessage(content="hi")], **bound.kwargs
    )

    assert payload["tools"] == [
        {
            "name": "lookup",
            "description": "Look up the capital of a country.",
            "input_schema": {
                "type": "object",
                "properties": {"country": {"type": "string"}},
                "required": ["country"],
            },
            "defer_loading": True,
        }
    ]


def test_adapter_binds_the_anthropic_shape_for_an_anthropic_client():
    client = _anthropic_client()

    adapter = LangChainLLMAdapter(client, tools=[_lookup_schema()])

    (bound_tool,) = adapter._llm.kwargs["tools"]
    assert set(bound_tool) == {"name", "description", "input_schema", "defer_loading"}


def test_non_deferred_tool_keeps_its_canonical_shape_on_anthropic():
    """A tool that does not defer is never rewritten.

    The reshape read ``name`` and ``parameters`` off every Anthropic-bound
    tool; shapes that carry neither (a raw JSON Schema dict names itself by
    ``title``) bound with a null name and an empty argument schema. The
    client's own conversion binds them, so it gets them unchanged.
    """
    client = _anthropic_client()
    canonical = _lookup_schema(defer_loading=None).to_langchain_dict()

    (shaped,) = prepare_tools(client, [canonical])

    assert shaped is canonical


def test_non_deferred_json_schema_tool_binds_with_its_title_and_arguments():
    """Lock the pre-reveal binding of a raw JSON Schema tool: title as name.

    The request is the observable boundary: on the rewrite, the payload tool
    carried ``name: None`` and an empty ``input_schema``, and the API rejects
    both. Mirrors the adapter's path: shape, bind, build the real payload.
    """
    client = _anthropic_client()
    plain = {
        "title": "lookup_capital",
        "description": "Look up the capital of a country.",
        "type": "object",
        "properties": {"country": {"type": "string"}},
        "required": ["country"],
    }

    bound = client.bind_tools(prepare_tools(client, [plain]))
    payload = bound.bound._get_request_payload(
        [HumanMessage(content="hi")], **bound.kwargs
    )

    assert payload["tools"] == [
        {
            "name": "lookup_capital",
            "description": "Look up the capital of a country.",
            "input_schema": {
                "type": "object",
                "properties": {"country": {"type": "string"}},
                "required": ["country"],
            },
        }
    ]


def test_non_anthropic_client_gets_the_canonical_shape_without_the_defer_flag():
    """``defer_loading`` is meaningful only to an Anthropic client.

    On any other transport the tool is eagerly visible regardless, and
    LangChain forwards the field on function-shaped dicts into the request,
    where OpenAI Chat Completions rejects it as an unknown parameter. The
    canonical dict otherwise passes through unchanged.
    """
    canonical = _lookup_schema().to_langchain_dict()

    (shaped,) = prepare_tools(MagicMock(), [canonical])

    assert shaped == {
        key: value for key, value in canonical.items() if key != "defer_loading"
    }
    assert "defer_loading" not in shaped
    assert "input_schema" not in shaped


def test_non_anthropic_function_shaped_tool_loses_the_defer_flag():
    """The shape the secure proxy emits for a decorated tool leaked the flag.

    Verified against the pinned clients before the fix: ``ChatOpenAI``
    rebuilds a flat dict and drops it, but a ``{type, function}`` dict is
    forwarded as-is, so the request carried ``defer_loading`` and OpenAI
    Chat Completions rejected it. The wrapper shape survives; only the flag
    goes.
    """
    tool = {
        "type": "function",
        "function": {
            "name": "lookup",
            "description": "Look up a capital.",
            "parameters": _REAL_SCHEMA,
        },
        "defer_loading": True,
    }

    (shaped,) = prepare_tools(MagicMock(), [tool])

    assert "defer_loading" not in shaped
    assert shaped["function"]["name"] == "lookup"
    assert "defer_loading" not in shaped["function"]


def test_non_anthropic_tool_without_the_defer_flag_is_returned_as_is():
    tool = _lookup_schema(defer_loading=None).to_langchain_dict()

    (shaped,) = prepare_tools(MagicMock(), [tool])

    assert shaped is tool


def test_deferred_tool_without_description_fails_loudly_on_anthropic():
    client = _anthropic_client()
    tool = _lookup_schema(description=None)

    with pytest.raises(ValueError, match="lookup.*description"):
        prepare_tools(client, [tool.to_langchain_dict()])


def test_deferred_tool_without_parameters_gets_an_empty_object_schema():
    """A deferred zero-argument tool still needs an input_schema.

    ``parameters`` is optional on the canonical schema, and a dict without it
    misses the Anthropic passthrough, which would silently drop the flag.
    """
    client = _anthropic_client()
    tool = _lookup_schema(parameters=None)

    (shaped,) = prepare_tools(client, [tool.to_langchain_dict()])

    assert shaped["input_schema"] == {"type": "object", "properties": {}}
    assert shaped["defer_loading"] is True


def test_anthropic_client_receives_tool_reveal_in_request_payload():
    # A model that supports mid-conversation tools: the payload test is about
    # the request the provider accepts, not the guard.
    client = _haiku_client()
    prepared = prepare_provider_call(client, _messages(), {})

    payload = client._get_request_payload(prepared.messages)

    blocks = [
        block
        for message in payload["messages"]
        if isinstance(message["content"], list)
        for block in message["content"]
    ]
    assert any(block.get("type") == "tool_addition" for block in blocks) or any(
        block.get("type") == "tool_addition"
        for block in payload.get("system", [])
        if isinstance(block, dict)
    )


def test_reveal_on_a_model_without_mid_conversation_tools_fails_loudly():
    """Claude Sonnet 5 is the CLI default and its profile declines the feature.

    The client appends the tool-change beta headers without consulting the
    model, so the request reached the provider and failed there, or the block
    was dropped with only a warning. The guard names the model at the call.
    """
    client = ChatAnthropic(model="claude-sonnet-5", api_key=SecretStr("k"))

    with pytest.raises(ValueError, match="claude-sonnet-5.*mid_conversation_tools"):
        prepare_provider_call(client, _messages(), {})


def test_reveal_on_a_bedrock_model_without_mid_conversation_tools_fails_loudly():
    """The Bedrock client carries its own profile table; the same rule holds.

    ``anthropic.claude-sonnet-5`` resolves in ``langchain-aws`` with the
    capability declined, so a reveal bound for it fails at the call rather
    than at the provider.
    """
    client = ChatAnthropicBedrock(
        model="anthropic.claude-sonnet-5",
        region_name="us-east-1",
        aws_access_key_id="test-key",
        aws_secret_access_key="test-secret",
    )

    with pytest.raises(
        ValueError, match="anthropic.claude-sonnet-5.*mid_conversation_tools"
    ):
        prepare_provider_call(client, _messages(), {})


def test_reveal_on_a_model_with_no_profile_fails_loudly():
    """An unknown model name resolves no profile, so nothing declares support.

    The same silence applied to a client old enough to lack profile
    machinery: the formatter hoisted the reveal and dropped the block with
    a warning.
    """
    client = ChatAnthropic(model="my-finetune-42", api_key=SecretStr("k"))

    with pytest.raises(ValueError, match="my-finetune-42.*mid_conversation_tools"):
        prepare_provider_call(client, _messages(), {})


def test_a_request_without_reveal_blocks_needs_no_capability():
    """The guard is scoped to reveals.

    A model without mid-conversation tool support that never receives a
    reveal block is configured fine, and its requests pass unchanged.
    """
    client = ChatAnthropic(model="claude-sonnet-5", api_key=SecretStr("k"))

    prepared = prepare_provider_call(
        client, [Message(role="user", content=[TextBlock(text="hi")])], {}
    )

    assert [message.type for message in prepared.messages] == ["human"]


def test_a_declared_profile_unlocks_a_custom_model_name():
    """A custom alias that does support mid-conversation tools can say so."""
    client = ChatAnthropic(
        model="my-alias",
        api_key=SecretStr("k"),
        profile={"mid_conversation_tools": True},
    )

    prepared = prepare_provider_call(client, _messages(), {})

    assert any(
        isinstance(block, dict) and block.get("type") == "tool_addition"
        for block in prepared.messages[0].content
    )


_CAPITAL = ToolAdditionBlock.model_validate(_tool_reference("lookup_capital"))


def _reveal_conversation() -> list[Message]:
    """The turn-2 history: the reveal message sits between assistant and user."""
    return [
        Message(role="system", content="You are helpful."),
        Message(role="user", content="What is the symbol for gold?"),
        Message(role="assistant", content="Au."),
        Message(role="system", content=[_CAPITAL]),
        Message(role="user", content="What is the capital of Veloria?"),
    ]


def _haiku_client() -> ChatAnthropic:
    # A model whose profile sets mid_conversation_system_messages, so the
    # formatter's only remaining objection is where the system message sits.
    return ChatAnthropic(model_name="claude-haiku-5-5", api_key=SecretStr("k"))


def test_reveal_after_assistant_is_formatted_by_anthropic_client():
    """A reveal after an assistant message raised in the formatter.

    ``langchain-anthropic`` hoists a system message that follows an assistant
    message and then raises ``Received multiple non-consecutive system
    messages.``; the gateway rejects that position too.
    """
    client = _haiku_client()

    prepared = prepare_provider_call(client, _reveal_conversation(), {})
    payload = client._get_request_payload(prepared.messages)

    assert [m["role"] for m in payload["messages"]] == [
        "user",
        "assistant",
        "user",
        "system",
    ]
    assert payload["messages"][-1]["content"] == [_tool_reference("lookup_capital")]
    assert "What is the capital" in str(payload["messages"][2]["content"])


def test_reveal_before_assistant_keeps_its_place_after_the_user_turn():
    client = _haiku_client()
    messages = _reveal_conversation() + [
        Message(role="assistant", content="Veloria's capital is Aster."),
        Message(role="user", content="Thanks."),
    ]

    prepared = prepare_provider_call(client, messages, {})
    payload = client._get_request_payload(prepared.messages)

    assert [m["role"] for m in payload["messages"]] == [
        "user",
        "assistant",
        "user",
        "system",
        "assistant",
        "user",
    ]


def test_reveal_already_after_a_user_turn_is_not_moved():
    messages = [
        Message(role="system", content="You are helpful."),
        Message(role="user", content="hi"),
        Message(role="system", content=[_CAPITAL]),
        Message(role="assistant", content="ok"),
    ]

    prepared = prepare_provider_call(_haiku_client(), messages, {})

    assert [m.type for m in prepared.messages] == ["system", "human", "system", "ai"]


def test_reveal_moves_behind_a_run_of_tool_results():
    messages = [
        Message(role="system", content="You are helpful."),
        Message(role="user", content="hi"),
        Message(role="assistant", content="ok"),
        Message(role="system", content=[_CAPITAL]),
        Message(role="user", content="and now?"),
        Message(role="user", content="really?"),
    ]

    prepared = prepare_provider_call(_haiku_client(), messages, {})

    assert [m.type for m in prepared.messages] == [
        "system",
        "human",
        "ai",
        "human",
        "human",
        "system",
    ]


def test_reveal_before_a_second_user_turn_moves_behind_it():
    """A reveal ahead of a user turn that follows a user turn stayed put.

    ``langchain-anthropic`` holds the in-place system message back until an
    assistant message or the end of the list; the user message that follows
    makes it hoist the reveal into ``system`` instead, which raises ``Received
    multiple non-consecutive system messages.`` because the leading prompt is
    already there. The reveal moves behind both user messages.
    """
    messages = [
        Message(role="system", content="You are helpful."),
        Message(role="user", content="hi"),
        Message(role="system", content=[_CAPITAL]),
        Message(role="user", content="and now?"),
    ]

    client = _haiku_client()
    prepared = prepare_provider_call(client, messages, {})
    payload = client._get_request_payload(prepared.messages)

    assert [m.type for m in prepared.messages] == [
        "system",
        "human",
        "human",
        "system",
    ]
    assert payload["messages"][-1]["role"] == "system"
    assert payload["messages"][-1]["content"] == [_tool_reference("lookup_capital")]


_POPULATION = ToolAdditionBlock.model_validate(_tool_reference("lookup_population"))


def test_consecutive_reveals_move_together_behind_the_user_turn():
    """Only the last of consecutive reveals moved, stranding the first.

    The first reveal stayed behind the assistant turn, where the formatter
    hoists it and raises. Consecutive reveals are emitted as consecutive
    in-place system turns, so the whole run moves behind the user turn.
    """
    messages = [
        Message(role="system", content="You are helpful."),
        Message(role="user", content="What is the symbol for gold?"),
        Message(role="assistant", content="Au."),
        Message(role="system", content=[_CAPITAL]),
        Message(role="system", content=[_POPULATION]),
        Message(role="user", content="What is the capital of Veloria?"),
    ]

    client = _haiku_client()
    prepared = prepare_provider_call(client, messages, {})
    payload = client._get_request_payload(prepared.messages)

    assert [m.type for m in prepared.messages] == [
        "system",
        "human",
        "ai",
        "human",
        "system",
        "system",
    ]
    # The client merges consecutive system messages into one in-place turn
    # holding both blocks.
    assert payload["messages"][-1]["role"] == "system"
    assert payload["messages"][-1]["content"] == [
        _tool_reference("lookup_capital"),
        _tool_reference("lookup_population"),
    ]


def test_reveal_placement_does_not_mutate_the_caller_or_reach_other_clients():
    original = _reveal_conversation()
    snapshot = [(m.role, m.content) for m in original]

    prepare_provider_call(_haiku_client(), original, {})
    other = prepare_provider_call(MagicMock(), original, {})

    assert [(m.role, m.content) for m in original] == snapshot
    assert [m.type for m in other.messages] == ["system", "human", "ai", "human"]


def test_response_after_reordered_request_converts_unchanged(monkeypatch):
    """Only the request order changes; the model output converts as before."""
    from langchain_core.messages import AIMessage

    client = _haiku_client()
    seen: dict[str, object] = {}

    def fake_invoke(_self, messages, **_kwargs):
        seen["types"] = [m.type for m in messages]
        return AIMessage(
            content="Aster.",
            tool_calls=[],
            response_metadata={"stop_reason": "end_turn"},
        )

    monkeypatch.setattr(ChatAnthropic, "invoke", fake_invoke)

    response = LangChainLLMAdapter(client).invoke(_reveal_conversation())

    assert seen["types"] == ["system", "human", "ai", "human", "system"]
    assert response.content == "Aster."
    assert response.tool_calls in (None, [])


_REAL_SCHEMA = {
    "type": "object",
    "properties": {"country": {"type": "string"}},
    "required": ["country"],
}


@pytest.mark.parametrize("deferred", [True, False])
def test_tool_arriving_with_input_schema_keeps_its_arguments(deferred):
    tool = {
        "name": "lookup",
        "description": "Look up a capital.",
        "input_schema": _REAL_SCHEMA,
    }
    if deferred:
        tool["defer_loading"] = True

    (shaped,) = prepare_tools(_anthropic_client(), [tool])

    assert shaped["input_schema"] == _REAL_SCHEMA
    assert ("defer_loading" in shaped) is deferred


def test_parameters_win_over_input_schema_when_both_are_present():
    """A deferred tool rebuilt from the OpenAI shape takes its arguments from
    the canonical ``parameters``, not a stale ``input_schema``."""
    tool = {
        "name": "lookup",
        "description": "d",
        "parameters": _REAL_SCHEMA,
        "input_schema": {"type": "object", "properties": {"other": {}}},
        "defer_loading": True,
    }

    (shaped,) = prepare_tools(_anthropic_client(), [tool])

    assert shaped["input_schema"] == _REAL_SCHEMA


def test_deferred_native_tool_keeps_keys_the_reshape_does_not_build():
    """The rebuild dropped Anthropic tool keys outside its fixed carry-over list.

    ``eager_input_streaming`` is a valid Anthropic tool option set by the
    caller; rebuilding the dict from ``name``/``description``/``input_schema``
    plus a whitelist silently removed it from the request. A deferred tool
    already in Anthropic shape forwards verbatim with only the flag added.
    """
    client = _anthropic_client()
    tool = {
        "name": "lookup",
        "description": "Look up a capital.",
        "input_schema": _REAL_SCHEMA,
        "eager_input_streaming": True,
        "defer_loading": True,
    }

    bound = client.bind_tools(prepare_tools(client, [tool]))
    payload = bound.bound._get_request_payload(
        [HumanMessage(content="hi")], **bound.kwargs
    )

    assert payload["tools"][0]["eager_input_streaming"] is True
    assert payload["tools"][0]["defer_loading"] is True
    assert payload["tools"][0]["input_schema"] == _REAL_SCHEMA


def test_deferred_tool_with_neither_schema_key_gets_the_empty_object():
    tool = {"name": "lookup", "description": "d", "defer_loading": True}

    (shaped,) = prepare_tools(_anthropic_client(), [tool])

    assert shaped["input_schema"] == {"type": "object", "properties": {}}
    assert shaped["defer_loading"] is True


def test_anthropic_tool_options_survive_the_reshape():
    """The reshape dropped ``strict`` and ``cache_control``.

    A tool that had set strict schema adherence, or cache control on the tool
    definition, silently lost it: the client forwards those keys verbatim, but
    only when the dict still carries them.
    """
    tool = _lookup_schema(
        strict=True, cache_control={"type": "ephemeral", "ttl": "5m"}
    ).to_langchain_dict()

    (shaped,) = prepare_tools(_anthropic_client(), [tool])

    assert shaped["strict"] is True
    assert shaped["cache_control"] == {"type": "ephemeral", "ttl": "5m"}
    assert "parameters" not in shaped


def test_strict_tool_options_reach_the_anthropic_request():
    client = _anthropic_client()
    tool = _lookup_schema(strict=True).to_langchain_dict()

    bound = client.bind_tools(prepare_tools(client, [tool]))
    payload = bound.bound._get_request_payload(
        [HumanMessage(content="hi")], **bound.kwargs
    )

    assert payload["tools"][0]["strict"] is True


class _OpenAiShapedBoundTool:
    """A bound tool whose call schema is already the OpenAI function shape."""

    tool_call_schema = {
        "type": "function",
        "function": {
            "name": "lookup",
            "description": "Look up the capital of a country.",
            "parameters": _REAL_SCHEMA,
        },
    }
    extras = {"defer_loading": True}


def _serialized_deferred_function_tool() -> dict[str, object]:
    """The dict the secure proxy emits for a deferred OpenAI-shaped tool.

    A call schema that already carries ``function`` is kept as is and
    ``defer_loading`` is hoisted from the tool's extras, so the Tool Pod
    receives ``{type, function, defer_loading}``.
    """
    from agent_engine_runner_shared.secure_llm_proxy import SecureLLMProxy

    proxy = SecureLLMProxy(
        oe_url="http://oe.test",
        execution_id="exec-1",
        bound_tools=[_OpenAiShapedBoundTool()],
    )
    (schema,) = proxy._serialize_bound_tools()
    return schema.to_langchain_dict()


def test_deferred_function_shaped_tool_stays_deferred_for_anthropic():
    """A deferred tool serialized in the function shape loaded eagerly.

    ``prepare_tools`` passed function-shaped dicts through unchanged, and the
    Anthropic client's conversion rebuilds a tool from ``function`` and drops
    ``defer_loading``, so the tool was visible before its reveal. The whole
    path runs here: proxy serialization, the reshape, binding, and the request
    payload.
    """
    serialized = _serialized_deferred_function_tool()
    assert "function" in serialized and serialized["defer_loading"] is True

    client = _anthropic_client()
    bound = client.bind_tools(prepare_tools(client, [serialized]))
    payload = bound.bound._get_request_payload(
        [HumanMessage(content="hi")], **bound.kwargs
    )

    (tool,) = payload["tools"]
    assert tool["name"] == "lookup"
    assert tool["defer_loading"] is True
    assert "function" not in tool
    assert tool["input_schema"] == _REAL_SCHEMA


def test_non_deferred_function_shaped_tool_passes_through():
    tool = {
        "type": "function",
        "function": {
            "name": "lookup",
            "description": "Look up a capital.",
            "parameters": _REAL_SCHEMA,
        },
    }

    (shaped,) = prepare_tools(_anthropic_client(), [tool])

    assert shaped is tool

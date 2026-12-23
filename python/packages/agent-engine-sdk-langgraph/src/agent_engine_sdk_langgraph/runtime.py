"""LangChain SDK Runtime"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import inspect
import json
import logging
import os
import threading
import warnings
from collections.abc import Callable, Iterable, Sequence
from dataclasses import is_dataclass, replace
from functools import cache, wraps
from itertools import count
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal, cast, overload

if TYPE_CHECKING:
    from agent_engine_sdk_langgraph.hooks import (
        PrepareAgentInput,
        ResolveThreadId,
    )

from agent_engine_runner_shared import (
    ExternalAPICallError,
    RuntimeAgentConfig,
    RuntimeMode,
    SessionFinishStatus,
    SuspendPayload,
    TenantRuntime,
    ToolExecutionError,
    ToolPlatformError,
    decode_tool_failure,
    encode_tool_failure,
    request_session_finish,
)
from agent_engine_runner_shared.context import get_current_wrapper
from agent_engine_runner_shared.deprecations import warn_trace_options_removed
from agent_engine_runner_shared.generated.workflow.v1.common_pb2 import OperationPath
from agent_engine_runner_shared.mcp_lock import build_mcp_tools
from agent_engine_runner_shared.mcp_tools import (
    MCPConfigError,
    MCPToolBinding,
    make_mcp_tool_pod_callable,
    make_sync_mcp_tool_callable,
    mcp_server_network_hosts,
)
from agent_engine_runner_shared.memory_appbound import (
    AppBoundCrudClient,
    AppBoundRuntime,
)
from agent_engine_runner_shared.utils import (
    get_env_bool,
    get_env_float,
    normalize_optional_str,
)
from agent_engine_runner_shared.workflow import (
    UnknownOutcomePolicy,
    current_attempt_context,
    validate_on_unknown_outcome,
)
from agent_engine_runner_shared.workflow.context import (
    current_operation_path,
    current_step_ordinal,
    in_spawned_task,
    operation_path_scope,
)
from agent_engine_sdk import (
    AgentInput,
    BaseApp,
    OutputParser,
    RequestContext,
    ToolDefinition,
)
from agent_engine_sdk_memory import Memory
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.runnables.config import ContextThreadPoolExecutor
from langchain_core.tools import StructuredTool, ToolException
from langchain_core.tools import tool as lc_tool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.config import get_config
from langgraph.constants import CONFIG_KEY_CHECKPOINTER
from langgraph.errors import GraphBubbleUp
from langgraph.func import entrypoint, task
from langgraph.prebuilt.tool_node import msg_content_output

try:
    # LangGraph has no public form of the per-task scratchpad. Native OAuth
    # checkpoints need its call counter (the position of a call without an ID)
    # and its subgraph counter (to keep the child's explicit namespace). Without
    # it, native calls run directly: consent still rechecks the token gate, but
    # a continuation in a new process calls the provider again.
    from langgraph._internal._constants import CONFIG_KEY_SCRATCHPAD
except ImportError:  # pragma: no cover - depends on the installed LangGraph
    CONFIG_KEY_SCRATCHPAD = None

from agent_engine_sdk_langgraph.platform_checkpointer import PlatformCheckpointer
from agent_engine_sdk_langgraph.secure_llm import SecureWrappedLLM

logger = logging.getLogger(__name__)

# Product application name reported to MongoDB, so customers can attribute
# Agent Engine traffic.
_MONGO_APP_NAME = "Agent Engine"

_UNSET = object()  # Sentinel for "use default" -- distinct from None


@contextlib.contextmanager
def _traced_graph_build(*, cache_hit: bool):
    """Open a ``graph.build`` child span around graph materialization.

    No-ops if the optional ``tracing`` extra isn't installed, like
    ``AERServer._traced_step``. Covers only graph materialization, not the
    rest of ``get_agent`` (already covered by AER's ``aer.build_agent``
    span). Opens on a cache hit too (near-zero duration) so a trace can show
    the build was skipped rather than omitting the span.
    """
    try:
        from agent_engine_runner_shared.span_kinds import (
            OPENINFERENCE_SPAN_KIND,
            OpenInferenceSpanKind,
        )
        from agent_engine_runner_shared.span_names import ATTR_CACHE_HIT, GRAPH_BUILD
        from agent_engine_runner_shared.tracing import get_tracer
    except Exception:
        yield None
        return

    tracer = get_tracer("agent-engine-runner-shared.agent-engine-sdk-langgraph")
    with tracer.start_as_current_span(
        GRAPH_BUILD,
        attributes={
            OPENINFERENCE_SPAN_KIND: OpenInferenceSpanKind.CHAIN.value,
            ATTR_CACHE_HIT: cache_hit,
        },
    ) as span:
        yield span


def _durable_tool_message_id(tool_call_id: str) -> str | None:
    attempt = current_attempt_context()
    if attempt is None:
        return None
    message_id = (
        "durable-tool-result:"
        f"{attempt.workflow_identity.execution_id}:"
        f"{current_step_ordinal()}:{tool_call_id}"
    )
    if not in_spawned_task():
        return message_id
    # Send workers in one step may see the same ToolCall ID, so their results
    # also carry the worker's path. Other IDs keep their recorded form.
    path = json.dumps(
        [[s.name, s.ordinal] for s in current_operation_path().segments],
        separators=(",", ":"),
    ).encode()
    return f"{message_id}:{hashlib.sha256(path).hexdigest()}"


def _with_durable_tool_result_identity(
    wrapped_func: Callable[..., Any],
    *,
    tool_name: str,
) -> Callable[..., Any]:
    """Stamp platform-generated tool results before LangGraph's reducer runs."""

    @wraps(wrapped_func)
    def invoke(**kwargs: Any) -> Any:
        result = wrapped_func(**kwargs)
        tool_call_id = kwargs.get("tool_call_id")
        if not isinstance(tool_call_id, str) or not tool_call_id:
            return result
        message_id = _durable_tool_message_id(tool_call_id)
        if message_id is None:
            return result

        content, artifact = result
        message = ToolMessage(
            content=cast(Any, msg_content_output(content)),
            artifact=artifact,
            tool_call_id=tool_call_id,
            name=tool_name,
            id=message_id,
        )
        # The StructuredTool uses content_and_artifact to preserve the existing
        # wire contract. Putting the artifact on the ToolMessage makes LangChain
        # return that message unchanged when it unwraps this tuple.
        return message, None

    return invoke


def _native_checkpoint_saver(
    configurable: dict[str, Any],
) -> BaseCheckpointSaver[Any] | None:
    """Return the saver a native OAuth child checkpoint can use, or None to run the call directly.

    The child needs LangGraph's private task scratchpad, and it runs on its own
    event loop in a worker thread, so the saver must serve async calls without
    binding to the caller's loop: MongoDBSaver and InMemorySaver do. Anything
    else logs one warning and the call runs directly, without a recorded result.
    """
    from langgraph.checkpoint.mongodb import MongoDBSaver

    scratchpad = (
        None
        if CONFIG_KEY_SCRATCHPAD is None
        else configurable.get(CONFIG_KEY_SCRATCHPAD)
    )
    if not (
        is_dataclass(scratchpad)
        and callable(getattr(scratchpad, "call_counter", None))
        and callable(getattr(scratchpad, "subgraph_counter", None))
    ):
        _warn_native_checkpoint_unsupported(
            "this LangGraph version has no compatible task scratchpad"
        )
        return None
    checkpointer = configurable.get(CONFIG_KEY_CHECKPOINTER)
    saver = (
        checkpointer.native
        if isinstance(checkpointer, PlatformCheckpointer)
        else checkpointer
    )
    if saver is None:
        _warn_native_checkpoint_unsupported("the graph has no native checkpointer")
        return None
    if not isinstance(saver, (MongoDBSaver, InMemorySaver)):
        _warn_native_checkpoint_unsupported(
            f"a {type(saver).__name__} checkpointer may be bound to the caller's event loop"
        )
        return None
    return saver


@cache
def _warn_native_checkpoint_unsupported(reason: str) -> None:
    """Log once per reason that native OAuth calls run unrecorded and unisolated in their node."""
    logger.warning(
        "Native checkpoint OAuth tools run in their graph node without recording "
        "their result, and a consent answer can satisfy a later interrupt in that "
        "node: %s",
        reason,
    )


def _same_arguments(left: Any, right: Any) -> bool:
    """Return whether two argument values match in both type and value.

    Python equality treats True, 1 and 1.0 as equal, but they are different
    JSON arguments to the provider. TypeScript also tells true from 1; 1 and
    1.0 are one number there, so Python is deliberately stricter. A replay
    compares a call with its own stored arguments, which keep their types, so
    the stricter check does not reject a genuine replay. Dict keys are compared
    the same way, since they serialize as "true", "1" and "1.0". Containers
    match by kind: the checkpoint serializer reads a dict or list subclass back
    as a plain dict or list.
    """
    if isinstance(left, dict) and isinstance(right, dict):
        # A lookup finds an equal key of another type, so compare the stored key.
        right_keys = {key: key for key in right}
        return len(left) == len(right) and all(
            key in right_keys
            and type(right_keys[key]) is type(key)
            and _same_arguments(value, right[key])
            for key, value in left.items()
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_same_arguments, left, right))
    return type(left) is type(right) and bool(left == right)


def _with_oauth_task(
    wrapped_func: Callable[..., Any], *, tool_name: str
) -> tuple[Callable[..., Any], Callable[..., Any]]:
    """Isolate each OAuth wait from sibling ToolNode calls while OE retains effect identity.

    Durable tasks carry genuine resource results. Their parent can pause again
    without consuming the consent answer. On a native checkpoint execution each
    call runs as a child entrypoint whose checkpoint, under the graph's own
    saver, records the tool, its arguments and its result or its own failure,
    keyed by tool-call ID. A direct call without an ID is keyed by its
    position, so it also requires stable call order. Returns the sync and async
    tool functions.
    """

    def execute(arguments: dict[str, Any], segments: list[tuple[str, int]]) -> Any:
        """Keep OE activities at the original graph path despite the task's native namespace."""
        path = OperationPath()
        for name, ordinal in segments:
            path.segments.add(name=name, ordinal=ordinal)
        with operation_path_scope(path):
            return tool_name, arguments, wrapped_func(**dict(arguments))

    dispatch = task(name=f"delegated_oauth_{tool_name}")(execute)

    def validate_identity(
        recorded_name: str,
        recorded_arguments: dict[str, Any],
        arguments: dict[str, Any],
    ) -> None:
        """Reject a checkpoint slot belonging to another tool or another argument set."""
        if recorded_name != tool_name:
            raise ToolExecutionError(
                "OAuth tool identity changed during checkpoint replay"
            )
        if not _same_arguments(recorded_arguments, arguments):
            raise ToolExecutionError(
                "OAuth tool arguments changed during checkpoint replay"
            )

    @task(name="delegated_oauth_identity")
    def native_identity(
        name: str, arguments: dict[str, Any]
    ) -> tuple[str, dict[str, Any]]:
        """Checkpoint call identity before the native resource task can pause or produce an effect."""
        return name, arguments

    @entrypoint()
    def native_bound_call(call_input: dict[str, Any]) -> Any:
        """Retain the pre-effect binding and resource operation in one native child checkpoint.

        Returns the tool name, arguments, result and the call's own failure as
        ``encode_tool_failure`` records it (None when the call succeeded).
        """
        # Reentry may load the child's old input. Current caller arguments are
        # request configuration, so they still detect a changed unfinished slot.
        arguments, segments = get_config().get("configurable", {})[
            "_agent_engine_oauth_call"
        ]
        recorded_name, recorded_arguments = native_identity(
            tool_name, call_input["arguments"]
        ).result()
        validate_identity(recorded_name, recorded_arguments, arguments)
        try:
            return (*execute(arguments, segments), None)
        except ToolPlatformError:
            # The platform, not the call, failed, and the tool may have run.
            # Recording it would replay a platform fault as the call's outcome.
            raise
        except ToolExecutionError as error:
            # The call's own failure completes the child, so a rerun of the node
            # reports it again instead of calling the provider once more.
            # Pauses and policy denials are not tool errors and stay unrecorded.
            return tool_name, arguments, None, encode_tool_failure(error)

    def native_config(
        arguments: dict[str, Any], segments: list[tuple[str, int]]
    ) -> RunnableConfig:
        """Bind an independent native child to its ToolNode ID or direct-call position."""
        parent_config = get_config()
        parent_values = parent_config.get("configurable", {})
        # _native_checkpoint_saver() admits a native call only when the
        # scratchpad key exists.
        scratchpad_key = cast(str, CONFIG_KEY_SCRATCHPAD)
        scratchpad = parent_values[scratchpad_key]
        ordinal = scratchpad.call_counter()
        call_id = arguments.get("tool_call_id")
        # ToolNode callbacks can reorder worker admission without changing the
        # model's calls. Hash its injected ID into a delimiter-safe namespace;
        # direct calls without an ID retain their positional replay contract.
        slot = (
            "tool:" + hashlib.sha256(call_id.encode()).hexdigest()
            if isinstance(call_id, str) and call_id
            else str(ordinal)
        )
        configurable = {
            **parent_values,
            "_agent_engine_oauth_call": (arguments, segments),
            "checkpoint_ns": f"{parent_values.get('checkpoint_ns', '')}|delegated_oauth:{slot}",
            # This call already has an explicit namespace. Prevent the child
            # loop from adding another automatic subgraph ordinal to it.
            scratchpad_key: replace(scratchpad, subgraph_counter=count().__next__),
        }
        configurable.pop("checkpoint_id", None)
        return {**parent_config, "max_concurrency": 0, "configurable": configurable}

    def native_dispatch(arguments: dict[str, Any], config: RunnableConfig) -> Any:
        """Start or resume this native call's checkpoint without waiting for a parent executor permit."""
        saved = native_bound_call.get_state(config)
        child_input = None if saved.created_at is not None else {"arguments": arguments}
        return asyncio.run(native_bound_call.ainvoke(child_input, config=config))

    def restore(arguments: dict[str, Any], outcome: Any) -> tuple[Any, Any]:
        """Bind a task-cache result to its original call and restore its content/artifact pair."""
        recorded_name, recorded_arguments, result = outcome
        if (
            recorded_name == tool_name
            and recorded_arguments != arguments
            and current_attempt_context() is not None
            and recorded_arguments.get("tool_call_id") != arguments.get("tool_call_id")
        ):
            # Native task slots follow worker admission. OE owns the durable
            # call identity, including its already-answered wait. Reenter that
            # owner instead of returning a sibling's cache.
            return wrapped_func(**dict(arguments))
        validate_identity(recorded_name, recorded_arguments, arguments)
        # Scratch JSON normalizes tuples to lists. The outer pair is platform
        # metadata; arbitrary resource content remains inside the result.
        content, artifact = result
        return content, artifact

    def restore_native(arguments: dict[str, Any], outcome: Any) -> tuple[Any, Any]:
        """Return a native child's recorded result, or raise its recorded failure with its type."""
        recorded_name, recorded_arguments, result, failure = outcome
        if failure is None:
            return restore(arguments, (recorded_name, recorded_arguments, result))
        validate_identity(recorded_name, recorded_arguments, arguments)
        raise decode_tool_failure(failure)

    def position() -> (
        tuple[list[tuple[str, int]], BaseCheckpointSaver[Any] | None] | None
    ):
        """Capture the graph position and native saver before entering the framework task.

        Returns None for direct execution. The saver is None on a durable
        execution, where OE history owns the call.
        """
        try:
            config = get_config()
        except RuntimeError:
            return None
        saver = None
        if current_attempt_context() is None:
            values = config.get("configurable") or {}
            if not isinstance(
                values.get("request_context"), RequestContext
            ) or not values.get(CONFIG_KEY_CHECKPOINTER):
                # Flat tools and stateless graphs need no checkpoint boundary.
                return None
            saver = _native_checkpoint_saver(values)
            if saver is None:
                return None
        segments = [
            (segment.name, segment.ordinal)
            for segment in current_operation_path().segments
        ]
        return segments, saver

    def canonical(saver: BaseCheckpointSaver[Any], arguments: dict[str, Any]) -> Any:
        """Return the arguments as the child checkpoint reads them back.

        The saver's serializer stores a tuple as a list. Comparing and running
        the call with the stored form keeps an unchanged call from looking
        changed when a continuation reads its recorded arguments.
        """
        return saver.serde.loads_typed(saver.serde.dumps_typed(arguments))

    @wraps(wrapped_func)
    def invoke(**kwargs: Any) -> Any:
        """Run a synchronous call through OE durable history or its existing native checkpoint."""
        located = position()
        if located is None:
            return wrapped_func(**kwargs)
        segments, saver = located
        if saver is None:
            return restore(kwargs, dispatch(kwargs, segments).result())
        kwargs = canonical(saver, kwargs)
        # A sync tool may run inside an async application node. Keep the
        # child's event loop on its own worker while preserving request context.
        config = native_config(kwargs, segments)
        with ContextThreadPoolExecutor(max_workers=1) as executor:
            outcome = executor.submit(native_dispatch, kwargs, config).result()
        return restore_native(kwargs, outcome)

    @wraps(wrapped_func)
    async def ainvoke(**kwargs: Any) -> Any:
        """Reserve native admission before yielding and keep synchronous OE replay off the event loop."""
        located = position()
        if located is None:
            return await asyncio.to_thread(wrapped_func, **kwargs)
        segments, saver = located
        if saver is None:
            outcome = await dispatch(kwargs, segments)
            # A reordered cached slot reenters the synchronous OE/Memory owner.
            # Keep that I/O off the loop while preserving its request ContextVars.
            return await asyncio.to_thread(restore, kwargs, outcome)
        kwargs = canonical(saver, kwargs)
        config = native_config(kwargs, segments)
        return restore_native(
            kwargs, await asyncio.to_thread(native_dispatch, kwargs, config)
        )

    return invoke, ainvoke


def _report_api_error_to_model(
    invoke: Callable[..., Any], ainvoke: Callable[..., Any]
) -> tuple[Callable[..., Any], Callable[..., Any]]:
    """Give the model a delegated call's API error instead of failing the run.

    ToolNode re-raises every error except invalid arguments, and the wrapped
    tool's ``handle_tool_error`` turns only a ``ToolException`` into an error
    ToolMessage, so an API answer such as a missing repository would fail the
    run. Only an ``ExternalAPICallError`` whose provider returned an HTTP
    response is converted: the API answered, so the call's outcome is known.
    A timeout or lost connection, a platform failure and a consent still
    required after continuation keep ending the run, because the call may
    have taken effect or the run cannot continue. Returns the sync and async
    tool functions.
    """

    @wraps(invoke)
    def report(**kwargs: Any) -> Any:
        """Run the call, raising its API error as a ``ToolException``."""
        try:
            return invoke(**kwargs)
        except ExternalAPICallError as error:
            if error.tool_api_error.http_status is None:
                raise
            raise ToolException(str(error)) from error

    @wraps(ainvoke)
    async def areport(**kwargs: Any) -> Any:
        """Run the call asynchronously, raising its API error as a ``ToolException``."""
        try:
            return await ainvoke(**kwargs)
        except ExternalAPICallError as error:
            if error.tool_api_error.http_status is None:
                raise
            raise ToolException(str(error)) from error

    return report, areport


def _args_schema_with_injected_tool_call_id(args_schema: Any) -> Any:
    """Return a copy of ``args_schema`` extended with an injected ``tool_call_id``.

    LangChain fills an ``InjectedToolCallId`` field with the LLM's stable
    tool-call id at execution time and hides it from the model-facing schema, so
    the secure wrapper can forward the id to OE (joining the execution-log start
    and result records to the session message) without exposing it to the model.
    The model is bound to the original, un-extended tools (``get_tool_schemas``),
    so the injected field is only present on the wrapped tools ToolNode executes.

    Two shapes occur in practice:
    - A pydantic ``BaseModel`` (decorated tools): subclass it and add the field.
    - A raw JSON-schema ``dict`` (MCP tools register ``binding.input_schema``):
      LangChain does not inject into dict schemas at all, so wrap it in a
      permissive model. ``extra="allow"`` lets the real tool arguments pass
      through unchanged — matching the dict path's existing no-validation
      behavior — while still injecting the id.

    Falls back to the original schema for any other shape; no id is injected.
    """
    from langchain_core.tools import InjectedToolCallId
    from pydantic import BaseModel, ConfigDict, create_model

    # Optional type matches the None default so a base schema with
    # validate_default=True (or any path that validates before LangChain injects
    # the id) does not reject the field. LangChain still recognizes the
    # InjectedToolCallId metadata and fills it with the real id at call time.
    injected_field = cast(Any, (Annotated[str | None, InjectedToolCallId], None))

    if isinstance(args_schema, type) and issubclass(args_schema, BaseModel):
        return create_model(
            f"{args_schema.__name__}WithToolCallId",
            __base__=args_schema,
            tool_call_id=injected_field,
        )
    if isinstance(args_schema, dict):
        return create_model(
            "ToolArgsWithToolCallId",
            __config__=ConfigDict(extra="allow"),
            tool_call_id=injected_field,
        )
    return args_schema


def _derive_args_schema(langchain_tool: Any) -> dict[str, Any]:
    """Derive a JSON Schema for a decorated tool's parameters.

    ``lc_tool(fn)`` builds a ``StructuredTool`` whose ``args_schema`` is a
    Pydantic model inferred from the function signature. We surface that as JSON
    Schema so downstream consumers such as API documentation can see the tool's
    parameters. Tools with no parameters yield an object schema with
    no properties. Any unexpected shape degrades to an empty schema.

    Runs at ``@app.tool()`` decoration (i.e. module-import) time, so a Pydantic
    failure here (unresolved forward refs, unsupported/recursive types) must not
    abort import — degrade to ``{}`` and warn.
    """
    from pydantic import BaseModel

    try:
        schema = getattr(langchain_tool, "args_schema", None)
        if isinstance(schema, type) and issubclass(schema, BaseModel):
            return schema.model_json_schema()
        if isinstance(schema, dict):
            return schema
    except Exception as e:
        name = getattr(langchain_tool, "name", "<unknown>")
        logger.warning("Failed to derive args_schema for tool %s: %s", name, e)
    return {}


CHECKPOINTER_SERVER_SELECTION_TIMEOUT_ENV = "CHECKPOINTER_SERVER_SELECTION_TIMEOUT"
CHECKPOINTER_CONNECT_TIMEOUT_ENV = "CHECKPOINTER_CONNECT_TIMEOUT"
CHECKPOINTER_SOCKET_TIMEOUT_ENV = "CHECKPOINTER_SOCKET_TIMEOUT"


def _checkpointer_timeout_ms(name: str, default_s: float) -> int:
    return int(get_env_float(name, default_s) * 1000)


def _checkpoint_allowlist(
    allowed: Iterable[type | tuple[str, str]] | None,
) -> tuple[type | tuple[str, str], ...]:
    # LangGraph reads ``True`` as "construct anything", which is the exact
    # hole the allowlist closes, so only explicit entries are accepted.
    if allowed is None:
        return ()
    if isinstance(allowed, str) or not isinstance(allowed, Iterable):
        raise TypeError(
            "checkpoint_allowed_types must be an iterable of classes or "
            f"(module, name) string pairs; got {allowed!r}"
        )
    entries = tuple(allowed)
    for entry in entries:
        is_pair = (
            isinstance(entry, tuple)
            and len(entry) == 2
            and all(isinstance(part, str) for part in entry)
        )
        if not (isinstance(entry, type) or is_pair):
            raise TypeError(
                "checkpoint_allowed_types entries must be classes or "
                f"(module, name) string pairs; got {entry!r}"
            )
    return entries


class _CheckpointSerializer(JsonPlusSerializer):
    def loads_typed(self, data: tuple[str, bytes]) -> Any:
        # LangGraph never writes "json", and its reviver ignores the msgpack
        # allowlist, so a stored "json" tag would bypass it.
        if data[0] == "json":
            raise ValueError("refusing to load a 'json' checkpoint payload")
        return super().loads_typed(data)


def _adapter_version() -> str:
    """This package's installed version, used as the workflow adapter version."""
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("agent-engine-sdk-langgraph")
    except PackageNotFoundError:
        return "0.0.0"


def _suspend(payload: Any) -> Any:
    """Route native waits through LangGraph in both execution modes."""
    from langgraph.types import interrupt

    return interrupt(payload)


def _suspend_durable_activity(payload: dict[str, Any]) -> None:
    """Reject the legacy app.suspend() wait on a durable activity.

    Durable waits are framework-native interrupts finalized at the step
    boundary, so ``app.suspend()`` is deliberately unsupported here.
    """
    raise ToolExecutionError(
        "app.suspend() is not supported; use langgraph.types.interrupt() instead"
    )


_LOAD_STRATEGIES = ("global", "per-execution")

# Registry id for a model registered without an explicit ``llm_id``.
_DEFAULT_LLM_ID = "__default__"


class LLMRegistrationDriftError(RuntimeError):
    """A per-execution build registered a different LLM id set.

    Distinct from an ordinary build failure so the tool sandbox can tell a registry
    that has drifted from one that merely failed to build: a drifted registry is
    not a usable partial discovery. The marker attribute lets runner-shared
    recognise it without importing this SDK, which it is not allowed to do.
    """

    is_llm_registration_drift = True


def _require_builder_arity(builder: Callable[..., Any], load_strategy: str) -> None:
    """Fail fast when the builder cannot accept the strategy's call shape.

    Binds the call the runtime will actually make rather than counting
    parameters, so a builder with optional parameters stays valid (the
    maintained example agents take an optional model override) and one that
    cannot accept the call is rejected. Runs at decoration time, where a
    mismatch is a coding error the author can see rather than a confusing
    call-site error.
    """
    try:
        signature = inspect.signature(builder)
    except (TypeError, ValueError):
        # An unreadable signature (a builtin, a C callable) is not evidence of
        # a mistake; leave it to the call itself.
        return
    if load_strategy == "per-execution":
        call_args: tuple[Any, ...] = (object(), object())
        requirement = "accept the (input, context) arguments"
    else:
        call_args = ()
        requirement = (
            "take no arguments (the input and context are only passed under "
            "load_strategy='per-execution')"
        )
    try:
        signature.bind(*call_args)
    except TypeError as exc:
        raise TypeError(
            f"@app.entrypoint(load_strategy={load_strategy!r}) builder must "
            f"{requirement}."
        ) from exc


class App(BaseApp):
    """LangChain SDK for MongoDB Atlas Agent Engine.

    Example:
    ```python
        from agent_engine_sdk_langgraph import App
        from langchain_openai import ChatOpenAI

        app = App(app_name="My Agent")

        @app.tool()
        def my_tool(query: str) -> str:
            return "result"

        @app.entrypoint
        def build_agent():
            llm = app.llm(ChatOpenAI(model="gpt-4"))
            checkpointer = app.checkpointer()
            tools = app.get_tools()
            # Build LangGraph...
            return graph
    ```
    """

    def __init__(
        self,
        app_name: str,
        app_version: str = "1.0.0",
        mongodb_uri: str | None = None,
        database_name: str | None = None,
        enable_tracing: bool | None = None,
        traces_collection_name: str | None = None,
        enable_memory: bool | None = None,
        org_id: str | None = None,
        checkpoint_allowed_types: Iterable[type | tuple[str, str]] | None = None,
    ):
        """Initialize the App.

        Args:
            app_name: Application name
            app_version: Application version
            mongodb_uri: MongoDB URI
            database_name: Deprecated and ignored. Traces go only to the
                Orchestration Engine, and the checkpointer database is chosen
                by the platform. Passing this argument raises a
                DeprecationWarning and will be removed in a future release.
            enable_tracing: Deprecated. Tracing is always enabled.
            traces_collection_name: Deprecated and ignored. Traces go only to
                the Orchestration Engine. Passing this argument raises a
                DeprecationWarning and will be removed in a future release.
            enable_memory: Deprecated. Use agent.yaml features.memory instead.
            org_id: Deprecated and ignored. The org is taken from the
                ``ORG_ID`` environment variable, which the platform injects.
                Passing this argument raises a DeprecationWarning and will be
                removed in a future release.
            checkpoint_allowed_types: Custom classes, or ``(module, name)``
                pairs, that checkpoint loads may reconstruct in addition to
                LangGraph's built-in safe types. Unlisted types come back as
                raw data. Each entry is called with stored checkpoint data,
                so list only types that are safe to construct from it.

        Raises:
            TypeError: If ``checkpoint_allowed_types`` is not an iterable of
                classes and ``(module, name)`` string pairs.
        """
        checkpoint_allowlist = _checkpoint_allowlist(checkpoint_allowed_types)
        warn_trace_options_removed(database_name, traces_collection_name)
        if org_id is not None:
            warnings.warn(
                "App(org_id=...) is deprecated and ignored. "
                "Set the ORG_ID environment variable instead; "
                "this argument will be removed in a future release.",
                DeprecationWarning,
                stacklevel=2,
            )
            org_id = None
        super().__init__(name=app_name)
        self._runtime = TenantRuntime(
            app_name=app_name,
            app_version=app_version,
            mongodb_uri=mongodb_uri,
            enable_tracing=enable_tracing,
            enable_memory=enable_memory,
            org_id=org_id,
        )
        self._memory: Memory | None = None
        self._builder_fn: Callable[..., Any] | None = None
        self._prepare_input_fn: PrepareAgentInput | None = None
        self._resolve_thread_id_fn: ResolveThreadId | None = None
        # "global" (default) caches the graph process-wide; "per-execution"
        # rebuilds it on every invocation by running the builder with the
        # invocation's (input, ctx). Set via ``@app.entrypoint(load_strategy=...)``.
        self._load_strategy: Literal["global", "per-execution"] = "global"
        # Registered LLM ids from the first per-execution build in this process.
        # Every later build must match it, since the Tool Pod resolves models
        # against a registry populated once per pod. See
        # _require_invariant_llm_ids.
        self._llm_id_baseline: frozenset[str] | None = None
        # Whether _llm_id_baseline was recorded by a build that *failed*, and so
        # may be missing ids the builder never reached. A completed build
        # supersedes such a set. See _require_invariant_llm_ids.
        self._llm_id_baseline_provisional = False
        # Cached graph.build result, keyed by _adapter_version() so a
        # runtime upgrade invalidates it. Lock dedupes concurrent first
        # invocations to a single build rather than racing the entrypoint
        # function (which has user-visible side effects via app.llm()).
        self._graph_cache: tuple[str, Any] | None = None
        self._graph_cache_lock = threading.Lock()
        # Serializes per-execution builds so their process-global LLM registry
        # reset/register lifetime does not interleave across concurrent
        # invocations. Created lazily on first use, since an asyncio.Lock binds
        # to the running loop.
        self._per_execution_build_lock: asyncio.Lock | None = None
        self._output_parser_cls: type[OutputParser] | None = None
        self._tool_defs: list[ToolDefinition] = []
        self._lc_tools: dict[str, Any] = {}
        self._mongo_client: Any | None = None
        self._checkpointer: Any | None = None
        self._checkpoint_allowed_types = checkpoint_allowlist
        if self._runtime.mode == RuntimeMode.AER:
            self._register_mcp_tools_from_config()
            self._register_connector_tools_from_bundle()

    @property
    def agent_config(self) -> RuntimeAgentConfig:
        """Return the runtime SDK's parsed view of agent.yaml."""
        return self._runtime.agent_config

    @property
    def memory(self) -> Memory:
        """Return the unified Memory facade over app-bound adapters.

        The return type is ``agent_engine_sdk_memory.Memory``. Methods return
        typed results (``Create*Result``, ``MemoryChunk``, ``ContextResponse``).
        Identity is supplied via per-call args, ``bind``, or ambient
        execution contextvars.
        """
        if self._memory is None:
            runtime = AppBoundRuntime(self._runtime)
            client = AppBoundCrudClient(self._runtime)
            self._memory = Memory(runtime=runtime, client=client)
        return self._memory

    # =========================================================================
    # BaseApp contract
    # =========================================================================

    def get_tool_definitions(self) -> list[ToolDefinition]:
        """Return sdk-core ToolDefinitions for all registered tools."""
        return list(self._tool_defs)

    def tools(self) -> list[Any]:
        """Return wrapped, LangGraph-specific tools for ToolNode."""
        return self.get_tools()

    # =========================================================================
    # Decorator API
    # =========================================================================

    def _register_mcp_tools_from_config(self) -> None:
        for binding in build_mcp_tools(self.agent_config):
            self._register_mcp_tool(binding)

    def _register_mcp_tool(self, binding: MCPToolBinding) -> None:
        tool_pod_callable = make_mcp_tool_pod_callable(binding)
        description = (
            binding.description or f"Remote MCP tool {binding.tool_name}"
        ).strip()
        # Nest server-provided MCP annotations under LangChain
        # tool.metadata["annotations"]. They are untrusted advisory hints and
        # must not merge into TenantRuntime / OE execute metadata
        # (mcp_server / mcp_tool) used for Tool-Pod dispatch.
        langchain_metadata = (
            {"annotations": binding.annotations}
            if binding.annotations is not None
            else None
        )
        langchain_tool = StructuredTool.from_function(
            func=make_sync_mcp_tool_callable(binding),
            coroutine=tool_pod_callable,
            name=binding.sdk_tool_name,
            description=description,
            args_schema=binding.input_schema,
            metadata=langchain_metadata,
        )

        self._register_tool_definition(
            name=binding.sdk_tool_name,
            func=tool_pod_callable,
            description=description,
            args_schema=binding.input_schema,
            is_local=False,
            provider=None,
            scopes=[],
            network=mcp_server_network_hosts(binding.server_config),
            timeout_seconds=binding.server_config.timeout_seconds,
            redact_fields=[],
            langchain_tool=langchain_tool,
            additional_metadata={
                "mcp_server": binding.server_name,
                "mcp_tool": binding.tool_name,
            },
            source="mcp",
        )

    def _register_connector_tools_from_bundle(self) -> None:
        # Materialize the agent.yaml `connectors` authoring files in-process
        # (local files only, no network).
        from agent_engine_runner_shared.connectors import resolve_runtime_bundle

        bundle = resolve_runtime_bundle(self._runtime.agent_config)
        if not bundle.tools:
            return

        from agent_engine_runner_shared.toolpod_handlers import BUILTIN_TOOL_NAMES

        bundle.require_available_names(
            set(self._runtime._tools) | set(self._lc_tools) | BUILTIN_TOOL_NAMES
        )
        for bundled_tool in bundle.tools:
            operation = bundled_tool.operation
            metadata = bundled_tool.registration_metadata
            description = metadata["description"]

            def remote_only(**_arguments: Any) -> str:
                raise RuntimeError("connector tools execute only through the Tool Pod")

            remote_only.__name__ = operation.name
            langchain_tool = StructuredTool.from_function(
                func=remote_only,
                name=operation.name,
                description=description,
                args_schema=operation.inputSchema,
            )
            self._register_tool_definition(
                name=operation.name,
                func=remote_only,
                description=description,
                args_schema=operation.inputSchema,
                is_local=metadata["is_local"],
                provider=metadata["provider"],
                scopes=metadata["scopes"],
                network=metadata["network"],
                timeout_seconds=metadata["timeout_seconds"],
                redact_fields=metadata["redact_fields"],
                langchain_tool=langchain_tool,
                additional_metadata={"connector": metadata["connector"]},
                source="connector",
            )

    def _register_tool_definition(
        self,
        *,
        name: str,
        func: Callable[..., Any],
        description: str,
        args_schema: dict[str, Any],
        is_local: bool,
        provider: str | None,
        scopes: list[str],
        network: list[str],
        timeout_seconds: int,
        redact_fields: list[str],
        langchain_tool: Any | None = None,
        additional_metadata: dict[str, Any] | None = None,
        source: Literal["decorator", "mcp", "connector"] = "decorator",
        on_unknown_outcome: UnknownOutcomePolicy | None = None,
    ) -> None:
        if name in self._runtime._tools or name in self._lc_tools:
            message = f"tool {name!r} is already registered"
            if source == "mcp":
                raise MCPConfigError(f"mcp {message}")
            if source == "connector":
                from agent_engine_runner_shared.connectors import ConnectorBundleError

                raise ConnectorBundleError(f"connector {message}")
            raise ValueError(message)

        description = description.strip()
        metadata = {
            "name": name,
            "description": description,
            "is_local": is_local,
            "provider": provider,
            "scopes": scopes,
            "network": network,
            "timeout_seconds": timeout_seconds,
            "redact_fields": redact_fields,
        }
        if on_unknown_outcome is not None:
            metadata["on_unknown_outcome"] = on_unknown_outcome
        if additional_metadata:
            metadata.update(additional_metadata)

        self._runtime.register_tool(
            name=name,
            func=func,
            metadata=metadata,
        )

        self._lc_tools[name] = (
            langchain_tool if langchain_tool is not None else lc_tool(func)
        )
        self._tool_defs.append(
            ToolDefinition(
                name=name,
                description=description,
                args_schema=args_schema,
                callable=func,
                remote=not is_local,
                provider=provider,
                scopes=scopes,
                network=network,
                timeout_seconds=timeout_seconds,
                redact_fields=redact_fields,
            )
        )

    def tool(
        self,
        is_local: bool = True,
        *,
        provider: str | None = None,
        scopes: list[str] | None = None,
        network: list[str] | None = None,
        timeout: int = 30,
        redact_fields: list[str] | None = None,
        response_format: Literal["content", "content_and_artifact"] = "content",
        on_unknown_outcome: UnknownOutcomePolicy | None = None,
    ):
        """Register a tool function.

        Creates a LangChain tool and registers the raw function on the runtime
        for tool sandbox execution.

        Args:
            is_local: If True, runs in the agent sandbox; if False, runs in the tool sandbox (default: True)
            provider: Credential provider key for delegated auth (e.g. "github")
            scopes: OAuth scopes requested for delegated auth
            network: Allowed network hosts (for tool sandbox)
            timeout: Execution timeout in seconds
            redact_fields: Fields to redact in logs
            response_format: LangChain tool response format. ``"content"`` (default)
                treats the return value as the ToolMessage content;
                ``"content_and_artifact"`` expects a ``(content, artifact)`` two-tuple,
                where ``artifact`` is data for downstream code that is not sent to the
                model. The artifact must be JSON-serializable so it survives the OE
                round trip. Note it is still recorded in the execution log and is not
                covered by ``redact_fields`` (which redacts inputs only), so do not
                place secrets in it.
            on_unknown_outcome: What a retry does when the platform lost the
                runner while this tool was running in a durable workflow, so
                nobody knows whether it ran. ``"rerun"`` runs the tool again
                (at-least-once execution; declare it only for a tool that is
                safe to run twice). ``"fail"`` refuses the retry, so the tool
                never runs twice. Leave unset for the platform default.

        Returns:
            Decorator function
        """
        app = self
        validate_on_unknown_outcome(on_unknown_outcome)

        def wrapper(fn: Callable[..., Any]) -> Any:
            effective_network = network or []
            effective_scopes = scopes or []
            effective_redact = redact_fields or []

            langchain_tool = lc_tool(fn, response_format=response_format)
            app._register_tool_definition(
                name=fn.__name__,
                func=fn,
                description=fn.__doc__ or "",
                args_schema=_derive_args_schema(langchain_tool),
                is_local=is_local,
                provider=provider,
                scopes=effective_scopes,
                network=effective_network,
                timeout_seconds=timeout,
                redact_fields=effective_redact,
                langchain_tool=langchain_tool,
                on_unknown_outcome=on_unknown_outcome,
            )

            return fn

        return wrapper

    @overload
    def entrypoint(self, fn: Callable[[], Any], /) -> Callable[[], Any]: ...

    @overload
    def entrypoint(
        self,
        fn: None = None,
        /,
        *,
        load_strategy: Literal["global"] = ...,
    ) -> Callable[[Callable[[], Any]], Callable[[], Any]]: ...

    @overload
    def entrypoint(
        self,
        fn: None = None,
        /,
        *,
        load_strategy: Literal["per-execution"],
    ) -> Callable[
        [Callable[[AgentInput, RequestContext], Any]],
        Callable[[AgentInput, RequestContext], Any],
    ]: ...

    def entrypoint(
        self,
        fn: Callable[..., Any] | None = None,
        /,
        *,
        load_strategy: Literal["global", "per-execution"] = "global",
    ) -> Any:
        """Mark the graph builder function.

        Usable bare (``@app.entrypoint``) for the default cached,
        build-once behavior, or called with a strategy:

        ```python
        @app.entrypoint(load_strategy="per-execution")
        async def build(input: AgentInput, ctx: RequestContext) -> CompiledStateGraph:
            flag = await fetch_flag(ctx.user_id)
            return assemble_graph(rollout_enabled=flag)
        ```

        ``load_strategy="global"`` (the default) builds the graph once and
        caches it. ``load_strategy="per-execution"`` runs the builder on every
        invocation with the invocation's ``(input, ctx)``, so it can perform
        its own request-scoped I/O (sync or async) before returning the graph.

        **Registering LLMs under ``per-execution``.** Register every
        ``llm_id`` the agent could ever use *before* any construction that
        depends on the invocation context:

        ```python
        @app.entrypoint(load_strategy="per-execution")
        async def build(input: AgentInput, ctx: RequestContext) -> CompiledStateGraph:
            llm = app.llm(ChatOpenAI(model="gpt-5.4"), llm_id="primary")  # register first
            tier = await fetch_tier(ctx.user_id)                          # then read context
            tools = PREMIUM if tier == "premium" else FREE
            return compile_graph(tools, llm)
        ```

        The tool sandbox discovers an agent's registered ids by building the graph
        with no invocation context, so a builder that needs context cannot be
        built there. It keeps whatever was registered before such a build
        failed, which is why registering first and reading context afterwards
        is the shape that works. Reading context is fine; reading it before the
        registrations is what breaks discovery.

        The registered set must also be the same on every invocation, because
        the tool sandbox resolves a model by ``llm_id`` against a registry built
        once per pod. Vary which id the graph *binds* per caller; do not vary
        which ids are *registered*. A per-execution build that registers a
        different set fails at the build, rather than mid-execution when the
        pod cannot resolve the model.

        Args:
            fn: Function that builds and returns a CompiledStateGraph.
            load_strategy: ``"global"`` (default) or ``"per-execution"``.

        Returns:
            The original function (unchanged), or a decorator when called
            with keyword arguments.

        Raises:
            ValueError: If ``load_strategy`` is not a known strategy.
        """
        if load_strategy not in _LOAD_STRATEGIES:
            raise ValueError(
                "load_strategy must be one of "
                f"{_LOAD_STRATEGIES}; got {load_strategy!r}"
            )

        def register(builder: Callable[..., Any]) -> Callable[..., Any]:
            # Fail at import, not at the first invocation: the decorator types
            # the builder off load_strategy, so a mismatch is a coding error.
            _require_builder_arity(builder, load_strategy)
            self._load_strategy = load_strategy
            self._builder_fn = builder
            return builder

        if fn is not None:
            return register(fn)
        return register

    async def build_graph(
        self,
        agent_input: AgentInput | None = None,
        ctx: RequestContext | None = None,
    ) -> Any:
        """Build the graph for this invocation.

        Returns ``None`` for a global agent, signalling the caller to use the
        cached build path unchanged. For a per-execution agent, runs the
        builder with ``(agent_input, ctx)`` -- awaiting it when the builder is
        async -- and returns the compiled graph.

        The platform also builds the graph without an invocation to discover an
        agent's registered LLM ids. That call passes ``(None, None)``; a builder
        that needs real context fails there, and the failure names the
        context-free discovery rather than looking like a bug in the builder.
        """
        if self._load_strategy != "per-execution":
            return None
        if self._builder_fn is None:
            raise RuntimeError(
                "No graph builder registered. Decorate a function with @app.entrypoint."
            )
        builder_fn = self._builder_fn
        # A context-free build is the platform's discovery path: how the Tool Pod
        # populates its registry, and the only path that can complete a set an
        # earlier failed discovery left provisional. The AER always builds with
        # the invocation's context, so the two never share a process.
        discovery = agent_input is None and ctx is None

        from agent_engine_runner_shared.context import customer_origin_scope
        from agent_engine_runner_shared.hooks import (
            entrypoint_scope,
            reset_llm_registry,
        )

        # Serialize the reset/build/register lifetime. The LLM registry is
        # process-global, so two overlapping builds could otherwise interleave
        # their resets and one would reject the other's otherwise-valid
        # app.llm() as a duplicate id. Held across the builder's own I/O.
        if self._per_execution_build_lock is None:
            self._per_execution_build_lock = asyncio.Lock()
        async with self._per_execution_build_lock:
            reset_llm_registry()
            with (
                entrypoint_scope(),
                customer_origin_scope(),
                _traced_graph_build(cache_hit=False),
            ):
                try:
                    graph = builder_fn(agent_input, ctx)
                    if inspect.isawaitable(graph):
                        graph = await graph
                except LLMRegistrationDriftError:
                    raise
                except Exception as exc:
                    if discovery:
                        # The context-free discovery failed. Validate what it
                        # registered against the baseline if one exists, so a
                        # retry that changed its ids is rejected rather than
                        # retained. A failure that registered nothing is
                        # transient, so no baseline is frozen: the next attempt
                        # may still recover.
                        self._validate_or_record_discovery_baseline()
                        raise RuntimeError(
                            "The graph builder for an agent registered with "
                            "load_strategy='per-execution' failed while building "
                            "without invocation context. A builder that needs "
                            "invocation context cannot be built on the "
                            "context-free discovery path."
                        ) from exc
                    raise
            self._require_invariant_llm_ids(discovery=discovery, completed=True)
            return graph

    def _validate_or_record_discovery_baseline(self) -> None:
        """Validate a failed discovery's registrations, then baseline them.

        A retry that registered a different set is rejected against an existing
        baseline. When no baseline exists yet, one is recorded from the
        registrations the failed discovery did produce, but only if it produced
        any: freezing an empty baseline would block a later successful retry.
        That recorded set is provisional, since the build it came from may have
        been cut short before registering everything.

        A failure that registered nothing is transient whether or not a baseline
        exists: the Tool Pod keeps the registry it already held, so there is no
        set to reject, and reporting one as drift would misdiagnose a transient
        failure as a caller-dependent builder.
        """
        from agent_engine_runner_shared.hooks import snapshot_llm_registry

        registered = frozenset(snapshot_llm_registry())
        if not registered:
            return
        if self._llm_id_baseline is not None:
            self._require_invariant_llm_ids(discovery=True)
            return
        self._llm_id_baseline = registered
        self._llm_id_baseline_provisional = True

    def _require_invariant_llm_ids(
        self, *, discovery: bool = False, completed: bool = False
    ) -> None:
        """Reject a per-execution build that changes the registered LLM ids.

        The Tool Pod resolves a model by ``llm_id`` against a registry built once
        per pod from a context-free build, so every id an invocation could use
        has to be registered there. A builder that registers different ids per
        caller would have the platform ask for a model the pod never registered,
        which fails mid-execution; failing here keeps the failure at the build.

        The first build in this process establishes the baseline. In a Tool Pod
        that is its discovery build; in an AER it is the first invocation. A
        discovery build that fails still records the ids it registered before
        raising, since those are what the Tool Pod retains -- but that set is
        provisional, because the failure may have cut the build short before it
        registered the rest.

        ``discovery`` marks a build on the context-free discovery path, and
        ``completed`` one that ran to the end. A provisional set may still grow,
        but only from a discovery build: the motivating builder registers its
        models and then reads invocation context, so it fails on every
        context-free discovery and never runs to the end, and a model whose
        construction failed once has to be able to join the set when it succeeds.
        Registering *more* is a recovery -- every id a build registered is one an
        invocation may ask the pod for, so the pod only gains by keeping it --
        while dropping or replacing an id stays drift, since the pod would lose a
        model it already served. A discovery that runs to the end is
        authoritative evidence of what the builder registers, so it fixes the set
        from there on.
        """
        from agent_engine_runner_shared.hooks import snapshot_llm_registry

        registered = frozenset(snapshot_llm_registry())
        if self._llm_id_baseline is None:
            self._llm_id_baseline = registered
            return
        if registered != self._llm_id_baseline:
            recovered = (
                self._llm_id_baseline < registered
                and discovery
                and self._llm_id_baseline_provisional
            )
            if not recovered:
                raise LLMRegistrationDriftError(
                    "An agent registered with load_strategy='per-execution' must "
                    "register the same LLM ids on every invocation, because the Tool "
                    "Pod resolves a model by llm_id against a registry built once per "
                    f"pod. Got {sorted(registered)}, expected "
                    f"{sorted(self._llm_id_baseline)}."
                )
            self._llm_id_baseline = registered
        if discovery and completed:
            self._llm_id_baseline_provisional = False

    def prepare_agent_input(self, fn: PrepareAgentInput) -> PrepareAgentInput:
        """Register a hook that builds graph input from the invocation.

        The hook receives the framework-neutral ``AgentInput`` (the opaque
        caller payload) and ``RequestContext``, and returns a value LangGraph
        can ingest directly — a graph state dict or a ``Command``. It lets an
        agent author control how the request becomes the graph's starting
        input (e.g. fold extra payload context into the prompt, seed a system
        message, or populate custom state keys).

        Only fresh invocations flow through the hook; HITL resume stays
        platform-managed. When no hook is registered, the default
        message-wrapping behavior is used, so existing agents are unaffected.

        Example:

        ```python
        @app.prepare_agent_input
        def prepare(input: AgentInput, ctx: RequestContext) -> GraphInput:
            payload = input.payload
            return {
                "messages": [HumanMessage(content=payload["message"])],
                "extra": payload.get("extra"),
            }
        ```

        Args:
            fn: Callable ``(AgentInput, RequestContext) -> GraphInput``.

        Returns:
            The original function (unchanged), so it can be used as a decorator.
        """
        self._prepare_input_fn = fn
        return fn

    def resolve_thread_id(self, fn: ResolveThreadId) -> ResolveThreadId:
        """Register a hook that builds the LangGraph checkpoint ``thread_id``.

        Callers manage Atlas Agent Engine ``session_id`` (and authenticated ``user_id``).
        The agent owns how those map to the LangGraph checkpoint key. When
        registered, the hook's return value is used verbatim on every
        invocation — fresh and resume — with no workspace suffix appended.
        When no hook is registered, the adapter derives
        ``session_id:workspace_id`` as today.

        Custom keys are invisible to Atlas Agent Engine session-history queries
        (``/query/sessions*``), which still look up only the default
        session/workspace-derived keys. Agents that bypass workspace
        scoping also own collision isolation within the checkpoint
        database (for example when sharing a project store with other
        agents).

        Example:

        ```python
        @app.resolve_thread_id
        def resolve_thread_id(ctx: RequestContext) -> str:
            actor = email_to_actor_id(ctx.user_id or "")
            return f"{ctx.session_id}__{actor}"
        ```

        Args:
            fn: Callable ``(RequestContext) -> str``.

        Returns:
            The original function (unchanged), so it can be used as a decorator.
        """
        self._resolve_thread_id_fn = fn
        return fn

    def output_parser(self, cls: type[OutputParser]) -> type[OutputParser]:
        """Register a custom output parser subclass on this app.

        The class is validated with ``issubclass`` here, at decoration time, so
        a non-``OutputParser`` fails on import. The adapter stores the class
        without instantiating it; because ``parse`` and ``on_stream_error`` are
        abstract, a subclass missing either raises ``TypeError`` the moment it
        is instantiated to stream (once the producer wires that up).

        Example:

        ```python
        @app.output_parser
        class BriefParser(LangGraphOutputParser):
            stream_modes = ("messages", "values")

            async def parse(self, item, ctx): ...
            async def on_stream_error(self, ctx, error): ...
        ```

        Args:
            cls: An ``OutputParser`` subclass.

        Returns:
            The original class (unchanged), so it can be used as a decorator.
        """
        if not (isinstance(cls, type) and issubclass(cls, OutputParser)):
            raise TypeError(
                f"@app.output_parser expects an OutputParser subclass, got {cls!r}"
            )
        self._output_parser_cls = cls
        return cls

    def _get_or_build_graph(self) -> Any:
        """Return the graph to run this invocation with.

        ``global`` (the default) builds at most once and caches it. The graph
        carries no per-request state -- ``adapted_callbacks`` and the
        ``LangGraphBaseAgent`` wrapper are rebuilt fresh by every
        ``get_agent()`` call regardless of cache state -- so only the
        expensive part, running ``@app.entrypoint`` and compiling the graph,
        is skipped on a hit. ``reset_llm_registry()`` only runs on a miss:
        a hit leaves the registry exactly as the last build left it.

        Lock-guarded (a plain lock, not ``asyncio.Lock``: this is a sync
        call with no ``await`` between the cache check and the build) so
        concurrent first invocations build exactly once rather than racing
        the entrypoint function, which has user-visible side effects
        (``app.llm()`` raises on a duplicate id).

        """
        if self._builder_fn is None:
            raise RuntimeError(
                "No entrypoint registered. Use @app.entrypoint to mark "
                "the graph builder function."
            )
        builder_fn = self._builder_fn

        from agent_engine_runner_shared.context import customer_origin_scope
        from agent_engine_runner_shared.hooks import (
            entrypoint_scope,
            reset_llm_registry,
        )

        current_version = _adapter_version()
        cached = self._graph_cache
        if cached is not None and cached[0] == current_version:
            with _traced_graph_build(cache_hit=True):
                pass
            return cached[1]

        with self._graph_cache_lock:
            # Re-check inside the lock: another thread may have built while
            # this one was waiting, or invalidated a stale version.
            cached = self._graph_cache
            if cached is not None and cached[0] == current_version:
                with _traced_graph_build(cache_hit=True):
                    pass
                return cached[1]

            reset_llm_registry()

            with (
                entrypoint_scope(),
                customer_origin_scope(),
                _traced_graph_build(cache_hit=False),
            ):
                graph = builder_fn()

            self._graph_cache = (current_version, graph)
            return graph

    def warm_up(self) -> bool:
        """Build and cache the graph ahead of the first ``/execute`` call.

        Never raises: a failure returns ``False`` so the agent sandbox records the
        one-shot optimization as incomplete, while the existing lazy build
        remains the fallback for the first real ``get_agent()`` call.

        A no-op for ``per-execution`` agents: there is no caller to build for
        yet, so building here would only be discarded by the first real
        invocation. Warm-up still pre-builds for ``global`` agents.
        """
        if self._builder_fn is None:
            return True
        if self._load_strategy == "per-execution":
            return True
        try:
            self._get_or_build_graph()
        except Exception:
            logger.warning(
                "Graph warm-up attempt failed; lazy build remains available "
                "for the first /execute call",
                exc_info=True,
            )
            return False
        return True

    def get_agent(
        self,
        callbacks: list[Any] | None = None,
        *,
        graph: Any = None,
    ) -> Any:
        """Build and return a BaseAgent instance.

        Calls the registered entrypoint function to build the graph,
        then wraps it in a LangGraphBaseAgent adapter.

        Args:
            callbacks: Optional list of BaseExecutionCallback instances
                for observability (e.g., NodeExecutionLogger from the agent sandbox).
                Wrapped in LangGraphCallbackAdapter before passing to the graph.
            graph: A graph already built by ``build_graph`` for this
                invocation (a per-execution agent). ``None`` (the default, and
                the only value a global agent ever sees) uses the cached build
                path.

        Returns:
            LangGraphBaseAgent instance implementing BaseAgent protocol

        Raises:
            RuntimeError: If no entrypoint function has been registered
        """
        if self._builder_fn is None:
            raise RuntimeError(
                "No entrypoint registered. Use @app.entrypoint to mark "
                "the graph builder function."
            )

        from .agent import LangGraphBaseAgent
        from .node_logger_adapter import (
            GraphBranchLinkHandler,
            LangGraphCallbackAdapter,
        )

        # Wrap BaseExecutionCallback instances as LangChain callbacks.
        # The only caller is the AER, which passes NodeExecutionLogger.
        adapted_callbacks: list[Any] = [GraphBranchLinkHandler()]
        for cb in callbacks or []:
            adapted_callbacks.append(LangGraphCallbackAdapter(cb))

        # The parser is inert unless features.use_custom_parser is true; opting
        # in without a registered parser is a fail-fast misconfiguration.
        use_custom_parser = self.agent_config.feature_enabled("use_custom_parser")
        if use_custom_parser and self._output_parser_cls is None:
            raise RuntimeError(
                "agent.yaml features.use_custom_parser is true but no output "
                "parser is registered; decorate one with @app.output_parser."
            )

        graph = self._get_or_build_graph() if graph is None else graph

        # Durable eligibility depends on the materialized graph: only the
        # PlatformCheckpointer provides fence-keyed scratch and release, so a
        # graph compiled with a custom saver (or none) must stay native. The
        # adapter version is this package's installed version so the
        # declaration OE records tracks releases.
        #
        # Re-runs on every call, including cache hits: registration is
        # global mutable state, not a property of the graph object, so
        # skipping it on a hit could leave eligibility stale. Cheap (a type
        # check and a dict write) unlike the graph build itself.
        from agent_engine_runner_shared.hooks import (
            clear_workflow_adapter,
            register_workflow_adapter,
        )

        if isinstance(getattr(graph, "checkpointer", None), PlatformCheckpointer):
            register_workflow_adapter("langgraph", _adapter_version())
        else:
            # Register-or-clear each materialization so eligibility always
            # reflects the latest graph and cannot drift if builder or
            # checkpointer selection ever becomes dynamic.
            clear_workflow_adapter()
        return LangGraphBaseAgent(
            graph,
            callbacks=adapted_callbacks,
            prepare_input=self._prepare_input_fn,
            output_parser=self._output_parser_cls,
            use_custom_parser=use_custom_parser,
            resolve_thread_id=self._resolve_thread_id_fn,
        )

    def run(self, **kwargs) -> None:
        """Start the agent service.

        Registers the builder function and starts the runtime server. This is
        called by the platform entrypoint dispatcher.

        Args:
            **kwargs: Runtime startup options passed to the runtime.
                ``grpc_port`` and ``log_level`` are supported.
                Deprecated ``host`` and ``http_port`` values are still accepted
                for backwards compatibility but are ignored by agent-engine-runner-shared.

        Raises:
            RuntimeError: If no @app.entrypoint has been registered
        """
        if self._builder_fn is None:
            raise RuntimeError(
                "No @app.entrypoint registered. Decorate your graph-builder "
                "function with @app.entrypoint before calling run()."
            )
        # Register framework hooks so agent-engine-runner-shared can call framework
        # code without importing it directly.
        self._register_hooks()

        # Re-run the instrumentor now that the hook is registered.
        # TenantRuntime.__init__ already called setup_tracing() (which sets
        # up the TracerProvider), but _run_instrumentor() ran before hooks
        # were registered and was a no-op. This second call enables the
        # LangChain/OpenInference instrumentation.
        from agent_engine_runner_shared.tracing.setup import _run_instrumentor

        _run_instrumentor()

        # Register the LangGraph query plugin so the AER's /query/sessions*
        # routes can surface framework-specific state. Skipped when no
        # checkpointer is available (MONGODB_URI not configured) or when
        # construction fails (bad URI, auth, etc.) — the routes then
        # return 501 rather than taking down the rest of the AER. Note
        # that this only sees sessions written through app.checkpointer();
        # tenants who compile their graph with a custom checkpointer will
        # get empty /query/sessions* responses.
        if self._runtime.mode == RuntimeMode.AER:
            try:
                checkpointer = self.checkpointer()
            except Exception as exc:  # noqa: BLE001 — query is non-essential
                # Log only the exception class — pymongo's URI-parsing
                # errors can echo the full ``MONGODB_URI`` (credentials
                # and all). Operators who need the underlying detail can
                # reproduce locally with DEBUG logging.
                logger.warning(
                    "Failed to construct checkpointer for query plugin (%s); "
                    "/query/sessions* will return 501",
                    type(exc).__name__,
                )
                checkpointer = None
            # Query reads native Mongo collections only; durable scratch is
            # attempt-local and never a session query source. The native saver
            # is always the MongoDBSaver constructed above when present.
            if isinstance(checkpointer, PlatformCheckpointer):
                checkpointer = cast("Any", checkpointer.native)
            if checkpointer is not None:
                from agent_engine_sdk_langgraph.query import LangGraphQueryPlugin

                # Scope reads through the same resolver the write path uses
                # (APP_ID, with wire workspace_id fallback when APP_ID unset).
                self._runtime.register_query_plugin(
                    LangGraphQueryPlugin(
                        checkpointer,
                        workspace_id_resolver=self._runtime.get_checkpoint_workspace_id,
                    )
                )

        # Pass App instance so AER can call app.get_agent(callbacks).
        # Type ignore: TenantRuntime signature will be updated to accept App.
        self._runtime.register_and_run(self, **kwargs)  # type: ignore[arg-type]

    @staticmethod
    def _register_hooks() -> None:
        """Register framework-specific hooks."""
        from agent_engine_runner_shared.hooks import (
            register_durable_activity_suspend_handler,
            register_instrumentor,
            register_llm_adapter_factory,
            register_suspend_handler,
        )

        from agent_engine_sdk_langgraph.llm_adapter import LangChainLLMAdapter

        register_suspend_handler(_suspend)
        register_durable_activity_suspend_handler(_suspend_durable_activity)
        register_llm_adapter_factory(LangChainLLMAdapter)

        from openinference.instrumentation.langchain import LangChainInstrumentor

        register_instrumentor(lambda: LangChainInstrumentor().instrument())

    # =========================================================================
    # LLM API
    # =========================================================================

    def llm(
        self,
        llm: BaseChatModel,
        llm_id: str | None = None,
    ) -> BaseChatModel:
        """Wrap a LangChain LLM for audited I/O through the Orchestration Engine.

        For agents with a single LLM, call without ``llm_id``::

            llm = app.llm(ChatOpenAI(model="gpt-5.4"))

        For agents with multiple LLMs, every call must supply a unique ``llm_id``::

            llm_a = app.llm(ChatOpenAI(model="gpt-5.4"), llm_id="primary")
            llm_b = app.llm(ChatOpenAI(model="gpt-5.4-mini"), llm_id="fast")

        Unnamed calls register under the sentinel id ``"__default__"``; calling
        ``app.llm()`` twice without an id therefore raises the same duplicate-id
        error as registering the same named id twice.

        Args:
            llm: LangChain LLM instance.
            llm_id: Unique identifier for this LLM. Optional when the agent uses
                a single LLM.

        Returns:
            ``SecureWrappedLLM`` in agent sandbox mode; the raw *llm* in tool sandbox mode.

        Raises:
            ValueError: If ``llm_id`` has already been registered (including a
                second unnamed call which collides on ``"__default__"``).
        """
        from agent_engine_runner_shared.hooks import register_llm

        resolved_id = llm_id if llm_id is not None else _DEFAULT_LLM_ID
        register_llm(resolved_id, llm)

        if self._runtime.mode == RuntimeMode.TOOL:
            return llm
        return SecureWrappedLLM(
            llm=llm, get_wrapper=get_current_wrapper, llm_id=resolved_id
        )

    # =========================================================================
    # Deep Agent API
    # =========================================================================

    def _orchestrator_llm(self, llm: BaseChatModel) -> BaseChatModel:
        """Resolve the orchestrator model, registering it unless already registered.

        An agent that opts into per-execution builds must register every
        ``llm_id`` before it reads invocation context, because the Tool Pod's
        context-free discovery build only retains what was registered before
        the builder stopped. ``deep_agent()`` registers the orchestrator itself
        under ``__default__``, which would be a duplicate id once the author has
        already registered it.

        Registration and wrapping are separate decisions. Once the id is
        present, registering again would raise, but the model still has to be
        wrapped: ``app.llm()`` registers the model it is given and returns a
        *different* object, so a caller that kept its own raw instance and
        passed that on would otherwise hand the provider an unwrapped model and
        bypass OE approvals, auditing, and guardrails.

        The model is not compared against the registered one. In AER mode the
        two are never the same object, so an identity check would reject
        correct code; the registry proves the id is taken, not that this
        argument is the wrapped form of it.
        """
        from agent_engine_runner_shared.hooks import snapshot_llm_registry

        if _DEFAULT_LLM_ID not in snapshot_llm_registry():
            return self.llm(llm)
        if self._runtime.mode == RuntimeMode.TOOL:
            # Mirrors App.llm(): TOOL mode hands back the raw model.
            return llm
        if isinstance(llm, SecureWrappedLLM):
            return llm
        return SecureWrappedLLM(
            llm=llm, get_wrapper=get_current_wrapper, llm_id=_DEFAULT_LLM_ID
        )

    def deep_agent(
        self,
        llm: BaseChatModel,
        *,
        tools: Sequence[Any] | None = None,
        subagents: Sequence[Any] | None = None,
        system_prompt: str | None = None,
        middleware: Sequence[Any] = (),
        checkpointer: Any = _UNSET,
        store: Any = None,
        skills: list[str] | None = None,
        backend: Any = None,
    ) -> Any:
        """Create a deep agent graph pre-configured with Atlas Agent Engine secure routing.

        Wraps ``create_agent_engine_deep_agent()`` with:
        - ``SecureWrappedLLM`` as the model (all LLM calls route through OE)
        - Configurable backend (defaults to ``AgentEngineToolPodBackend``)
        - Checkpointer sentinel resolution (``_UNSET`` -> ``app.checkpointer()``,
          ``None`` -> disable, instance -> use directly)
        - SubAgent model validation (string model specs rejected to prevent OE bypass)

        The returned ``CompiledStateGraph`` should be used inside an
        ``@app.entrypoint`` function. ``app.get_agent()`` will then wrap it
        in ``LangGraphBaseAgent`` for agent sandbox compatibility.

        Args:
            llm: Base LLM instance to wrap with SecureWrappedLLM.
            tools: Additional tools for the deep agent (merged with built-in tools).
            subagents: SubAgent specs. Each spec with a ``model`` field must pass
                a ``BaseChatModel`` instance, not a string.
            system_prompt: Custom system instructions.
            middleware: Additional middleware, run after the SDK's default
                interrupt-recovery and durable-nesting middleware (see
                create_agent_engine_deep_agent).
            checkpointer: LangGraph checkpointer for state persistence. Defaults
                to ``_UNSET`` which resolves to ``app.checkpointer()`` (MongoDB).
                Pass ``None`` to disable checkpointing. Pass a
                ``BaseCheckpointSaver`` instance to use a custom checkpointer.
            store: LangGraph store for skills and shared data.
            skills: Parent directories (as ``str``) for deepagents skill
                discovery. Each immediate child directory containing ``SKILL.md``
                is one skill. Each path must be a ``str`` — ``pathlib.Path``
                objects are NOT accepted because deepagents' SkillsMiddleware
                calls ``.rstrip("/")`` on the value (use ``str(path)`` at the
                call site if you start from a ``Path``). Relative paths resolve
                against the directory containing ``agent.yaml``;
                ``AGENTIC_SKILLS_DIR`` may set a different skills root. When
                ``None`` (default) no skills are loaded. See the "Skills"
                section below for runtime behavior.
            backend: Backend for filesystem/shell ops. Defaults to
                ``AgentEngineToolPodBackend`` when ``None``. Pass a custom backend
                (e.g. ``StoreBackend``) to override. **Security note:** custom
                backends bypass the default OE-audited I/O path — use only in
                tests or with backends that provide equivalent auditing.

        Skills (progressive disclosure):
            The ``skills`` parameter enables deepagents' progressive-disclosure
            pattern — the LLM sees only skill *metadata* (name + description +
            path) on turn 1 and reads the full SKILL.md body on demand via
            ``read_file(path)``. This keeps the system prompt small while still
            giving the agent access to deep domain knowledge.

        Directory layout and frontmatter:
            Each entry in ``skills=`` is a parent source directory. At runtime,
            ``SkillsMiddleware`` lists that directory through the configured
            backend and treats each immediate child containing ``SKILL.md`` as
            one skill; discovery is not recursive::

                /app/skills/
                  code-review-style/
                    SKILL.md
                    examples/
                      good.py
                  security-checklist/
                    SKILL.md

            deepagents validates each skill's frontmatter itself. It skips
            unreadable or unparsable frontmatter and skills missing ``name`` or
            ``description``; Agent Skills naming or directory-name violations
            are warned about but may still load. This SDK does not validate or
            filter declared paths.

        Subagent non-inheritance:
            Skills attached to the top-level agent DO NOT propagate to
            subagents. If a subagent needs the same skills, pass ``skills=`` on
            its own ``SubAgent`` spec. This is a deepagents-level behavior and
            may change in a future release.

        Runtime state:
            On the first turn, ``SkillsMiddleware.before_agent`` loads the
            metadata into ``state["skills_metadata"]`` and injects a
            ``## Skills System`` block into the system prompt. After turn 1 the
            metadata is cached on the thread; edits to SKILL.md files on disk
            are NOT picked up inside the same thread (start a new thread to
            pick up edits).

        Returns:
            CompiledStateGraph ready for LangGraphBaseAgent wrapping.

        Raises:
            RuntimeError: If any SubAgent spec uses a string model.
        """
        from agent_engine_sdk_langgraph.deep_agent import create_agent_engine_deep_agent

        # Fail fast if the tenant hasn't opted into the Tool-Pod's built-in
        # filesystem / shell handlers — otherwise the deep agent would build
        # successfully here but every ``filesystem_*`` or ``shell_execute``
        # call at runtime would come back as "unknown tool" from the Tool
        # Pod, which is a confusing error surface several layers removed
        # from the real cause. Requiring the flag at construction time
        # gives the developer an immediate, actionable message.
        if not self._runtime.agent_config.feature_enabled("deep_agent", default=False):
            raise RuntimeError(
                "App.deep_agent() requires 'features.deep_agent: true' in "
                "agent.yaml. Without it the Tool-Pod does not register the "
                "built-in filesystem + shell handlers that deep agents rely "
                "on, and every AgentEngineToolPodBackend call would fail at "
                "runtime with 'unknown tool'. Add:\n\n"
                "    features:\n"
                "      deep_agent: true\n\n"
                "to your agent.yaml and redeploy the Tool Pod."
            )

        # No reset_llm_registry() here. get_agent() already clears the registry
        # immediately before running the entrypoint, so a second reset is
        # redundant -- and harmful: Python evaluates call arguments before the
        # callee runs, so a subagent model built inline as
        # ``app.llm(model, "researcher")`` in the ``subagents=[...]`` argument
        # registers *before* this method body executes. Resetting here would
        # wipe that registration, and the Tool Pod's /invoke_llm could no longer
        # resolve the subagent LLM by id.
        secure_llm = self._orchestrator_llm(llm)

        # Checkpointer sentinel resolution:
        # _UNSET -> delegate to app.checkpointer() (returns None outside AER)
        # None   -> disable checkpointing
        # instance -> use directly
        if checkpointer is _UNSET:
            resolved_checkpointer = self.checkpointer()
        else:
            resolved_checkpointer = checkpointer

        # Backend resolution: None -> AgentEngineToolPodBackend default
        if backend is None:
            from agent_engine_sdk_langgraph.backends.toolpod import (
                AgentEngineToolPodBackend,
            )

            resolved_backend = AgentEngineToolPodBackend()
        else:
            resolved_backend = backend

        agent_config_path = self._runtime.agent_config.path
        agent_dir = (
            agent_config_path.parent.resolve()
            if agent_config_path is not None
            else None
        )
        configured_skills_dir = os.environ.get("AGENTIC_SKILLS_DIR")
        if configured_skills_dir:
            skills_base_path = Path(configured_skills_dir)
            if skills_base_path.is_absolute():
                raise ValueError(
                    "AGENTIC_SKILLS_DIR must be relative to the agent source root; "
                    f"got {configured_skills_dir!r}"
                )
            if agent_dir is None:
                raise ValueError(
                    "AGENTIC_SKILLS_DIR requires agent.yaml to determine the "
                    "agent source root"
                )
            skills_base_path = (agent_dir / skills_base_path).resolve()
            agent_dir_str = str(agent_dir)
            skills_base_path_str = str(skills_base_path)
            if (
                os.path.commonpath([agent_dir_str, skills_base_path_str])
                != agent_dir_str
            ):
                raise ValueError(
                    "AGENTIC_SKILLS_DIR must stay within the agent source root; "
                    f"got {configured_skills_dir!r}"
                )
            skills_base_dir = skills_base_path
        else:
            skills_base_dir = agent_dir
        relative_skills = [path for path in skills or [] if not os.path.isabs(path)]
        if skills_base_dir is None and relative_skills:
            logger.warning(
                "Relative skill paths %s cannot be resolved because agent.yaml "
                "was not found and AGENTIC_SKILLS_DIR is unset",
                relative_skills,
            )

        return create_agent_engine_deep_agent(
            secure_llm=secure_llm,
            backend=resolved_backend,
            tools=tools,
            subagents=subagents,
            system_prompt=system_prompt,
            middleware=middleware,
            checkpointer=resolved_checkpointer,
            store=store,
            skills=skills,
            skills_base_dir=skills_base_dir,
        )

    # =========================================================================
    # Checkpointing
    # =========================================================================

    def checkpointer(self) -> Any | None:
        """Get the request-scoped platform checkpointer for LangGraph.

        The returned ``PlatformCheckpointer`` delegates per invocation from
        trusted request context: native sessions use the existing
        MongoDB-backed saver; durable_workflow sessions use attempt-local
        scratch keyed by execution + attempt + fence. It is created lazily on
        first call and cached. The underlying ``MongoClient`` is closed when
        ``App.close()`` is called.

        The database name is read from ``CHECKPOINT_DB_NAME`` when set (exact
        override, no project scoping). Otherwise the existing
        ``MDB_AGENTIC_STORE_DB`` / per-project store resolution is used
        (default: ``"mdb_store"``).

        Returns:
            PlatformCheckpointer in agent sandbox mode when a URI is configured or durable
            workflow is enabled; None otherwise.
        """
        if self._runtime.mode == RuntimeMode.AER:
            if self._checkpointer is not None:
                return self._checkpointer

            native: Any | None = None
            if self._runtime.mongodb_uri:
                from agent_engine_runner_shared.db_config import resolve_store_db_name
                from langgraph.checkpoint.mongodb import MongoDBSaver
                from pymongo import MongoClient

                server_selection_timeout_ms = _checkpointer_timeout_ms(
                    CHECKPOINTER_SERVER_SELECTION_TIMEOUT_ENV, 5.0
                )
                connect_timeout_ms = _checkpointer_timeout_ms(
                    CHECKPOINTER_CONNECT_TIMEOUT_ENV, 5.0
                )
                socket_timeout_ms = _checkpointer_timeout_ms(
                    CHECKPOINTER_SOCKET_TIMEOUT_ENV, 15.0
                )
                client = MongoClient(
                    self._runtime.mongodb_uri,
                    serverSelectionTimeoutMS=server_selection_timeout_ms,
                    connectTimeoutMS=connect_timeout_ms,
                    socketTimeoutMS=socket_timeout_ms,
                    appname=_MONGO_APP_NAME,
                )
                try:
                    # Exact database override when configured. Must not apply
                    # project scoping or discovery — the value is the final DB
                    # name passed to MongoDBSaver.
                    checkpoint_db_override = os.environ.get(
                        "CHECKPOINT_DB_NAME", ""
                    ).strip()
                    if checkpoint_db_override:
                        checkpoint_db = checkpoint_db_override
                    else:
                        # Resolve the per-project-scoped store DB now that a
                        # client exists, so checkpoints land in the same
                        # database the OE reads. Logged after resolution so
                        # the line shows the real (scoped) database, not the
                        # base name.
                        checkpoint_db = resolve_store_db_name(client)
                    logger.info(
                        "Using MongoDB checkpointer: db=%s "
                        "serverSelectionTimeoutMS=%d connectTimeoutMS=%d "
                        "socketTimeoutMS=%d",
                        checkpoint_db,
                        server_selection_timeout_ms,
                        connect_timeout_ms,
                        socket_timeout_ms,
                    )
                    native = MongoDBSaver(
                        client,
                        db_name=checkpoint_db,
                        serde=self._checkpoint_serializer(),
                    )
                except Exception:
                    # DB resolution (fail-closed on empty PROJECT_ID) or
                    # MongoDBSaver construction (bad URI, auth) may raise. Close
                    # the freshly-opened client before the exception propagates
                    # so a failed init does not leak a pool connection.
                    client.close()
                    raise
                self._mongo_client = client
            else:
                if (
                    self._runtime.agent_config.feature_enabled("durable_workflow")
                    is not True
                ):
                    logger.warning("MongoDB URI not defined, required for checkpointer")
                    return None

            self._checkpointer = PlatformCheckpointer(native=native)
            return self._checkpointer

        logger.warning(
            "app.checkpointer() called in %s mode; checkpointing is managed "
            "by the platform in non-AER modes — returning None",
            self._runtime.mode.value,
        )
        return None

    def _checkpoint_serializer(self) -> JsonPlusSerializer:
        # Without an explicit allowlist (empty means safe types only)
        # LangGraph constructs any callable a stored checkpoint names, so DB
        # write access becomes code execution.
        return _CheckpointSerializer(
            allowed_msgpack_modules=self._checkpoint_allowed_types
        )

    def close(self) -> None:
        """Release resources held by this App instance.

        Closes the MongoDB client opened by :meth:`checkpointer`, if any.
        """
        if self._mongo_client is not None:
            self._mongo_client.close()
            self._mongo_client = None
            self._checkpointer = None

    # =========================================================================
    # Tools
    # =========================================================================

    def get_tools(self) -> list[Any]:
        """Get wrapped tools for ToolNode.

        In agent sandbox mode, returns tools wrapped with SecureToolWrapper that route
        all executions through OE for logging and policy enforcement.
        In other modes, returns the original LangChain tools.

        Returns:
            List of tools ready for ToolNode
        """
        tools_list = list(self._lc_tools.values())

        if self._runtime.mode != RuntimeMode.AER:
            return tools_list

        from agent_engine_runner_shared.secure_wrapper import (
            create_secure_tool_function,
        )

        wrapped_tools = []
        allow_direct = get_env_bool("RUNNER_ALLOW_DIRECT_TOOL_EXECUTION", False)

        for tool_obj in tools_list:
            tool_name = tool_obj.name
            tool_metadata = self._runtime.get_tool_metadata(tool_name)
            tool_call_metadata: dict[str, Any] | None = None
            scopes: list[str] = []
            mcp_server_name = tool_metadata.get("mcp_server")
            mcp_tool_name = tool_metadata.get("mcp_tool")
            if isinstance(mcp_server_name, str) and isinstance(mcp_tool_name, str):
                tool_call_metadata = {
                    "mcp_server": mcp_server_name,
                    "mcp_tool": mcp_tool_name,
                }
            provider = normalize_optional_str(tool_metadata.get("provider"))
            raw_scopes = tool_metadata.get("scopes")
            if isinstance(raw_scopes, list):
                scopes = [
                    scope.strip()
                    for scope in raw_scopes
                    if isinstance(scope, str) and scope.strip()
                ]
            # Always wire the StructuredTool for "content_and_artifact" so an
            # interrupt lands in ToolMessage.artifact rather than colliding with
            # real tool content. tool_declared_format tracks the tool's own
            # original choice, so a "content"-declared tool never has a genuine
            # two-element result silently split and hidden from the model.
            tool_declared_format: Literal["content", "content_and_artifact"] = (
                "content_and_artifact"
                if getattr(tool_obj, "response_format", "content")
                == "content_and_artifact"
                else "content"
            )
            response_format: Literal["content", "content_and_artifact"] = (
                "content_and_artifact"
            )

            # The tool's redact_fields policy must reach the wrapper's debug
            # argument dump (SECBUG-3072).
            raw_redact_fields = tool_metadata.get("redact_fields")
            redact_fields = (
                [f for f in raw_redact_fields if isinstance(f, str)]
                if isinstance(raw_redact_fields, list)
                else []
            )
            wrapper_func = create_secure_tool_function(
                original_tool=tool_obj,
                tool_name=tool_name,
                allow_direct=allow_direct,
                is_local=bool(tool_metadata.get("is_local", True)),
                provider=provider,
                scopes=scopes,
                metadata=tool_call_metadata,
                response_format=response_format,
                tool_declared_format=tool_declared_format,
                redact_fields=redact_fields,
                is_framework_control_flow=lambda error: isinstance(
                    error, GraphBubbleUp
                ),
                on_unknown_outcome=tool_metadata.get("on_unknown_outcome"),
            )
            wrapper_func = _with_durable_tool_result_identity(
                wrapper_func,
                tool_name=tool_name,
            )

            oauth_coroutine = None
            if provider:
                wrapper_func, oauth_coroutine = _report_api_error_to_model(
                    *_with_oauth_task(wrapper_func, tool_name=tool_name)
                )

            wrapped_tool = StructuredTool.from_function(
                func=wrapper_func,
                coroutine=oauth_coroutine,
                name=tool_obj.name,
                description=tool_obj.description,
                # Extend the schema with an injected tool_call_id so LangChain
                # hands the LLM's stable id to wrapper_func, which forwards it to
                # OE for the execution-log join key (AP-2838).
                args_schema=_args_schema_with_injected_tool_call_id(
                    tool_obj.args_schema
                ),
                response_format=response_format,
                handle_tool_error=True,
                # Forward registration-time LangChain metadata so MCP
                # annotations survive AER wrapping for app.get_tools().
                metadata=getattr(tool_obj, "metadata", None),
            )
            wrapped_tools.append(wrapped_tool)
            logger.debug("Wrapped tool: %s", tool_name)

        return wrapped_tools

    def get_tool_schemas(self) -> list[Any]:
        """Get tool schemas for llm.bind_tools().

        Returns:
            List of original LangChain tools (not wrapped)
        """
        return list(self._lc_tools.values())

    def suspend(self, reason: str, context: dict[str, Any]) -> str:
        """Generates a suspend command. If a tool should suspend, return the result
        of this function.

        Not supported on durable workflow sessions: use LangGraph's native
        ``interrupt()`` instead. A tool that returns this payload on a durable
        session fails with a clear error before the wait is recorded.
        """
        return SuspendPayload(
            suspend_reason=reason,
            suspend_context=context,
        ).to_json()

    def finish_session(self) -> SessionFinishStatus:
        """Mark this session finished so the platform frees its compute now.

        Call it when the agent is done with the session. The current turn keeps
        running and returns its result normally; once it completes, the platform
        cancels any live sub-agent runs and releases the session's agent and tool
        sandboxes instead of holding them until the idle timeout expires.

        Safe to call more than once: the first call returns REQUESTED, later
        ones ALREADY_REQUESTED. Outside an agent run (local scripts, tool sandboxes)
        there is no session to finish and the call returns UNAVAILABLE without
        raising. Calling it after the turn has already ended - e.g. from
        background work scheduled during the turn but that runs after it -
        also returns UNAVAILABLE: by then nothing is listening for the
        request anymore, so reporting REQUESTED would promise a release that
        will never happen.

        A turn that suspends for human review, or that fails, keeps its
        resources so it stays resumable and diagnosable; the session then falls
        back to the idle timeout.
        """
        return request_session_finish()

    # =========================================================================
    # Guardrails
    # =========================================================================

    def validate_llm_response(self, response: Any) -> Any:
        """Apply guardrails validation to LLM response.

        Checks if the response has content (and no tool calls), runs guardrails
        validation, and returns a new AIMessage with validated content if
        modifications were made.

        Args:
            response: LangChain AIMessage or similar response object

        Returns:
            Original or modified response after validation
        """
        has_content = (
            hasattr(response, "content")
            and isinstance(response.content, str)
            and response.content
        )
        has_tool_calls = hasattr(response, "tool_calls") and response.tool_calls

        if not has_content or has_tool_calls:
            return response

        validated_content = self._runtime.validate_output(response.content)

        if validated_content != response.content:
            from langchain_core.messages import AIMessage

            return AIMessage(
                content=validated_content,
                tool_calls=getattr(response, "tool_calls", None),
                response_metadata=getattr(response, "response_metadata", {}),
            )

        return response

    def validate_output(self, text: str) -> str:
        """Validate text output using configured guardrails.

        Args:
            text: Text to validate

        Returns:
            Validated (possibly modified) text
        """
        return self._runtime.validate_output(text)

    # =========================================================================
    # Agent-to-Agent (A2A)
    # =========================================================================

    def a2a_tools(self) -> list[Any]:
        """Get LangChain tools for A2A agent discovery and invocation.

        Returns StructuredTool instances that execute in the agent sandbox process
        (not via the tool sandbox) because A2A requires the execution context's
        OE URL and A2A JWT.

        Bind them to the LLM and pass to ToolNode alongside any @app.tool
        tools::

            a2a = app.a2a_tools()
            llm_with_tools = llm.bind_tools(app.get_tool_schemas() + a2a)
            ToolNode(app.get_tools() + a2a)

        Returns:
            List of LangChain tools for discover_agents and invoke_agent.
            Empty list when A2A is not enabled in agent.yaml.
        """
        if not self.agent_config.a2a.enabled:
            return []

        from agent_engine_sdk_langgraph.a2a_tools import build_a2a_tools

        return build_a2a_tools(self._runtime)

    # =========================================================================
    # Context
    # =========================================================================

    def get_current_user_id(self) -> str | None:
        """Get current execution context user ID.

        Returns:
            User ID from the current execution context, or None
        """
        return self._runtime.get_current_user_id()

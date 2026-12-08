"""Durable activity synchronization with short-term Memory."""

import logging
import threading
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Protocol, TypedDict

from agent_engine_sdk.models import LLMResponse

from agent_engine_runner_shared.context import RunMetadataState
from agent_engine_runner_shared.generated.workflow.v1.activity_pb2 import (
    ActivityContext,
    ActivityMemoryCommand,
    MemoryWrite,
)
from agent_engine_runner_shared.generated.workflow.v1.common_pb2 import WorkflowIdentity
from agent_engine_runner_shared.memory import (
    AssistantMemoryTurn,
    MemoryToolCall,
    MemoryTurn,
    ToolMemoryTurn,
    UserMemoryTurn,
)
from agent_engine_runner_shared.secure_wrapper import CALL_INTERRUPTED_ARTIFACT_KEY
from agent_engine_runner_shared.utils import normalize_content

logger = logging.getLogger(__name__)


class _TurnIdentity(TypedDict):
    session_id: str
    org_id: str
    user_id: str
    project_id: str
    agent_id: str
    idempotency_key: str
    metadata: Optional[Dict[str, Any]]


class _WorkflowMemoryClient(Protocol):
    def ensure_memory_written(self, command: ActivityMemoryCommand) -> None: ...


def validate_durable_memory_identity(
    identity: WorkflowIdentity,
    user_id: Optional[str],
) -> None:
    """Reject incomplete durable Memory attribution before tenant work starts."""
    scope = identity.tenant_scope
    if not user_id or not all(
        (
            identity.execution_id,
            identity.session_id,
            scope.org_id,
            scope.project_id,
            scope.workspace_id,
        )
    ):
        raise ValueError("durable Memory identity is incomplete")


class DurableMemoryState:
    """Own durable Memory projection, delivery, and pending user input."""

    def __init__(
        self,
        pending_user_message: Optional[str] = None,
        run_metadata: Optional[RunMetadataState] = None,
    ) -> None:
        self._pending_user_message = pending_user_message
        self._run_metadata = run_metadata
        self._recorded_metadata: Optional[Dict[str, Any]] = None
        self._has_recorded = False
        self._warned_metadata_changed = False
        self._lock = threading.Lock()

    def synchronize_llm(
        self,
        client: _WorkflowMemoryClient,
        context: ActivityContext,
        result: Any,
        *,
        user_id: Optional[str],
    ) -> None:
        """Synchronize one live or replayed LLM outcome."""
        projection = self._projection(context, user_id)
        self._synchronize(client, context, projection, self._llm_writes(projection, result))

    def acknowledge(self, client: _WorkflowMemoryClient, context: ActivityContext) -> None:
        """Close an activity in Memory that contributes nothing to the conversation.

        Every completed activity needs an acknowledged Memory batch before its
        step can commit. The pending user input is left pending: it belongs
        with the first activity that carries conversation content.
        """
        client.ensure_memory_written(
            ActivityMemoryCommand(
                workflow_identity=context.workflow_identity,
                activity_id=context.activity_id,
                attempt_id=context.attempt_id,
                fencing_token=context.fencing_token,
                memory_writes=[],
            )
        )

    def synchronize_tool(
        self,
        client: _WorkflowMemoryClient,
        context: ActivityContext,
        result: Any,
        *,
        user_id: Optional[str],
        tool_call_id: Optional[str],
        tool_name: str,
    ) -> None:
        """Synchronize one live or replayed tool outcome."""
        projection = self._projection(context, user_id)
        writes: List[MemoryWrite] = []
        if result != {CALL_INTERRUPTED_ARTIFACT_KEY: True}:
            content = normalize_content(result)
            if tool_call_id and content:
                writes.append(projection.tool(content, tool_call_id, tool_name))
            elif tool_call_id:
                logger.warning(
                    "Skipping incompatible durable Memory tool result",
                    extra={"activity_id": context.activity_id},
                )
        self._synchronize(client, context, projection, writes)

    def _projection(
        self,
        context: ActivityContext,
        user_id: Optional[str],
    ) -> "DurableMemoryProjection":
        metadata = self._run_metadata.get() if self._run_metadata is not None else None
        return DurableMemoryProjection.from_activity(context, user_id, metadata)

    @staticmethod
    def _llm_writes(
        projection: "DurableMemoryProjection",
        result: Any,
    ) -> List[MemoryWrite]:
        try:
            response = LLMResponse.model_validate(result)
            tool_calls = None
            if response.tool_calls:
                tool_calls = []
                for tool_call in response.tool_calls:
                    arguments = tool_call.args if tool_call.args is not None else {}
                    if not isinstance(arguments, (dict, str)):
                        raise ValueError("tool-call arguments must be an object or string")
                    tool_calls.append(
                        MemoryToolCall(
                            id=tool_call.id or "",
                            name=tool_call.name or "",
                            arguments=arguments,
                        )
                    )
            if not response.content and not tool_calls:
                raise ValueError("assistant result has no content or tool calls")
            return [projection.assistant(response.content, tool_calls)]
        except (TypeError, ValueError):
            logger.warning(
                "Skipping incompatible durable Memory LLM result",
                extra={"activity_id": projection.activity_id},
            )
            return []

    def _synchronize(
        self,
        client: _WorkflowMemoryClient,
        context: ActivityContext,
        projection: "DurableMemoryProjection",
        result_writes: List[MemoryWrite],
    ) -> None:
        with self._lock:
            pending_user_message = self._pending_user_message
        writes = result_writes
        if pending_user_message is not None:
            writes = [projection.user_input(pending_user_message), *writes]
        client.ensure_memory_written(
            ActivityMemoryCommand(
                workflow_identity=context.workflow_identity,
                activity_id=context.activity_id,
                attempt_id=context.attempt_id,
                fencing_token=context.fencing_token,
                memory_writes=writes,
            )
        )
        with self._lock:
            self._pending_user_message = None
            if not writes:
                return
            changed = self._has_recorded and projection.metadata != self._recorded_metadata
            self._has_recorded = True
            self._recorded_metadata = projection.metadata
            if not changed or self._warned_metadata_changed:
                return
            self._warned_metadata_changed = True
        # Turns already recorded are not rewritten, so they stay in the Memory
        # pool their metadata put them in. The agent author has to move the
        # set_run_metadata call ahead of the first model or tool call.
        logger.warning(
            "Run metadata changed after turns of this run were recorded; the "
            "earlier turns keep the metadata they were recorded with. Call "
            "set_run_metadata before the first model or tool call.",
            extra={"activity_id": context.activity_id},
        )


@dataclass(frozen=True)
class DurableMemoryProjection:
    """Build exact STM writes for one durable activity."""

    execution_id: str
    activity_id: str
    session_id: str
    org_id: str
    project_id: str
    workspace_id: str
    user_id: str
    metadata: Optional[Dict[str, Any]] = None

    @classmethod
    def from_activity(
        cls,
        context: ActivityContext,
        user_id: Optional[str],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> "DurableMemoryProjection":
        identity = context.workflow_identity
        scope = identity.tenant_scope
        validate_durable_memory_identity(identity, user_id)
        if user_id is None:
            raise ValueError("durable Memory identity is incomplete")
        if not context.activity_id:
            raise ValueError("durable Memory identity is incomplete")
        return cls(
            execution_id=identity.execution_id,
            activity_id=context.activity_id,
            session_id=identity.session_id,
            org_id=scope.org_id,
            project_id=scope.project_id,
            workspace_id=scope.workspace_id,
            user_id=user_id,
            metadata=metadata,
        )

    def user_input(self, content: str) -> MemoryWrite:
        write_id = f"workflow:{self.execution_id}:input"
        return self._write(
            write_id,
            UserMemoryTurn(content=content, **self._turn_identity(write_id)),
        )

    def assistant(
        self,
        content: str,
        tool_calls: Optional[List[MemoryToolCall]],
    ) -> MemoryWrite:
        write_id = f"workflow:{self.execution_id}:{self.activity_id}:assistant:0"
        return self._write(
            write_id,
            AssistantMemoryTurn(
                content=content,
                tool_calls=tool_calls,
                **self._turn_identity(write_id),
            ),
        )

    def tool(
        self,
        content: str,
        tool_call_id: str,
        tool_name: str,
    ) -> MemoryWrite:
        write_id = f"workflow:{self.execution_id}:{self.activity_id}:tool:0"
        return self._write(
            write_id,
            ToolMemoryTurn(
                content=content,
                tool_call_id=tool_call_id,
                tool_name=tool_name,
                **self._turn_identity(write_id),
            ),
        )

    def _turn_identity(self, write_id: str) -> _TurnIdentity:
        return {
            "session_id": self.session_id,
            "org_id": self.org_id,
            "user_id": self.user_id,
            "project_id": self.project_id,
            "agent_id": self.workspace_id,
            "idempotency_key": write_id,
            "metadata": self.metadata,
        }

    @staticmethod
    def _write(write_id: str, turn: MemoryTurn) -> MemoryWrite:
        return MemoryWrite(id=write_id, payload_json=turn.payload_json())

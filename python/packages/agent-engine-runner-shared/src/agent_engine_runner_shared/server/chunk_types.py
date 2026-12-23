"""Wire-protocol constants for agent sandbox → OE stream chunks.

Centralized so a typo in one site can't silently desync the consumer.
Values are stable strings forwarded verbatim through OE to the API gateway
and on to the UI; do not rename without coordinating across all three
layers (and the Go-side ``StreamChunk`` model).
"""

from __future__ import annotations

__all__ = [
    "CUSTOM_EVENT",
    "DONE",
    "DURABLE_ACK_INCOMPLETE_ERROR_CODE",
    "ERROR",
    "LLM_CREDENTIAL_REJECTED_ERROR_CODE",
    "LLM_INVOCATION_ERROR_CODE",
    "POLICY_DENIED_ERROR_CODE",
    "RUNTIME_LOST_ERROR_CODE",
    "STEP",
    "SUBAGENT_END",
    "SUBAGENT_START",
    "TEXT",
    "TIMEOUT_ERROR_CODE",
    "TOOL_CREDENTIAL_REJECTED_ERROR_CODE",
    "LLM_INVOCATION_ERROR_SOURCE",
]

# Token of agent output (post-``<think>`` filter, per-source state).
TEXT = "text"

# Subagent lifecycle markers — emitted only when guardrails are disabled.
SUBAGENT_START = "subagent_start"
SUBAGENT_END = "subagent_end"

# Mid-execution progress update emitted by tool functions via emit_step().
STEP = "step"

# Output-parser frame: carries only the ``custom_event``
# payload field, no platform data. Consumers gate on both this chunk_type and
# the field's presence — chunk_type is the explicit discriminator; presence
# guards against a parser payload of JSON ``null``.
CUSTOM_EVENT = "custom_event"

# Stream terminators.
DONE = "done"
ERROR = "error"

# Machine-readable discriminator set on ``metadata.error_code`` of an ERROR
# chunk/callback when the OE policy engine denied the call (as opposed to a
# crash or timeout). Lets the OE/UI render a "blocked by policy" outcome
# distinctly instead of string-matching the error message. Forwarded verbatim
# like the chunk_type values above.
POLICY_DENIED_ERROR_CODE = "policy_denied"

# Machine-readable discriminator set on ``metadata.error_code`` of an ERROR
# chunk/callback when a tool or LLM call exceeds its deadline. Older runners
# also use this code for whole-turn expiry, so consumers cannot assume which
# deadline a bare timeout describes.
TIMEOUT_ERROR_CODE = "timeout"

# Machine-readable discriminator set on ``metadata.error_code`` of an ERROR
# chunk/callback when the agent's LLM call failed after OE approval (provider
# 401/404, rate limit, etc.). ``metadata.source`` is ``llm`` so invoke
# attribution does not have to string-match the error prose.
LLM_INVOCATION_ERROR_CODE = "llm_invocation_failed"

# Owner attribution for LLM-provider failures. Must match the gateway's
# invoke-owner source switch.
LLM_INVOCATION_ERROR_SOURCE = "llm"

# Machine-readable discriminator set on ``metadata.error_code`` when the LLM
# provider rejected the configured credential (HTTP 401/403). Unlike
# ``llm_invocation_failed`` this is deliberately stamped WITHOUT
# ``metadata.source``: the fix is the customer's own project secret, and the
# gateway's owner switch maps the bare code to client-owned, whereas an
# ``llm`` source would attribute it to provider flakiness.
LLM_CREDENTIAL_REJECTED_ERROR_CODE = "llm_credential_rejected"

# Same carrier when a run fails because a tool call's classified external-API
# failure was an auth rejection (AUTH_FAILED): the rejected credential is one
# of the project's secrets for that tool, not the LLM key. Also stamped
# without ``metadata.source`` so the code drives client-owned attribution.
TOOL_CREDENTIAL_REJECTED_ERROR_CODE = "tool_credential_rejected"

# Machine-readable discriminator set on ``metadata.error_code`` of an ERROR
# chunk/callback when the turn's stream chunks could not be durably
# acknowledged within the turn budget, so the turn is failed instead of being
# presented as complete. A resume can retry.
DURABLE_ACK_INCOMPLETE_ERROR_CODE = "durable_ack_incomplete"

# Machine-readable discriminator set on ``metadata.error_code`` of an ERROR
# chunk/callback when a durable turn's attempt lease was revoked or superseded
# before settlement (a stale fence). The work did not fail; this worker can no
# longer report its outcome, and the caller may retry the turn.
RUNTIME_LOST_ERROR_CODE = "runtime_lost"

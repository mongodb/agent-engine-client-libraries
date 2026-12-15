"""Tests for delegated tool authorization models."""

from agent_engine_runner_shared.models import (
    ToolAuthorization,
    ToolPodExecuteRequest,
    ToolPodExecuteResponse,
)


def test_tool_pod_execute_request_parses_authorization_payload() -> None:
    req = ToolPodExecuteRequest(
        execution_id="exec-1",
        tool_name="list_repos",
        arguments={"org": "mongodb"},
        session_id="session-1",
        authorization={"token": "secret-token", "expires_at": 1_735_689_600},
    )

    assert req.authorization is not None
    assert req.authorization.token == "secret-token"
    assert req.authorization.expires_at == 1_735_689_600


def test_tool_authorization_repr_redacts_token_value() -> None:
    auth = ToolAuthorization(token="very-secret-token", expires_at=1_735_689_600)

    # repr=False on the token field should prevent token values from being rendered.
    assert "very-secret-token" not in repr(auth)


def test_tool_authorization_keeps_resource_and_generation_and_defaults_to_none() -> None:
    bound = ToolAuthorization.model_validate(
        {"token": "t", "resource": "https://mcp.example.com/mcp", "generation": 3}
    )
    assert (bound.resource, bound.generation) == ("https://mcp.example.com/mcp", 3)

    legacy = ToolAuthorization.model_validate({"token": "t"})
    assert (legacy.resource, legacy.generation) == (None, None)


def test_tool_pod_execute_response_round_trips_auth_outcome_and_defaults_to_none() -> None:
    res = ToolPodExecuteResponse.model_validate(
        {"status": "error", "auth_outcome": {"kind": "needs_scope", "scopes": ["repo:write"]}}
    )
    assert res.auth_outcome is not None
    assert res.auth_outcome.kind == "needs_scope"
    assert res.auth_outcome.scopes == ["repo:write"]

    assert ToolPodExecuteResponse(status="error").auth_outcome is None

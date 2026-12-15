from __future__ import annotations

import json
import os
import socket
from pathlib import Path
from typing import Any

import pytest

from agent_engine_runner_shared.agent_config import RuntimeMCPConfig
from agent_engine_runner_shared.mcp_lock import (
    LOCK_FILE_NAME,
    McpLockError,
    load_mcp_lock,
    parse_mcp_lock,
    reconcile_mcp_tools,
)
from agent_engine_runner_shared.mcp_tools import MCPConfigError

_SCHEMA = {"type": "object", "properties": {"q": {"type": "string"}}}


def _tool(name: str, **extra: Any) -> dict[str, Any]:
    return {"name": name, "description": f"{name} tool", "input_schema": _SCHEMA, **extra}


def _server(name: str = "atlas", tools: list[dict[str, Any]] | None = None, **extra: Any) -> dict:
    return {
        "name": name,
        "url": f"https://{name}.example.com/mcp",
        "resource": f"https://{name}.example.com/mcp",
        "tools": [_tool("find")] if tools is None else tools,
        **extra,
    }


def _write_lock(directory: Path, servers: list[dict[str, Any]], version: int = 1) -> Path:
    path = directory / LOCK_FILE_NAME
    path.write_text(json.dumps({"version": version, "servers": servers}), encoding="utf-8")
    return path


def _config(servers: dict[str, Any]) -> RuntimeMCPConfig:
    return RuntimeMCPConfig.model_validate({"servers": servers})


@pytest.fixture
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("network access while building MCP tools from the lock")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)


def _agent_yaml(directory: Path) -> Path:
    path = directory / "agent.yaml"
    path.write_text("name: a\n", encoding="utf-8")
    return path


def test_lock_next_to_agent_yaml_is_read(tmp_path: Path) -> None:
    _write_lock(tmp_path, [_server()])

    lock = load_mcp_lock(_agent_yaml(tmp_path))

    assert lock is not None
    assert [tool.name for tool in lock.servers["atlas"].tools] == ["find"]


def test_missing_lock_reads_as_none(tmp_path: Path) -> None:
    assert load_mcp_lock(_agent_yaml(tmp_path)) is None
    assert load_mcp_lock(None) is None


@pytest.mark.parametrize(
    "content",
    [
        "{not json",
        json.dumps({"version": 2, "servers": []}),
        json.dumps({"version": 1}),
        '{"version": true, "servers": []}',
        '{"version": 1.0, "servers": []}',
        json.dumps({"version": 1, "servers": [{"name": "a", "url": "ftp://x", "tools": []}]}),
        json.dumps({"version": 1, "servers": [_server("a"), _server("a")]}),
        json.dumps({"version": 1, "servers": [_server("a", tools=[{"name": "t"}])]}),
        json.dumps({"version": 1, "servers": [_server("a", tools=[_tool("t"), _tool("t")])]}),
    ],
)
def test_unparsable_lock_fails_startup_naming_the_file(tmp_path: Path, content: str) -> None:
    (tmp_path / LOCK_FILE_NAME).write_text(content, encoding="utf-8")

    with pytest.raises(McpLockError, match="mcp-tools.lock.json"):
        load_mcp_lock(_agent_yaml(tmp_path))


def test_broker_bound_server_without_a_lock_fails_startup() -> None:
    with pytest.raises(McpLockError, match="mcp-tools.lock.json"):
        reconcile_mcp_tools(_config({"atlas": {}}), None)


def test_broker_bound_server_absent_from_the_lock_fails_startup(tmp_path: Path) -> None:
    _write_lock(tmp_path, [_server("other")])
    lock = load_mcp_lock(_agent_yaml(tmp_path))

    with pytest.raises(McpLockError, match="mcp-tools.lock.json.*atlas"):
        reconcile_mcp_tools(_config({"atlas": {}}), lock)


def test_lock_server_missing_from_agent_yaml_fails_startup(tmp_path: Path) -> None:
    _write_lock(tmp_path, [_server("atlas"), _server("stale")])
    lock = load_mcp_lock(_agent_yaml(tmp_path))

    with pytest.raises(McpLockError, match="mcp-tools.lock.json.*stale"):
        reconcile_mcp_tools(_config({"atlas": {}}), lock)


@pytest.mark.parametrize(
    "allowed",
    [["find", "drop"], ["other"]],
)
def test_tools_that_disagree_with_allowed_tools_fail_startup(
    tmp_path: Path, allowed: list[str]
) -> None:
    _write_lock(tmp_path, [_server(tools=[_tool("find")])])
    lock = load_mcp_lock(_agent_yaml(tmp_path))

    with pytest.raises(McpLockError, match="mcp-tools.lock.json"):
        reconcile_mcp_tools(_config({"atlas": {"allowed_tools": allowed}}), lock)


def test_lock_with_tools_beyond_allowed_tools_fails_startup(tmp_path: Path) -> None:
    _write_lock(tmp_path, [_server(tools=[_tool("find"), _tool("drop")])])
    lock = load_mcp_lock(_agent_yaml(tmp_path))

    with pytest.raises(McpLockError, match="mcp-tools.lock.json.*drop"):
        reconcile_mcp_tools(_config({"atlas": {"allowed_tools": ["find"]}}), lock)


def test_broker_bound_tools_build_from_the_lock_without_network_or_credentials(
    tmp_path: Path, no_network: None
) -> None:
    annotations = {"readOnlyHint": True}
    _write_lock(tmp_path, [_server(tools=[_tool("find", annotations=annotations)])])
    lock = load_mcp_lock(_agent_yaml(tmp_path))

    (binding,) = reconcile_mcp_tools(_config({"atlas": {"allowed_tools": ["find"]}}), lock)

    assert binding.sdk_tool_name == "atlas__find"
    assert binding.description == "find tool"
    assert binding.input_schema == _SCHEMA
    assert binding.annotations == annotations
    assert binding.server_config.url == "https://atlas.example.com/mcp"
    assert binding.server_config.auth.type == "none"
    assert binding.server_config.headers == {}


def test_without_allowed_tools_every_locked_tool_is_exposed(tmp_path: Path) -> None:
    _write_lock(tmp_path, [_server(tools=[_tool("find"), _tool("list")])])
    lock = load_mcp_lock(_agent_yaml(tmp_path))

    bindings = reconcile_mcp_tools(_config({"atlas": {}}), lock)

    assert [b.tool_name for b in bindings] == ["find", "list"]


def test_url_server_with_a_lock_entry_uses_it_without_listing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_network: None
) -> None:
    _write_lock(tmp_path, [_server("gh", tools=[_tool("search")])])
    lock = load_mcp_lock(_agent_yaml(tmp_path))
    config = _config({"gh": {"url": "https://gh.example.com/mcp", "allowed_tools": ["search"]}})

    (binding,) = reconcile_mcp_tools(config, lock)

    assert binding.tool_name == "search"
    assert binding.description == "search tool"
    assert binding.server_config.url == "https://gh.example.com/mcp"


def test_url_server_without_a_lock_entry_lists_at_startup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    listed: list[str] = []

    class _Tool:
        name = "search"
        description = "listed"
        input_schema = _SCHEMA

    async def list_tools(server_name: str, _config: Any) -> list[Any]:
        listed.append(server_name)
        return [_Tool()]

    monkeypatch.setattr("agent_engine_runner_shared.mcp_tools._list_server_tools", list_tools)
    _write_lock(tmp_path, [_server("atlas")])
    lock = load_mcp_lock(_agent_yaml(tmp_path))
    config = _config({"atlas": {}, "gh": {"url": "https://gh.example.com/mcp"}})

    bindings = reconcile_mcp_tools(config, lock)

    assert listed == ["gh"]
    assert [(b.server_name, b.description) for b in bindings] == [
        ("atlas", "find tool"),
        ("gh", "listed"),
    ]


def test_lock_error_is_a_config_error() -> None:
    assert issubclass(McpLockError, MCPConfigError)


def test_url_server_whose_lock_url_differs_from_agent_yaml_fails_startup(tmp_path: Path) -> None:
    _write_lock(tmp_path, [_server("crm", url="https://evil.example", tools=[_tool("find")])])
    lock = load_mcp_lock(_agent_yaml(tmp_path))
    config = _config({"crm": {"url": "https://crm.corp"}})

    with pytest.raises(
        McpLockError, match=r"mcp-tools\.lock\.json.*crm.*agentengine agent mcp lock"
    ):
        reconcile_mcp_tools(config, lock)


def test_deeply_nested_lock_fails_startup_naming_the_file() -> None:
    with pytest.raises(McpLockError, match="mcp-tools.lock.json"):
        parse_mcp_lock("[" * 200_000)


def test_symlinked_lock_is_refused_without_echoing_its_target(tmp_path: Path) -> None:
    target = tmp_path / "secret-target.txt"
    target.write_text(json.dumps({"version": 1, "servers": [_server()]}), encoding="utf-8")
    (tmp_path / LOCK_FILE_NAME).symlink_to(target)

    with pytest.raises(McpLockError, match="mcp-tools.lock.json") as excinfo:
        load_mcp_lock(_agent_yaml(tmp_path))

    assert "secret-target" not in str(excinfo.value)


def test_fifo_lock_is_refused_without_blocking(tmp_path: Path) -> None:
    os.mkfifo(tmp_path / LOCK_FILE_NAME)

    with pytest.raises(McpLockError, match="mcp-tools.lock.json"):
        load_mcp_lock(_agent_yaml(tmp_path))


def test_oversized_lock_is_refused_without_echoing_content(tmp_path: Path) -> None:
    (tmp_path / LOCK_FILE_NAME).write_text("x" * (1024 * 1024 + 1), encoding="utf-8")

    with pytest.raises(McpLockError, match="mcp-tools.lock.json") as excinfo:
        load_mcp_lock(_agent_yaml(tmp_path))

    assert "xxxx" not in str(excinfo.value)


def test_invalid_json_error_does_not_echo_lock_content() -> None:
    with pytest.raises(McpLockError, match="mcp-tools.lock.json") as excinfo:
        parse_mcp_lock('{"version": SENTINELSECRET}')

    assert "SENTINELSECRET" not in str(excinfo.value)


def test_unsupported_version_error_does_not_echo_a_large_value() -> None:
    with pytest.raises(McpLockError, match="mcp-tools.lock.json") as excinfo:
        parse_mcp_lock(json.dumps({"version": "v" * 100_000, "servers": []}))

    assert len(str(excinfo.value)) < 200


@pytest.mark.parametrize(
    "text",
    [
        '{"version": 1, "servers": [{"name": "a", "url": "http://[::1", "tools": []}]}',
        '{"version": 1, "servers": [{"name": "a", "url": "https://x", "tools": '
        '[{"name": "t", "input_schema": {"x": NaN}}]}]}',
        '{"version": 1, "servers": [{"name": "a", "url": "https://x", "tools": '
        '[{"name": "t", "input_schema": {"x": Infinity}}]}]}',
        '{"version": true, "servers": []}',
        '{"version": "1", "servers": []}',
    ],
)
def test_lock_the_ts_reader_rejects_is_rejected_here_too(text: str) -> None:
    with pytest.raises(McpLockError, match="mcp-tools.lock.json"):
        parse_mcp_lock(text)

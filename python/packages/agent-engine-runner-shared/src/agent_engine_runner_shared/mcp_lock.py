"""Reader and reconciler for ``mcp-tools.lock.json``; schema: ``client-libraries/agentengine-cli/internal/mcplock/types.go``."""

from __future__ import annotations

import json
import os
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from agent_engine_runner_shared.agent_config import RuntimeAgentConfig, RuntimeMCPConfig
from agent_engine_runner_shared.mcp_tools import (
    MCPConfigError,
    MCPToolBinding,
    bind_mcp_tools,
    claim_mcp_sdk_tool_name,
    discover_mcp_tools,
)

LOCK_FILE_NAME = "mcp-tools.lock.json"
LOCK_VERSION = 1
MAX_LOCK_BYTES = 1024 * 1024


class McpLockError(MCPConfigError):
    """Raised when the lock is missing, unreadable, or disagrees with ``agent.yaml``."""


@dataclass(frozen=True)
class McpLockTool:
    name: str
    description: str
    input_schema: dict[str, Any]
    annotations: dict[str, Any] | None = None


@dataclass(frozen=True)
class McpLockServer:
    name: str
    url: str
    resource: str
    tools: tuple[McpLockTool, ...]


@dataclass(frozen=True)
class McpLock:
    servers: dict[str, McpLockServer]


def _invalid(detail: str) -> McpLockError:
    return McpLockError(f"{LOCK_FILE_NAME} is invalid: {detail}")


def _string(value: Any, field: str, *, required: bool = True) -> str:
    if value is None and not required:
        return ""
    if not isinstance(value, str):
        raise _invalid(f"{field} must be a {'non-empty ' if required else ''}string")
    if required and value.strip() == "":
        raise _invalid(f"{field} must be a non-empty string")
    return value


def _parse_tool(server_name: str, raw: Any) -> McpLockTool:
    if not isinstance(raw, dict):
        raise _invalid(f"server {server_name!r} has a tool that is not an object")
    name = _string(raw.get("name"), f"server {server_name!r} tool name")
    where = f"server {server_name!r} tool {name!r}"
    schema = raw.get("input_schema")
    if not isinstance(schema, dict):
        raise _invalid(f"{where} input_schema must be an object")
    annotations = raw.get("annotations")
    if annotations is not None and not isinstance(annotations, dict):
        raise _invalid(f"{where} annotations must be an object")
    return McpLockTool(
        name=name,
        description=_string(raw.get("description"), f"{where} description", required=False),
        input_schema=schema,
        annotations=annotations,
    )


def _parse_server(raw: Any) -> McpLockServer:
    if not isinstance(raw, dict):
        raise _invalid("a server entry is not an object")
    name = _string(raw.get("name"), "server name")
    url = _string(raw.get("url"), f"server {name!r} url")
    try:
        parsed = urlparse(url)
        scheme, host = parsed.scheme, parsed.hostname
    except ValueError:
        scheme, host = "", None
    if scheme not in {"http", "https"} or not host:
        raise _invalid(f"server {name!r} url must be an absolute http(s) URL")
    raw_tools = raw.get("tools")
    if not isinstance(raw_tools, list):
        raise _invalid(f"server {name!r} tools must be a list")
    tools = tuple(_parse_tool(name, tool) for tool in raw_tools)
    if len({tool.name for tool in tools}) != len(tools):
        raise _invalid(f"server {name!r} lists a tool more than once")
    return McpLockServer(
        name=name,
        url=url,
        resource=_string(raw.get("resource"), f"server {name!r} resource", required=False),
        tools=tools,
    )


def _reject_constant(name: str) -> Any:
    raise ValueError(name)


def _short_repr(value: Any) -> str:
    text = repr(value)
    return text if len(text) <= 32 else f"{type(value).__name__} value"


def parse_mcp_lock(text: str) -> McpLock:
    try:
        data = json.loads(text, parse_constant=_reject_constant)
    except RecursionError as exc:
        raise _invalid("nested too deeply") from exc
    except ValueError as exc:
        # The parser's message can quote the file's content, so none of it is repeated.
        raise _invalid("not valid JSON") from exc
    if not isinstance(data, dict):
        raise _invalid("top level must be an object")
    version = data.get("version")
    if type(version) is not int or version != LOCK_VERSION:
        raise _invalid(f"unsupported version {_short_repr(version)}, expected {LOCK_VERSION}")
    raw_servers = data.get("servers")
    if not isinstance(raw_servers, list):
        raise _invalid("servers must be a list")
    servers: dict[str, McpLockServer] = {}
    for raw in raw_servers:
        server = _parse_server(raw)
        if server.name in servers:
            raise _invalid(f"server {server.name!r} appears more than once")
        servers[server.name] = server
    return McpLock(servers=servers)


def load_mcp_lock(agent_yaml_path: Path | None) -> McpLock | None:
    """Read the lock beside ``agent_yaml_path``; ``None`` when there is none."""

    if agent_yaml_path is None:
        return None
    path = agent_yaml_path.parent / LOCK_FILE_NAME
    # O_NOFOLLOW rejects a symlink and O_NONBLOCK keeps a FIFO from blocking the open.
    flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, flags)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise _invalid(f"cannot read {path} (not a readable regular file: {exc.strerror})") from exc
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise _invalid(f"{path} is not a regular file")
        if info.st_size > MAX_LOCK_BYTES:
            raise _invalid(f"{path} is larger than {MAX_LOCK_BYTES} bytes")
        with os.fdopen(fd, "rb", closefd=False) as handle:
            raw = handle.read(MAX_LOCK_BYTES + 1)
    except OSError as exc:
        raise _invalid(f"cannot read {path} ({exc.strerror})") from exc
    finally:
        os.close(fd)
    if len(raw) > MAX_LOCK_BYTES:
        raise _invalid(f"{path} is larger than {MAX_LOCK_BYTES} bytes")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise _invalid(f"{path} is not valid UTF-8") from exc
    return parse_mcp_lock(text)


def check_mcp_lock(config: RuntimeMCPConfig, lock: McpLock | None) -> None:
    """Raise ``McpLockError`` unless ``lock`` agrees with ``agent.yaml``.

    Every server with no ``url`` needs a lock entry; every lock entry needs a
    configured server, the same ``url`` when one is configured, and exactly the
    server's ``allowed_tools`` when those are set. Runtimes run it before
    binding tools and the Tool Pod at startup, so both refuse the same lock.
    """

    broker_bound = [name for name, server in config.servers.items() if server.url is None]
    locked = lock.servers if lock is not None else {}

    if broker_bound and lock is None:
        raise McpLockError(
            f"{LOCK_FILE_NAME} is required for the OAuth app servers "
            f"{', '.join(sorted(broker_bound))} and was not found next to agent.yaml; "
            "run `agentengine agent mcp lock`"
        )
    for name in broker_bound:
        if name not in locked:
            raise McpLockError(f"{LOCK_FILE_NAME} has no entry for server {name!r}")

    for name in sorted(locked):
        if name not in config.servers:
            raise McpLockError(
                f"{LOCK_FILE_NAME} lists server {name!r} that agent.yaml does not configure"
            )
    for name, entry in locked.items():
        configured_url = config.servers[name].url
        if configured_url is not None and entry.url != configured_url:
            raise McpLockError(
                f"{LOCK_FILE_NAME} url for server {name!r} does not match agent.yaml; "
                "run `agentengine agent mcp lock`"
            )
        allowed = config.servers[name].allowed_tools
        if allowed is None:
            continue
        locked_names = {tool.name for tool in entry.tools}
        if locked_names != set(allowed):
            differing = ", ".join(sorted(locked_names ^ set(allowed)))
            raise McpLockError(
                f"{LOCK_FILE_NAME} tools for server {name!r} disagree with allowed_tools: "
                f"{differing}"
            )


def reconcile_mcp_tools(config: RuntimeMCPConfig, lock: McpLock | None) -> list[MCPToolBinding]:
    """Build the tool bindings for every configured server, in config order.

    A server with no ``url`` requires its lock entry and takes the lock's url.
    A server with a ``url`` uses its lock entry only when the entry's url equals
    it, and lists the server when no entry is recorded.
    """

    check_mcp_lock(config, lock)
    locked = lock.servers if lock is not None else {}

    to_list = RuntimeMCPConfig(
        servers={
            name: server
            for name, server in config.servers.items()
            if server.url is not None and name not in locked
        }
    )
    listed: dict[str, list[MCPToolBinding]] = {}
    if to_list.servers:
        for binding in discover_mcp_tools(to_list):
            listed.setdefault(binding.server_name, []).append(binding)

    bindings: list[MCPToolBinding] = []
    used_names: dict[str, str] = {}
    for name, server_config in config.servers.items():
        entry = locked.get(name)
        if entry is None:
            for binding in listed.get(name, []):
                claim_mcp_sdk_tool_name(
                    used_names, binding.sdk_tool_name, binding.server_name, binding.tool_name
                )
                bindings.append(binding)
            continue
        bound_config = (
            server_config
            if server_config.url is not None
            else server_config.model_copy(update={"url": entry.url})
        )
        bindings.extend(bind_mcp_tools(name, bound_config, entry.tools, used_names))
    return bindings


def build_mcp_tools(agent_config: RuntimeAgentConfig) -> list[MCPToolBinding]:
    """Build the MCP tool bindings a runtime registers at construction."""

    if not agent_config.mcp.servers:
        return []
    return reconcile_mcp_tools(agent_config.mcp, load_mcp_lock(agent_config.path))


__all__ = [
    "LOCK_FILE_NAME",
    "LOCK_VERSION",
    "McpLock",
    "McpLockError",
    "McpLockServer",
    "McpLockTool",
    "build_mcp_tools",
    "check_mcp_lock",
    "load_mcp_lock",
    "parse_mcp_lock",
    "reconcile_mcp_tools",
]

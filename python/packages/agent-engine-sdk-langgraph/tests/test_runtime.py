import json
import socket
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from agent_engine_runner_shared.connectors import ConnectorBundleError
from agent_engine_runner_shared.context import (
    clear_execution_context,
    set_execution_context,
)
from agent_engine_runner_shared.mcp_tools import MCPConfigError
from agent_engine_sdk import BaseApp
from langchain_core.messages.tool import ToolCall
from langchain_core.runnables import RunnableConfig
from langchain_core.utils.function_calling import convert_to_openai_tool

from agent_engine_sdk_langgraph import App, LangGraphOutputParser, Memory
from agent_engine_sdk_langgraph.memory_appbound import (
    AppBoundCrudClient,
    AppBoundRuntime,
)


def _write_connector_authoring(
    tmp_path: Path, *, tool_names: list[str] | None = None
) -> Path:
    names = tool_names or ["jiradc_getComments", "jiradc_addComment"]
    definitions = {
        "source": {"name": "jiradc", "base_url": "https://jira.example/rest"},
        "auth": {"bearer": "JIRA_TOKEN"},
        "tools": [
            {
                "name": name,
                "description": f"Description for {name}.",
                "method": "GET",
                "path": f"/api/2/issue/{{issueIdOrKey}}/{index}",
                "params": {"path": ["issueIdOrKey"]},
                "inputSchema": {
                    "type": "object",
                    "properties": {"issueIdOrKey": {"type": "string"}},
                    "required": ["issueIdOrKey"],
                },
            }
            for index, name in enumerate(names)
        ],
    }
    import yaml

    connectors = tmp_path / "connectors" / "jira"
    connectors.mkdir(parents=True, exist_ok=True)
    (connectors / "jira.tool_defs.yaml").write_text(
        yaml.safe_dump(definitions, sort_keys=False), encoding="utf-8"
    )
    (connectors / "tool.yaml").write_text(
        "name: jira\n"
        "tool_defs: jira.tool_defs.yaml\n"
        "source:\n"
        "  base_url: https://jira.example/rest\n"
        "expose:\n"
        "  allow_all: true\n"
        "auth:\n"
        "  bearer: JIRA_TOKEN\n",
        encoding="utf-8",
    )
    (tmp_path / "agent.yaml").write_text(
        "name: connector-agent\n"
        "entrypoint: config.agent:app\n"
        "connectors:\n"
        "  - source: connectors/jira/tool.yaml\n",
        encoding="utf-8",
    )
    return tmp_path


class TestApp:
    """Tests for App class."""

    def test_is_base_app_subclass(self):
        """App is a BaseApp subclass."""
        assert issubclass(App, BaseApp)

    def test_init_creates_tenant_runtime(self):
        """App initialization creates underlying TenantRuntime."""
        app = App(app_name="Test Agent")

        assert app.name == "Test Agent"
        assert app._runtime is not None
        assert app._builder_fn is None

    def test_deprecation_warning_on_org_id(self, monkeypatch):
        """App(org_id=...) emits a DeprecationWarning and the env var wins."""
        monkeypatch.setenv("ORG_ID", "env_org")
        with pytest.warns(DeprecationWarning, match="org_id"):
            app = App(app_name="Test Agent", org_id="hardcoded_org")
        assert app._runtime.org_id == "env_org"

    def test_deprecation_warning_on_removed_trace_options(self):
        """App still accepts the removed trace options and warns for each."""
        with pytest.warns(DeprecationWarning, match="database_name"):
            App(app_name="Test Agent", database_name="trace_db")
        with pytest.warns(DeprecationWarning, match="traces_collection_name"):
            App(app_name="Test Agent", traces_collection_name="spans")

    def test_init_reads_agent_config_from_agent_yaml(self, monkeypatch, tmp_path):
        """App exposes the parsed agent.yaml loaded from the working directory."""
        monkeypatch.chdir(tmp_path)
        (tmp_path / "agent.yaml").write_text(
            "\n".join(
                [
                    "name: config-agent",
                    "entrypoint: config.agent:app",
                    "features:",
                    "  memory: true",
                ]
            ),
            encoding="utf-8",
        )

        app = App(app_name="Configured Agent")

        assert app.agent_config.path == tmp_path / "agent.yaml"
        assert app.agent_config.entrypoint == "config.agent:app"
        assert app.agent_config.feature_enabled("memory") is True

    def test_init_registers_connector_tools_as_remote(self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        _write_connector_authoring(tmp_path)

        app = App(app_name="Connector Agent")

        tool = app._lc_tools["jiradc_getComments"]
        assert convert_to_openai_tool(tool)["function"]["parameters"] == {
            "type": "object",
            "properties": {"issueIdOrKey": {"type": "string"}},
            "required": ["issueIdOrKey"],
        }
        metadata = app._runtime.get_tool_metadata("jiradc_getComments")
        assert metadata == {
            "name": "jiradc_getComments",
            "description": "Description for jiradc_getComments.",
            "is_local": False,
            "provider": None,
            "scopes": [],
            "network": ["jira.example"],
            "timeout_seconds": 30,
            "redact_fields": [],
            "connector": "jira",
        }
        assert app.get_tool_definitions()[0].remote is True

    def test_init_materializes_connectors_from_agent_yaml_traversal(
        self, monkeypatch, tmp_path
    ):
        """agent.yaml `connectors` entries are materialized at init and
        registered as ordinary remote tools."""
        monkeypatch.chdir(tmp_path)
        (tmp_path / "agent.yaml").write_text(
            "name: connector-agent\n"
            "entrypoint: config.agent:app\n"
            "connectors:\n"
            "  - source: connectors/jira/tool.yaml\n",
            encoding="utf-8",
        )
        connectors = tmp_path / "connectors" / "jira"
        connectors.mkdir(parents=True)
        import yaml

        definitions = {
            "source": {"name": "jiradc", "base_url": "https://jira.example/rest"},
            "auth": {"bearer": "JIRA_TOKEN"},
            "tools": [
                {
                    "name": "jiradc_getComments",
                    "description": "Returns comments for an issue.",
                    "method": "GET",
                    "path": "/api/2/issue/{issueIdOrKey}/comment",
                    "params": {"path": ["issueIdOrKey"]},
                    "inputSchema": {
                        "type": "object",
                        "properties": {"issueIdOrKey": {"type": "string"}},
                        "required": ["issueIdOrKey"],
                    },
                }
            ],
        }
        (connectors / "jira.tool_defs.yaml").write_text(
            yaml.safe_dump(definitions, sort_keys=False), encoding="utf-8"
        )
        (connectors / "tool.yaml").write_text(
            "name: jira\n"
            "tool_defs: jira.tool_defs.yaml\n"
            "source:\n"
            "  base_url: https://jira.example/rest\n"
            "expose:\n"
            "  allow_all: true\n"
            "auth:\n"
            "  bearer: JIRA_TOKEN\n",
            encoding="utf-8",
        )

        app = App(app_name="Connector Agent")

        assert "jiradc_getComments" in app._runtime._tools
        metadata = app._runtime.get_tool_metadata("jiradc_getComments")
        assert metadata["connector"] == "jira"
        assert metadata["is_local"] is False

    @patch("agent_engine_runner_shared.secure_wrapper.create_secure_tool_function")
    def test_connector_tool_uses_secure_remote_wrapper(
        self, mock_create_secure, monkeypatch, tmp_path
    ):
        monkeypatch.chdir(tmp_path)
        _write_connector_authoring(tmp_path)
        mock_create_secure.return_value = lambda **_kwargs: "wrapped"

        app = App(app_name="Connector Agent")
        app.get_tools()

        calls = {
            call.kwargs["tool_name"]: call.kwargs
            for call in mock_create_secure.call_args_list
        }
        assert calls["jiradc_getComments"]["is_local"] is False
        assert calls["jiradc_getComments"]["metadata"] is None

    def test_connector_collision_is_rejected_before_any_connector_registration(
        self, monkeypatch, tmp_path
    ):
        # Tool mode prevents App init from registering connectors before the
        # colliding tool is planted; the explicit call below is mode-independent.
        monkeypatch.setenv("RUNNER_MODE", "tool")
        monkeypatch.chdir(tmp_path)
        _write_connector_authoring(tmp_path)

        app = App(app_name="Connector Agent")

        def existing_tool() -> str:
            return "existing"

        app._register_tool_definition(
            name="jiradc_getComments",
            func=existing_tool,
            description="Existing tool",
            args_schema={},
            is_local=True,
            provider=None,
            scopes=[],
            network=[],
            timeout_seconds=30,
            redact_fields=[],
            langchain_tool=MagicMock(),
        )

        with pytest.raises(ConnectorBundleError, match="jiradc_getComments"):
            app._register_connector_tools_from_bundle()

        assert "jiradc_addComment" not in app._runtime._tools

    def test_tool_mode_does_not_load_connector_schemas(self, monkeypatch, tmp_path):
        monkeypatch.setenv("RUNNER_MODE", "tool")
        monkeypatch.chdir(tmp_path)
        _write_connector_authoring(tmp_path)

        app = App(app_name="Connector Tool Pod")

        assert app._lc_tools == {}

    @pytest.mark.parametrize(
        (
            "server_name",
            "url",
            "auth_lines",
            "tool_name",
            "expected_network",
            "timeout",
        ),
        [
            (
                "github",
                "https://api.githubcopilot.com/mcp/x/issues/readonly",
                [],
                "search_issues",
                ["api.githubcopilot.com"],
                45,
            ),
            (
                "sentry",
                "https://mcp.sentry.dev/mcp",
                ["      auth:", "        type: oauth"],
                "search_events",
                ["mcp.sentry.dev"],
                30,
            ),
        ],
    )
    def test_init_registers_mcp_tools_from_agent_yaml(
        self,
        monkeypatch,
        tmp_path,
        server_name,
        url,
        auth_lines,
        tool_name,
        expected_network,
        timeout,
    ):
        """App discovers configured MCP tools and registers them like SDK tools."""
        monkeypatch.chdir(tmp_path)
        (tmp_path / "agent.yaml").write_text(
            "\n".join(
                [
                    "name: mcp-agent",
                    "mcp:",
                    "  servers:",
                    f"    {server_name}:",
                    f"      url: {url}",
                    *auth_lines,
                    "      allowed_tools:",
                    f"        - {tool_name}",
                    f"      timeout_seconds: {timeout}",
                ]
            ),
            encoding="utf-8",
        )

        async def fake_list_server_tools(actual_server_name, config):
            assert actual_server_name == server_name
            assert config.timeout_seconds == timeout
            return [
                SimpleNamespace(
                    name=tool_name,
                    description="",
                    input_schema={
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Search query"},
                        },
                        "required": ["query"],
                    },
                )
            ]

        monkeypatch.setattr(
            "agent_engine_runner_shared.mcp_tools._list_server_tools",
            fake_list_server_tools,
        )
        app = App(app_name="MCP Agent")
        sdk_tool_name = f"{server_name}__{tool_name}"

        assert sdk_tool_name in app._lc_tools
        assert sdk_tool_name in app._runtime._tools
        expected_schema = {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query"},
            },
            "required": ["query"],
        }
        langchain_tool = app._lc_tools[sdk_tool_name]
        assert langchain_tool.args_schema == expected_schema
        assert langchain_tool.description == f"Remote MCP tool {tool_name}"
        openai_tool = convert_to_openai_tool(langchain_tool)
        assert openai_tool["function"]["parameters"] == expected_schema

        metadata = app._runtime.get_tool_metadata(sdk_tool_name)
        assert metadata["description"] == f"Remote MCP tool {tool_name}"
        assert metadata["is_local"] is False
        assert metadata["network"] == expected_network
        assert metadata["timeout_seconds"] == timeout
        assert metadata["redact_fields"] == []
        assert metadata["mcp_server"] == server_name
        assert metadata["mcp_tool"] == tool_name

        tool_defs = app.get_tool_definitions()
        assert len(tool_defs) == 1
        assert tool_defs[0].name == sdk_tool_name
        assert tool_defs[0].description == f"Remote MCP tool {tool_name}"
        assert tool_defs[0].remote is True
        assert tool_defs[0].args_schema == expected_schema
        assert tool_defs[0].network == expected_network

    @patch("agent_engine_runner_shared.secure_wrapper.create_secure_tool_function")
    def test_get_tools_passes_mcp_original_name_metadata(
        self,
        mock_create_secure,
        monkeypatch,
        tmp_path,
    ):
        """AER forwards discovered MCP names for Tool Pod calls."""
        monkeypatch.chdir(tmp_path)
        (tmp_path / "agent.yaml").write_text(
            "\n".join(
                [
                    "name: mcp-agent",
                    "mcp:",
                    "  servers:",
                    "    tableau:",
                    "      url: https://tableau.example.com/mcp",
                ]
            ),
            encoding="utf-8",
        )

        async def fake_list_server_tools(actual_server_name, _config):
            assert actual_server_name == "tableau"
            return [
                SimpleNamespace(
                    name="get-view-data",
                    description="",
                    input_schema={"type": "object", "properties": {}},
                )
            ]

        monkeypatch.setattr(
            "agent_engine_runner_shared.mcp_tools._list_server_tools",
            fake_list_server_tools,
        )
        mock_create_secure.return_value = lambda **kwargs: "wrapped"

        app = App(app_name="MCP Agent")
        app.get_tools()

        mock_create_secure.assert_called_once()
        assert (
            mock_create_secure.call_args.kwargs["tool_name"] == "tableau__get_view_data"
        )
        assert mock_create_secure.call_args.kwargs["metadata"] == {
            "mcp_server": "tableau",
            "mcp_tool": "get-view-data",
        }

    def test_get_tools_exposes_mcp_annotations(self, monkeypatch, tmp_path):
        """AER get_tools() preserves metadata.annotations from tools/list."""
        from agent_engine_runner_shared import RuntimeMode

        monkeypatch.chdir(tmp_path)
        (tmp_path / "agent.yaml").write_text(
            "\n".join(
                [
                    "name: mcp-agent",
                    "mcp:",
                    "  servers:",
                    "    github:",
                    "      url: https://mcp.example.com/github",
                ]
            ),
            encoding="utf-8",
        )
        annotations = {
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
            "title": "Search issues",
        }

        async def fake_list_server_tools(_server_name, _config):
            return [
                SimpleNamespace(
                    name="search_issues",
                    description="Search GitHub issues",
                    input_schema={"type": "object", "properties": {}},
                    annotations=annotations,
                )
            ]

        monkeypatch.setattr(
            "agent_engine_runner_shared.mcp_tools._list_server_tools",
            fake_list_server_tools,
        )
        app = App(app_name="MCP Agent")
        app._runtime.mode = RuntimeMode.AER

        raw = app._lc_tools["github__search_issues"]
        assert raw.metadata == {"annotations": annotations}

        wrapped = app.get_tools()[0]
        assert wrapped.metadata == {"annotations": annotations}

    def test_get_tools_omits_mcp_annotations_when_server_sent_none(
        self, monkeypatch, tmp_path
    ):
        from agent_engine_runner_shared import RuntimeMode

        monkeypatch.chdir(tmp_path)
        (tmp_path / "agent.yaml").write_text(
            "\n".join(
                [
                    "name: mcp-agent",
                    "mcp:",
                    "  servers:",
                    "    github:",
                    "      url: https://mcp.example.com/github",
                ]
            ),
            encoding="utf-8",
        )

        async def fake_list_server_tools(_server_name, _config):
            return [
                SimpleNamespace(
                    name="search_issues",
                    description="Search GitHub issues",
                    input_schema={"type": "object", "properties": {}},
                )
            ]

        monkeypatch.setattr(
            "agent_engine_runner_shared.mcp_tools._list_server_tools",
            fake_list_server_tools,
        )
        app = App(app_name="MCP Agent")
        app._runtime.mode = RuntimeMode.AER

        raw = app._lc_tools["github__search_issues"]
        assert not (raw.metadata or {}).get("annotations")
        wrapped = app.get_tools()[0]
        assert not (wrapped.metadata or {}).get("annotations")

    def test_init_skips_mcp_discovery_outside_aer_mode(self, monkeypatch, tmp_path):
        """Only AER discovers MCP schemas."""
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("RUNNER_MODE", "tool")
        (tmp_path / "agent.yaml").write_text(
            "\n".join(
                [
                    "name: mcp-agent",
                    "mcp:",
                    "  servers:",
                    "    github:",
                    "      url: https://api.githubcopilot.com/mcp/x/issues/readonly",
                    "      allowed_tools:",
                    "        - search_issues",
                ]
            ),
            encoding="utf-8",
        )

        with patch("agent_engine_sdk_langgraph.runtime.build_mcp_tools") as mock_build:
            app = App(app_name="MCP Tool Pod")

        mock_build.assert_not_called()
        assert app._lc_tools == {}
        assert app._runtime._tools == {}

    def test_register_tool_definition_rejects_duplicate_mcp_tool(self):
        """MCP tool registration should fail fast."""
        app = App(app_name="Test Agent")

        def existing_tool() -> str:
            return "ok"

        app._register_tool_definition(
            name="github__search_issues",
            func=existing_tool,
            description="Existing tool",
            args_schema={},
            is_local=True,
            provider=None,
            scopes=[],
            network=[],
            timeout_seconds=30,
            redact_fields=[],
            langchain_tool=MagicMock(),
        )

        with pytest.raises(MCPConfigError, match="already registered"):
            app._register_tool_definition(
                name="github__search_issues",
                func=existing_tool,
                description="MCP tool",
                args_schema={},
                is_local=False,
                provider=None,
                scopes=[],
                network=["api.githubcopilot.com"],
                timeout_seconds=30,
                redact_fields=[],
                source="mcp",
            )

    def test_register_tool_definition_rejects_duplicate_user_tool(self):
        """User tools with duplicate names should fail."""
        app = App(app_name="Test Agent")

        @app.tool()
        def duplicate_tool() -> str:
            """First."""
            return "first"

        def duplicate_tool_again() -> str:
            """Second."""
            return "second"

        duplicate_tool_again.__name__ = "duplicate_tool"
        with pytest.raises(ValueError, match="already registered"):
            app.tool()(duplicate_tool_again)

    def test_register_tool_definition_strips_description(self):
        """Metadata and ToolDefinition descriptions should match."""
        app = App(app_name="Test Agent")

        def spaced_tool() -> str:
            return "ok"

        app._register_tool_definition(
            name="spaced_tool",
            func=spaced_tool,
            description="  Spaced description  ",
            args_schema={},
            is_local=True,
            provider=None,
            scopes=[],
            network=[],
            timeout_seconds=30,
            redact_fields=[],
            langchain_tool=MagicMock(),
        )

        assert app._runtime.get_tool_metadata("spaced_tool")["description"] == (
            "Spaced description"
        )
        assert app.get_tool_definitions()[0].description == "Spaced description"

    def test_memory_property_returns_memory_instance(self):
        """App.memory returns the re-exported facade over the app-bound adapters."""
        app = App(app_name="Test Agent")

        assert isinstance(app.memory, Memory)
        assert isinstance(app.memory._runtime, AppBoundRuntime)
        assert isinstance(app.memory._client, AppBoundCrudClient)

    def test_entrypoint_decorator_stores_builder_function(self):
        """@app.entrypoint decorator stores the builder function."""
        app = App(app_name="Test Agent")

        def build_agent():
            return "test_graph"

        decorated = app.entrypoint(build_agent)

        assert app._builder_fn is build_agent
        assert decorated is build_agent  # Should return original function

    def test_prepare_agent_input_decorator_stores_fn(self):
        """@app.prepare_agent_input stores the hook and returns the original fn."""
        app = App(app_name="Test Agent")

        def prepare(input, ctx):
            return {"messages": []}

        decorated = app.prepare_agent_input(prepare)

        assert app._prepare_input_fn is prepare
        assert decorated is prepare

    def test_get_agent_passes_prepare_input_to_adapter(self):
        """get_agent wires the registered prepare_input hook into the adapter."""
        app = App(app_name="Test Agent")
        app._builder_fn = lambda: MagicMock()

        def prepare(input, ctx):
            return {"messages": []}

        app.prepare_agent_input(prepare)
        agent = app.get_agent()

        assert agent._prepare_input is prepare

    def test_get_agent_without_prepare_input_leaves_hook_none(self):
        """When no hook is registered, the adapter's prepare_input is None."""
        app = App(app_name="Test Agent")
        app._builder_fn = lambda: MagicMock()

        agent = app.get_agent()

        assert agent._prepare_input is None

    def test_resolve_thread_id_decorator_stores_fn(self):
        """@app.resolve_thread_id stores the hook and returns the original fn."""
        app = App(app_name="Test Agent")

        def resolve(ctx):
            return f"{ctx.session_id}__actor"

        decorated = app.resolve_thread_id(resolve)

        assert app._resolve_thread_id_fn is resolve
        assert decorated is resolve

    def test_get_agent_passes_resolve_thread_id_to_adapter(self):
        """get_agent wires the registered resolve_thread_id hook into the adapter."""
        app = App(app_name="Test Agent")
        app._builder_fn = lambda: MagicMock()

        def resolve(ctx):
            return f"{ctx.session_id}__actor"

        app.resolve_thread_id(resolve)
        agent = app.get_agent()

        assert agent._resolve_thread_id is resolve

    def test_get_agent_without_resolve_thread_id_leaves_hook_none(self):
        """When no hook is registered, the adapter's resolve_thread_id is None."""
        app = App(app_name="Test Agent")
        app._builder_fn = lambda: MagicMock()

        agent = app.get_agent()

        assert agent._resolve_thread_id is None

    def test_output_parser_decorator_stores_cls(self):
        """@app.output_parser stores the subclass and returns it unchanged."""
        app = App(app_name="Test Agent")

        @app.output_parser
        class Parser(LangGraphOutputParser):
            async def parse(self, item, ctx):
                return
                yield  # pragma: no cover - unreachable; makes this an async generator

            async def on_stream_error(self, ctx, error):
                return None

        assert app._output_parser_cls is Parser

    def test_output_parser_decorator_rejects_non_parser(self):
        """Registering a non-OutputParser fails at decoration time."""
        app = App(app_name="Test Agent")

        class NotAParser:
            pass

        # Deliberately wrong type: assert the runtime issubclass guard fires.
        with pytest.raises(TypeError):
            app.output_parser(NotAParser)  # pyright: ignore[reportArgumentType]

    def test_get_agent_threads_output_parser_to_adapter(self):
        """get_agent wires the registered parser class into the adapter."""
        app = App(app_name="Test Agent")
        app._builder_fn = lambda: MagicMock()

        @app.output_parser
        class Parser(LangGraphOutputParser):
            async def parse(self, item, ctx):
                return
                yield  # pragma: no cover - unreachable; makes this an async generator

            async def on_stream_error(self, ctx, error):
                return None

        assert app.get_agent()._output_parser is Parser

    def test_get_agent_without_output_parser_leaves_none(self):
        """When no parser is registered, the adapter's output_parser is None."""
        app = App(app_name="Test Agent")
        app._builder_fn = lambda: MagicMock()

        assert app.get_agent()._output_parser is None

    @staticmethod
    def _set_use_custom_parser(app: App, value: bool) -> None:
        """Override the agent.yaml opt-in the runtime loaded at construction."""
        from agent_engine_runner_shared.agent_config import (
            AgentFeatureConfig,
            RuntimeAgentConfig,
        )

        app._runtime._agent_config = RuntimeAgentConfig(
            features=AgentFeatureConfig(use_custom_parser=value)
        )

    def test_get_agent_activates_parser_when_flag_true(self):
        """use_custom_parser=true arms the adapter to run the registered parser."""
        app = App(app_name="Test Agent")
        app._builder_fn = lambda: MagicMock()
        self._set_use_custom_parser(app, True)

        @app.output_parser
        class Parser(LangGraphOutputParser):
            async def parse(self, item, ctx):
                return
                yield  # pragma: no cover - unreachable; makes this an async generator

            async def on_stream_error(self, ctx, error):
                return None

        agent = app.get_agent()
        assert agent._output_parser is Parser
        assert agent._use_custom_parser is True

    def test_get_agent_parser_inert_when_flag_off(self):
        """A registered parser stays threaded but inert when the flag is off."""
        app = App(app_name="Test Agent")
        app._builder_fn = lambda: MagicMock()
        self._set_use_custom_parser(app, False)

        @app.output_parser
        class Parser(LangGraphOutputParser):
            async def parse(self, item, ctx):
                return
                yield  # pragma: no cover - unreachable; makes this an async generator

            async def on_stream_error(self, ctx, error):
                return None

        agent = app.get_agent()
        assert agent._output_parser is Parser
        assert agent._use_custom_parser is False

    def test_get_agent_raises_when_flag_true_without_parser(self):
        """Opting in without a registered parser fails fast at agent build."""
        app = App(app_name="Test Agent")
        app._builder_fn = lambda: MagicMock()
        self._set_use_custom_parser(app, True)

        with pytest.raises(RuntimeError, match="use_custom_parser"):
            app.get_agent()

    def test_langgraph_output_parser_rejects_bare_str_stream_modes(self):
        """A bare-str stream_modes char-splits under list(); reject at definition."""
        with pytest.raises(TypeError):

            class BadModes(LangGraphOutputParser):
                stream_modes = "messages"

                async def parse(self, item, ctx):
                    return
                    yield  # pragma: no cover - unreachable

                async def on_stream_error(self, ctx, error):
                    return None

    def test_tool_decorator_registers_on_runtime(self):
        """@app.tool() calls runtime.register_tool() with raw function and metadata."""
        app = App(app_name="Test Agent")
        app._runtime.register_tool = MagicMock()

        @app.tool(is_local=False, timeout=60)
        def my_tool(query: str) -> str:
            """Search for stuff."""
            return query

        app._runtime.register_tool.assert_called_once()
        call_kwargs = app._runtime.register_tool.call_args
        assert call_kwargs[1]["name"] == "my_tool"
        assert call_kwargs[1]["func"] is my_tool
        assert call_kwargs[1]["metadata"]["is_local"] is False
        assert call_kwargs[1]["metadata"]["timeout_seconds"] == 60

    def test_tool_decorator_creates_lc_tool(self):
        """@app.tool() creates a LangChain tool in App._lc_tools."""
        app = App(app_name="Test Agent")

        @app.tool()
        def my_tool(query: str) -> str:
            """Search for stuff."""
            return query

        assert "my_tool" in app._lc_tools
        assert app._lc_tools["my_tool"].name == "my_tool"

    def test_tool_decorator_captures_tool_definition(self):
        """@app.tool() populates get_tool_definitions()."""
        app = App(app_name="Test Agent")

        @app.tool(is_local=False, timeout=60)
        def my_tool(query: str) -> str:
            """Search for stuff."""
            return query

        defs = app.get_tool_definitions()
        assert len(defs) == 1
        assert defs[0].name == "my_tool"
        assert defs[0].description == "Search for stuff."
        assert defs[0].remote is True
        assert defs[0].timeout_seconds == 60

    def test_tool_decorator_derives_args_schema(self):
        """@app.tool() derives a non-empty args_schema from the signature."""
        app = App(app_name="Test Agent")

        @app.tool()
        def my_tool(query: str, limit: int = 10) -> str:
            """Search for stuff."""
            return query

        schema = app.get_tool_definitions()[0].args_schema
        assert schema.get("type") == "object"
        assert set(schema.get("properties", {})) == {"query", "limit"}
        assert schema["properties"]["query"]["type"] == "string"
        assert schema["properties"]["limit"]["type"] == "integer"
        assert schema.get("required") == ["query"]

    def test_tool_decorator_no_params_registers_object_schema(self):
        """A parameterless tool still registers cleanly with an object schema."""
        app = App(app_name="Test Agent")

        @app.tool()
        def ping() -> str:
            """No args."""
            return "pong"

        schema = app.get_tool_definitions()[0].args_schema
        assert schema.get("type") == "object"
        assert schema.get("properties", {}) == {}

    def test_tool_decorator_schema_derivation_failure_falls_back(self):
        """A schema-derivation error degrades to {} instead of crashing import."""
        from agent_engine_sdk_langgraph import runtime as runtime_module

        class _Boom:
            name = "boom_tool"

            @property
            def args_schema(self):
                raise RuntimeError("cannot build schema")

        assert runtime_module._derive_args_schema(_Boom()) == {}

    def test_tools_returns_lc_tools(self):
        """App.tools() returns LangChain tools from App._lc_tools."""
        app = App(app_name="Test Agent")

        @app.tool()
        def my_tool(query: str) -> str:
            """Search."""
            return query

        result = app.tools()
        assert len(result) == 1
        assert result[0].name == "my_tool"

    @patch("agent_engine_runner_shared.secure_wrapper.create_secure_tool_function")
    def test_get_tools_wraps_in_aer_mode(self, mock_create_secure):
        """get_tools() wraps tools with SecureToolWrapper in AER mode."""
        from agent_engine_runner_shared import RuntimeMode

        app = App(app_name="Test Agent")
        app._runtime.mode = RuntimeMode.AER

        @app.tool(is_local=True)
        def local_tool(x: str) -> str:
            """A local tool."""
            return x

        @app.tool(is_local=False)
        def remote_tool(x: str) -> str:
            """A remote tool."""
            return x

        mock_create_secure.return_value = lambda **kwargs: "wrapped"

        result = app.get_tools()

        assert len(result) == 2
        assert mock_create_secure.call_count == 2
        assert all(tool.handle_tool_error is True for tool in result)

        calls = {call.kwargs["tool_name"] for call in mock_create_secure.call_args_list}
        assert calls == {"local_tool", "remote_tool"}

    @patch("agent_engine_runner_shared.secure_wrapper.create_secure_tool_function")
    def test_get_tools_forwards_redact_fields(self, mock_create_secure):
        from agent_engine_runner_shared import RuntimeMode

        app = App(app_name="Test Agent")
        app._runtime.mode = RuntimeMode.AER

        @app.tool(redact_fields=["card_number"])
        def charge_customer(card_number: str) -> str:
            """Charge a customer."""
            return "ok"

        mock_create_secure.return_value = lambda **kwargs: "wrapped"

        app.get_tools()

        mock_create_secure.assert_called_once()
        assert mock_create_secure.call_args.kwargs["redact_fields"] == ["card_number"]

    @patch("agent_engine_runner_shared.secure_wrapper.create_secure_tool_function")
    def test_get_tools_forwards_the_unknown_outcome_policy(self, mock_create_secure):
        from agent_engine_runner_shared import RuntimeMode

        app = App(app_name="Test Agent")
        app._runtime.mode = RuntimeMode.AER

        @app.tool(on_unknown_outcome="rerun")
        def lookup_policy(policy_id: str) -> str:
            """Look up a policy."""
            return policy_id

        @app.tool()
        def send_email(to: str) -> str:
            """Send an email."""
            return to

        mock_create_secure.return_value = lambda **kwargs: "wrapped"

        app.get_tools()

        declared = {
            call.kwargs["tool_name"]: call.kwargs["on_unknown_outcome"]
            for call in mock_create_secure.call_args_list
        }
        assert declared == {"lookup_policy": "rerun", "send_email": None}

    def test_tool_rejects_an_unknown_outcome_policy_it_does_not_know(self):
        app = App(app_name="Test Agent")

        with pytest.raises(ValueError, match="on_unknown_outcome"):
            app.tool(on_unknown_outcome="retry")  # type: ignore[arg-type]

    def test_get_tools_injects_tool_call_id_to_oe(self):
        """A ToolCall id reaches SecureToolWrapper.execute_tool as tool_call_id.

        End-to-end through real create_secure_tool_function + LangChain's
        InjectedToolCallId path: ToolNode invokes the wrapped tool with a full
        ToolCall (carrying the LLM id), which the wrapper forwards to OE for the
        execution-log join key. The id must stay out of the
        model-facing schema and out of the tool arguments.
        """
        from agent_engine_runner_shared import RuntimeMode

        app = App(app_name="Test Agent")
        app._runtime.mode = RuntimeMode.AER

        @app.tool(is_local=True)
        def get_weather(city: str) -> str:
            """Get the weather."""
            return f"weather in {city}"

        wrapped = app.get_tools()[0]

        # Injected id is hidden from the model-facing schema; real args remain.
        model_fields = wrapped.tool_call_schema.model_fields
        assert "tool_call_id" not in model_fields
        assert "city" in model_fields

        mock_wrapper = MagicMock()
        mock_wrapper.execute_tool.return_value = "weather in Tokyo"
        tokens = set_execution_context(
            execution_id="exec-123",
            wrapper=mock_wrapper,
            oe_url="http://localhost:8080",
        )
        try:
            wrapped.invoke(
                {
                    "name": "get_weather",
                    "args": {"city": "Tokyo"},
                    "id": "call_xyz",
                    "type": "tool_call",
                }
            )
        finally:
            clear_execution_context(tokens)

        mock_wrapper.execute_tool.assert_called_once()
        call_kwargs = mock_wrapper.execute_tool.call_args.kwargs
        assert call_kwargs["tool_call_id"] == "call_xyz"
        assert call_kwargs["arguments"] == {"city": "Tokyo"}

    def test_get_tools_assigns_durable_tool_result_identity(self):
        """Platform tool results keep stable, step-scoped IDs across replay."""
        from agent_engine_runner_shared import RuntimeMode
        from agent_engine_runner_shared.generated.workflow.v1.common_pb2 import (
            WorkflowIdentity,
        )
        from agent_engine_runner_shared.generated.workflow.v1.runtime_pb2 import (
            AttemptContext,
        )
        from agent_engine_runner_shared.workflow.context import (
            advance_step_ordinal,
            attempt_context_scope,
        )
        from langchain_core.messages import ToolMessage

        app = App(app_name="Test Agent")
        app._runtime.mode = RuntimeMode.AER

        @app.tool(is_local=True, response_format="content_and_artifact")
        def get_sections(ticker: str) -> tuple[str, dict]:
            """Fetch sections."""
            return f"summary {ticker}", {"ticker": ticker}

        wrapped = app.get_tools()[0]
        tool_call = {
            "name": "get_sections",
            "args": {"ticker": "AAPL"},
            "id": "call_1",
            "type": "tool_call",
        }
        mock_wrapper = MagicMock()
        mock_wrapper.execute_tool.return_value = [
            "summary AAPL",
            {"ticker": "AAPL"},
        ]
        tokens = set_execution_context(
            execution_id="exec-1",
            wrapper=mock_wrapper,
            oe_url="http://localhost:8080",
        )
        try:
            with attempt_context_scope(
                AttemptContext(
                    attempt_id="attempt-1",
                    workflow_identity=WorkflowIdentity(execution_id="exec-1"),
                )
            ):
                first = wrapped.invoke(tool_call)
                advance_step_ordinal(1)
                repeated = wrapped.invoke(tool_call)

            with attempt_context_scope(
                AttemptContext(
                    attempt_id="attempt-2",
                    replay_mode=True,
                    workflow_identity=WorkflowIdentity(execution_id="exec-1"),
                )
            ):
                replay = wrapped.invoke(tool_call)
        finally:
            clear_execution_context(tokens)

        assert isinstance(first, ToolMessage)
        assert isinstance(repeated, ToolMessage)
        assert isinstance(replay, ToolMessage)
        assert first.id == "durable-tool-result:exec-1:1:call_1"
        assert replay.id == first.id
        assert repeated.id == "durable-tool-result:exec-1:2:call_1"
        assert first.content == "summary AAPL"
        assert first.artifact == {"ticker": "AAPL"}

    def test_get_tools_scopes_tool_result_identity_to_send_workers(self):
        """Send workers that see one ToolCall ID keep distinct, stable results."""
        from agent_engine_runner_shared import RuntimeMode
        from agent_engine_runner_shared.generated.workflow.v1.common_pb2 import (
            WorkflowIdentity,
        )
        from agent_engine_runner_shared.generated.workflow.v1.runtime_pb2 import (
            AttemptContext,
        )
        from agent_engine_runner_shared.workflow.context import (
            ChildOperationBoundary,
            attempt_context_scope,
            operation_path_resolver_scope,
        )

        app = App(app_name="Test Agent")
        app._runtime.mode = RuntimeMode.AER

        @app.tool(is_local=True, response_format="content_and_artifact")
        def get_sections(ticker: str) -> tuple[str, dict]:
            """Fetch sections."""
            return f"summary {ticker}", {"ticker": ticker}

        wrapped = app.get_tools()[0]
        tool_call = {
            "name": "get_sections",
            "args": {"ticker": "AAPL"},
            "id": "call_1",
            "type": "tool_call",
        }
        mock_wrapper = MagicMock()
        mock_wrapper.execute_tool.return_value = ["summary AAPL", {"ticker": "AAPL"}]
        boundaries: list[ChildOperationBoundary] = []

        def run(attempt_id: str, workers: list[str]) -> dict[str, str | None]:
            ids: dict[str, str | None] = {}
            with attempt_context_scope(
                AttemptContext(
                    attempt_id=attempt_id,
                    workflow_identity=WorkflowIdentity(execution_id="exec-1"),
                )
            ):
                with operation_path_resolver_scope(lambda: boundaries):
                    for worker in workers:
                        boundaries[:] = [
                            ChildOperationBoundary(worker, worker, spawned_task=True)
                        ]
                        ids[worker] = wrapped.invoke(tool_call).id
                    boundaries[:] = []
                    ids["root"] = wrapped.invoke(tool_call).id
            return ids

        tokens = set_execution_context(
            execution_id="exec-1",
            wrapper=mock_wrapper,
            oe_url="http://localhost:8080",
        )
        try:
            first = run("attempt-1", ["worker-0", "worker-1"])
            replay = run("attempt-2", ["worker-1", "worker-0"])
        finally:
            clear_execution_context(tokens)

        assert first["worker-0"] != first["worker-1"]
        assert replay == first
        # Outside a Send worker the ID keeps its recorded form.
        assert first["root"] == "durable-tool-result:exec-1:1:call_1"

    def test_tool_decorator_defaults_response_format_to_content(self):
        """@app.tool() without response_format keeps LangChain's default."""
        app = App(app_name="Test Agent")

        @app.tool()
        def my_tool(query: str) -> str:
            """Search."""
            return query

        assert app._lc_tools["my_tool"].response_format == "content"

    def test_tool_decorator_forwards_response_format(self):
        """@app.tool(response_format=...) forwards to the LangChain tool."""
        app = App(app_name="Test Agent")

        @app.tool(response_format="content_and_artifact")
        def my_tool(query: str) -> tuple[str, dict]:
            """Search."""
            return query, {"raw": query}

        assert app._lc_tools["my_tool"].response_format == "content_and_artifact"

    def test_get_tools_preserves_response_format(self):
        """AER re-wrap keeps response_format so ToolNode splits the tuple."""
        from agent_engine_runner_shared import RuntimeMode

        app = App(app_name="Test Agent")
        app._runtime.mode = RuntimeMode.AER

        @app.tool(is_local=True, response_format="content_and_artifact")
        def my_tool(query: str) -> tuple[str, dict]:
            """Search."""
            return query, {"raw": query}

        assert app.get_tools()[0].response_format == "content_and_artifact"

    def test_get_tools_content_and_artifact_reconstructs_tuple(self):
        """OE returns the tuple as a JSON list; ToolNode still sees content+artifact.

        The OE round trip serializes the tool's (content, artifact) tuple to a
        JSON list. The wrapper coerces it back to a tuple so LangChain splits it
        into ToolMessage.content and ToolMessage.artifact.
        """
        from agent_engine_runner_shared import RuntimeMode

        app = App(app_name="Test Agent")
        app._runtime.mode = RuntimeMode.AER

        @app.tool(is_local=True, response_format="content_and_artifact")
        def get_sections(ticker: str) -> tuple[str, dict]:
            """Fetch sections."""
            return f"summary {ticker}", {"ticker": ticker}

        wrapped = app.get_tools()[0]

        mock_wrapper = MagicMock()
        # OE serializes the tuple to a JSON list on the way back.
        mock_wrapper.execute_tool.return_value = ["summary AAPL", {"ticker": "AAPL"}]
        tokens = set_execution_context(
            execution_id="exec-1",
            wrapper=mock_wrapper,
            oe_url="http://localhost:8080",
        )
        try:
            message = wrapped.invoke(
                {
                    "name": "get_sections",
                    "args": {"ticker": "AAPL"},
                    "id": "call_1",
                    "type": "tool_call",
                }
            )
        finally:
            clear_execution_context(tokens)

        assert message.content == "summary AAPL"
        assert message.artifact == {"ticker": "AAPL"}
        assert message.id is None

    def test_get_tools_content_and_artifact_non_pair_does_not_crash(self):
        """An HITL resume returns a bare string, not a (content, artifact) pair.

        A content_and_artifact tool whose result is not a 2-element sequence (the
        HITL resume path returns the human-decision JSON string) must still yield a
        ToolMessage rather than the ValueError ToolNode raises on a non-tuple —
        which handle_tool_error does not catch.
        """
        from agent_engine_runner_shared import RuntimeMode

        app = App(app_name="Test Agent")
        app._runtime.mode = RuntimeMode.AER

        @app.tool(is_local=True, response_format="content_and_artifact")
        def approve(amount: int) -> tuple[str, dict]:
            """Approve an amount."""
            return "approved", {"amount": amount}

        wrapped = app.get_tools()[0]

        mock_wrapper = MagicMock()
        # HITL resume: execute_tool returns the human-decision JSON string.
        mock_wrapper.execute_tool.return_value = '{"approved": true}'
        tokens = set_execution_context(
            execution_id="exec-1",
            wrapper=mock_wrapper,
            oe_url="http://localhost:8080",
        )
        try:
            message = wrapped.invoke(
                {
                    "name": "approve",
                    "args": {"amount": 100},
                    "id": "call_1",
                    "type": "tool_call",
                }
            )
        finally:
            clear_execution_context(tokens)

        assert message.status != "error"
        assert message.content == '{"approved": true}'
        assert message.artifact is None

    def test_get_tools_injects_tool_call_id_for_dict_schema_mcp_tool(self):
        """MCP tools register a raw JSON-schema dict args_schema; the id must still
        be injected and forwarded for them (LangChain skips injection on dict
        schemas, so the wrapper must wrap them in a model first).
        """
        from agent_engine_runner_shared import RuntimeMode
        from langchain_core.tools import StructuredTool

        app = App(app_name="Test Agent")
        app._runtime.mode = RuntimeMode.AER

        # Mirror _register_mcp_tool: a StructuredTool whose args_schema is a raw
        # JSON-schema dict rather than a pydantic model.
        app._lc_tools["mcp_tool"] = StructuredTool.from_function(
            func=lambda **kwargs: "raw",
            name="mcp_tool",
            description="An MCP tool.",
            args_schema={
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        )

        wrapped = app.get_tools()[0]
        # Injected id is hidden from the model-facing schema.
        assert "tool_call_id" not in wrapped.tool_call_schema.model_fields

        mock_wrapper = MagicMock()
        mock_wrapper.execute_tool.return_value = "ok"
        tokens = set_execution_context(
            execution_id="exec-123",
            wrapper=mock_wrapper,
            oe_url="http://localhost:8080",
        )
        try:
            wrapped.invoke(
                {
                    "name": "mcp_tool",
                    "args": {"city": "Tokyo"},
                    "id": "call_mcp1",
                    "type": "tool_call",
                }
            )
        finally:
            clear_execution_context(tokens)

        mock_wrapper.execute_tool.assert_called_once()
        call_kwargs = mock_wrapper.execute_tool.call_args.kwargs
        assert call_kwargs["tool_call_id"] == "call_mcp1"
        assert call_kwargs["arguments"] == {"city": "Tokyo"}

    def test_checkpointer_wraps_mongodb_saver_in_aer_mode(self):
        """App.checkpointer() returns a PlatformCheckpointer over the Mongo saver."""
        from agent_engine_runner_shared import RuntimeMode

        from agent_engine_sdk_langgraph.platform_checkpointer import (
            PlatformCheckpointer,
        )

        app = App(app_name="Test Agent")
        mock_runtime = MagicMock()
        mock_runtime.mode = RuntimeMode.AER
        mock_runtime.mongodb_uri = "mongodb://localhost:27017"
        app._runtime = mock_runtime

        mock_saver = MagicMock()
        with (
            patch("pymongo.MongoClient", return_value=MagicMock()),
            patch(
                "langgraph.checkpoint.mongodb.MongoDBSaver",
                return_value=mock_saver,
            ),
        ):
            result = app.checkpointer()

        assert isinstance(result, PlatformCheckpointer)
        assert result.native is mock_saver

    def test_checkpointer_uses_per_project_scoped_db(self):
        """checkpointer() resolves the per-project store DB for MongoDBSaver."""
        import os

        from agent_engine_runner_shared import RuntimeMode, db_config

        app = App(app_name="Test Agent")
        mock_runtime = MagicMock()
        mock_runtime.mode = RuntimeMode.AER
        mock_runtime.mongodb_uri = "mongodb://localhost:27017"
        app._runtime = mock_runtime

        fake_client = MagicMock()
        fake_client.list_database_names.return_value = ["mdb_agentic_store_proj1"]
        captured = {}

        def _capture_saver(client, db_name, **_kwargs):  # noqa: ANN001
            captured["db_name"] = db_name
            return MagicMock()

        prev = os.environ.get("PROJECT_ID")
        prev_ckpt = os.environ.get("CHECKPOINT_DB_NAME")
        os.environ["PROJECT_ID"] = "proj1"
        os.environ.pop("CHECKPOINT_DB_NAME", None)
        db_config.reset_store_db_cache()
        try:
            with (
                patch("pymongo.MongoClient", return_value=fake_client),
                patch(
                    "langgraph.checkpoint.mongodb.MongoDBSaver",
                    side_effect=_capture_saver,
                ),
            ):
                app.checkpointer()
        finally:
            db_config.reset_store_db_cache()
            if prev is None:
                os.environ.pop("PROJECT_ID", None)
            else:
                os.environ["PROJECT_ID"] = prev
            if prev_ckpt is None:
                os.environ.pop("CHECKPOINT_DB_NAME", None)
            else:
                os.environ["CHECKPOINT_DB_NAME"] = prev_ckpt

        assert captured["db_name"] == "mdb_agentic_store_proj1"

    def test_checkpointer_uses_exact_checkpoint_db_name_override(self):
        """CHECKPOINT_DB_NAME is used verbatim with no project scoping."""
        import os

        from agent_engine_runner_shared import RuntimeMode, db_config

        app = App(app_name="Test Agent")
        mock_runtime = MagicMock()
        mock_runtime.mode = RuntimeMode.AER
        mock_runtime.mongodb_uri = "mongodb://localhost:27017"
        app._runtime = mock_runtime

        fake_client = MagicMock()
        captured = {}

        def _capture_saver(client, db_name, **_kwargs):  # noqa: ANN001
            captured["db_name"] = db_name
            return MagicMock()

        prev_project = os.environ.get("PROJECT_ID")
        prev_ckpt = os.environ.get("CHECKPOINT_DB_NAME")
        prev_store = os.environ.get("MDB_AGENTIC_STORE_DB")
        os.environ["PROJECT_ID"] = "proj1"
        os.environ["CHECKPOINT_DB_NAME"] = "external_checkpoints_agent"
        os.environ.pop("MDB_AGENTIC_STORE_DB", None)
        db_config.reset_store_db_cache()
        try:
            with (
                patch("pymongo.MongoClient", return_value=fake_client),
                patch(
                    "langgraph.checkpoint.mongodb.MongoDBSaver",
                    side_effect=_capture_saver,
                ),
            ):
                app.checkpointer()
        finally:
            db_config.reset_store_db_cache()
            if prev_project is None:
                os.environ.pop("PROJECT_ID", None)
            else:
                os.environ["PROJECT_ID"] = prev_project
            if prev_ckpt is None:
                os.environ.pop("CHECKPOINT_DB_NAME", None)
            else:
                os.environ["CHECKPOINT_DB_NAME"] = prev_ckpt
            if prev_store is None:
                os.environ.pop("MDB_AGENTIC_STORE_DB", None)
            else:
                os.environ["MDB_AGENTIC_STORE_DB"] = prev_store

        assert captured["db_name"] == "external_checkpoints_agent"
        fake_client.list_database_names.assert_not_called()

    # ------------------------------------------------------------------
    # App.run() — LangGraphQueryPlugin registration
    #
    # The registration block is the integration point that makes
    # /query/sessions* work in production. We exercise the three branches:
    # happy registration, checkpointer() raises (swallow + warning), and
    # non-AER mode (registration entirely skipped).
    # ------------------------------------------------------------------

    def test_run_registers_query_plugin_in_aer_mode_when_checkpointer_available(self):
        """AER mode + working checkpointer → LangGraphQueryPlugin registered."""
        from agent_engine_runner_shared import RuntimeMode

        from agent_engine_sdk_langgraph.query import LangGraphQueryPlugin

        app = App(app_name="Test Agent")
        app._builder_fn = lambda: MagicMock()  # bypass the no-entrypoint guard

        mock_runtime = MagicMock()
        mock_runtime.mode = RuntimeMode.AER
        app._runtime = mock_runtime

        mock_saver = MagicMock()
        with (
            patch.object(App, "_register_hooks"),
            patch("agent_engine_runner_shared.tracing.setup._run_instrumentor"),
            patch.object(App, "checkpointer", return_value=mock_saver),
        ):
            app.run()

        mock_runtime.register_query_plugin.assert_called_once()
        registered_plugin = mock_runtime.register_query_plugin.call_args[0][0]
        assert isinstance(registered_plugin, LangGraphQueryPlugin)
        mock_runtime.register_and_run.assert_called_once()

    def test_run_skips_query_plugin_when_checkpointer_returns_none(self):
        """No checkpointer (e.g. MONGODB_URI unset) → registration skipped,
        /query/sessions* will return 501."""
        from agent_engine_runner_shared import RuntimeMode

        app = App(app_name="Test Agent")
        app._builder_fn = lambda: MagicMock()

        mock_runtime = MagicMock()
        mock_runtime.mode = RuntimeMode.AER
        app._runtime = mock_runtime

        with (
            patch.object(App, "_register_hooks"),
            patch("agent_engine_runner_shared.tracing.setup._run_instrumentor"),
            patch.object(App, "checkpointer", return_value=None),
        ):
            app.run()

        mock_runtime.register_query_plugin.assert_not_called()
        mock_runtime.register_and_run.assert_called_once()

    def test_run_skips_query_plugin_for_durable_checkpointer_without_native_saver(self):
        from agent_engine_runner_shared import RuntimeMode

        from agent_engine_sdk_langgraph.platform_checkpointer import (
            PlatformCheckpointer,
        )

        app = App(app_name="Test Agent")
        app._builder_fn = lambda: MagicMock()
        mock_runtime = MagicMock()
        mock_runtime.mode = RuntimeMode.AER
        app._runtime = mock_runtime
        with (
            patch.object(App, "_register_hooks"),
            patch("agent_engine_runner_shared.tracing.setup._run_instrumentor"),
            patch.object(
                App, "checkpointer", return_value=PlatformCheckpointer(native=None)
            ),
        ):
            app.run()

        mock_runtime.register_query_plugin.assert_not_called()
        mock_runtime.register_and_run.assert_called_once()

    def test_run_swallows_checkpointer_construction_failure(self):
        """Checkpointer construction raising (bad URI, auth, etc.) must not
        take down App.run() — the rest of the AER still starts; query
        routes degrade to 501."""
        from agent_engine_runner_shared import RuntimeMode

        app = App(app_name="Test Agent")
        app._builder_fn = lambda: MagicMock()

        mock_runtime = MagicMock()
        mock_runtime.mode = RuntimeMode.AER
        app._runtime = mock_runtime

        with (
            patch.object(App, "_register_hooks"),
            patch("agent_engine_runner_shared.tracing.setup._run_instrumentor"),
            patch.object(
                App,
                "checkpointer",
                side_effect=RuntimeError("bad MONGODB_URI"),
            ),
        ):
            app.run()  # must not raise

        mock_runtime.register_query_plugin.assert_not_called()
        mock_runtime.register_and_run.assert_called_once()

    def test_run_skips_query_plugin_registration_outside_aer_mode(self):
        """In TOOL or memory-server mode the plugin is irrelevant; the
        registration block must not call checkpointer() at all."""
        from agent_engine_runner_shared import RuntimeMode

        app = App(app_name="Test Agent")
        app._builder_fn = lambda: MagicMock()

        mock_runtime = MagicMock()
        mock_runtime.mode = RuntimeMode.TOOL
        app._runtime = mock_runtime

        with (
            patch.object(App, "_register_hooks"),
            patch("agent_engine_runner_shared.tracing.setup._run_instrumentor"),
            patch.object(App, "checkpointer") as mock_checkpointer,
        ):
            app.run()

        mock_checkpointer.assert_not_called()
        mock_runtime.register_query_plugin.assert_not_called()
        mock_runtime.register_and_run.assert_called_once()

    def test_get_tool_schemas_returns_lc_tools(self):
        """App.get_tool_schemas() returns original LangChain tools."""
        app = App(app_name="Test Agent")

        @app.tool()
        def my_tool(query: str) -> str:
            """Search."""
            return query

        result = app.get_tool_schemas()
        assert len(result) == 1
        assert result[0].name == "my_tool"

    def test_validate_llm_response_returns_response_unchanged(self):
        """Returns response unchanged when response has no string content."""
        app = App(app_name="Test Agent")
        mock_response = MagicMock()

        result = app.validate_llm_response(mock_response)

        assert result is mock_response

    def test_validate_llm_response_passthrough_when_no_content(self):
        """Returns response unchanged when response has no string content."""
        app = App(app_name="Test Agent")
        mock_response = MagicMock(spec=[])  # no content attr

        result = app.validate_llm_response(mock_response)

        assert result is mock_response

    def test_validate_llm_response_passthrough_when_has_tool_calls(self):
        """Returns response unchanged when response has tool_calls."""
        app = App(app_name="Test Agent")
        mock_response = MagicMock()
        mock_response.content = "Some content"
        mock_response.tool_calls = [{"name": "my_tool", "args": {}}]

        result = app.validate_llm_response(mock_response)

        assert result is mock_response

    def test_validate_llm_response_returns_unchanged_when_content_same(self):
        """Returns original response when validate_output makes no changes."""
        app = App(app_name="Test Agent")
        app._runtime.validate_output = MagicMock(return_value="Hello world")
        mock_response = MagicMock()
        mock_response.content = "Hello world"
        mock_response.tool_calls = []

        result = app.validate_llm_response(mock_response)

        assert result is mock_response

    def test_validate_llm_response_returns_new_message_when_modified(self):
        """Returns new AIMessage when validate_output modifies content."""
        app = App(app_name="Test Agent")
        app._runtime.validate_output = MagicMock(return_value="[REDACTED]")
        mock_response = MagicMock()
        mock_response.content = "sensitive data"
        mock_response.tool_calls = []
        mock_response.response_metadata = {"model": "test"}

        result = app.validate_llm_response(mock_response)

        assert result is not mock_response
        assert result.content == "[REDACTED]"

    def test_validate_output_delegates_to_runtime(self):
        """App.validate_output() delegates to TenantRuntime."""
        app = App(app_name="Test Agent")
        app._runtime.validate_output = MagicMock(return_value="validated_text")

        result = app.validate_output("test text")

        app._runtime.validate_output.assert_called_once_with("test text")
        assert result == "validated_text"

    def test_get_current_user_id_delegates_to_runtime(self):
        """App.get_current_user_id() delegates to TenantRuntime."""
        app = App(app_name="Test Agent")
        app._runtime.get_current_user_id = MagicMock(return_value="user_123")

        result = app.get_current_user_id()

        app._runtime.get_current_user_id.assert_called_once()
        assert result == "user_123"


class TestAppCheckpointer:
    """Tests for App.checkpointer() branches."""

    def test_get_agent_registers_workflow_adapter_only_for_platform_checkpointer(
        self, monkeypatch
    ):
        """Durable eligibility follows the materialized graph's checkpointer."""
        import agent_engine_runner_shared.hooks as hooks

        from agent_engine_sdk_langgraph.platform_checkpointer import (
            PlatformCheckpointer,
        )
        from agent_engine_sdk_langgraph.deep_agent_checkpointer import (
            checkpointer_for_deep_agent,
        )
        from agent_engine_sdk_langgraph.durable_subgraphs import (
            DurableSubgraphResolver,
        )

        # Platform-checkpointed graph: registers the adapter.
        monkeypatch.setattr(hooks, "_workflow_adapter", None)
        app = App(app_name="Durable Agent")
        graph = MagicMock()
        graph.checkpointer = PlatformCheckpointer(native=None)
        app._builder_fn = lambda: graph
        agent = app.get_agent()
        assert hooks.get_workflow_adapter() is not None
        # Every durable graph binds the resolver so Send tasks get their own
        # operation-path segment.
        assert isinstance(agent._durable_subgraphs, DurableSubgraphResolver)

        # A Deep Agent graph without compiled children keeps its root paths.
        deep_app = App(app_name="Deep Agent")
        deep_graph = MagicMock()
        deep_graph.checkpointer = checkpointer_for_deep_agent(
            PlatformCheckpointer(native=None)
        )
        deep_app._builder_fn = lambda: deep_graph
        assert deep_app.get_agent()._durable_subgraphs is None

        # Custom-saver graph: stays native (no registration) — and clears a
        # previously registered adapter so eligibility follows the latest
        # materialized graph.
        app2 = App(app_name="Custom Saver Agent")
        graph2 = MagicMock()
        graph2.checkpointer = MagicMock()  # arbitrary BaseCheckpointSaver
        app2._builder_fn = lambda: graph2
        agent2 = app2.get_agent()
        assert hooks.get_workflow_adapter() is None
        assert agent2._durable_subgraphs is None

    def test_checkpointer_returns_none_when_aer_mode_but_no_uri(self):
        """Without a Mongo URI agents keep compiling a stateless graph."""
        from agent_engine_runner_shared import RuntimeMode

        app = App(app_name="Test Agent")
        mock_runtime = MagicMock()
        mock_runtime.mode = RuntimeMode.AER
        mock_runtime.mongodb_uri = None
        app._runtime = mock_runtime

        assert app.checkpointer() is None

    def test_durable_checkpointer_needs_no_mongodb_uri(self):
        from agent_engine_runner_shared import RuntimeMode
        from agent_engine_runner_shared.agent_config import (
            AgentFeatureConfig,
            RuntimeAgentConfig,
        )

        from agent_engine_sdk_langgraph.platform_checkpointer import (
            PlatformCheckpointer,
        )

        app = App(app_name="Test Agent")
        mock_runtime = MagicMock()
        mock_runtime.mode = RuntimeMode.AER
        mock_runtime.mongodb_uri = None
        mock_runtime.agent_config = RuntimeAgentConfig(
            features=AgentFeatureConfig(durable_workflow=True)
        )
        app._runtime = mock_runtime

        saver = app.checkpointer()
        assert isinstance(saver, PlatformCheckpointer)
        assert saver.native is None
        assert app.checkpointer() is saver

    def test_checkpointer_returns_none_outside_aer_mode(self):
        """App.checkpointer() returns None and logs a warning in non-AER modes."""
        from agent_engine_runner_shared import RuntimeMode

        for mode in [RuntimeMode.TOOL]:
            app = App(app_name="Test Agent")
            mock_runtime = MagicMock()
            mock_runtime.mode = mode
            app._runtime = mock_runtime

            result = app.checkpointer()

            assert result is None

    def test_checkpointer_is_cached_on_second_call(self):
        """App.checkpointer() returns the same object on subsequent calls."""
        from agent_engine_runner_shared import RuntimeMode

        app = App(app_name="Test Agent")
        mock_runtime = MagicMock()
        mock_runtime.mode = RuntimeMode.AER
        mock_runtime.mongodb_uri = "mongodb://localhost:27017"
        app._runtime = mock_runtime

        mock_saver = MagicMock()
        with (
            patch("pymongo.MongoClient", return_value=MagicMock()),
            patch("langgraph.checkpoint.mongodb.MongoDBSaver", return_value=mock_saver),
        ):
            first = app.checkpointer()
            second = app.checkpointer()

        assert first is second

    def test_checkpointer_uses_env_configured_mongo_timeouts(self, monkeypatch):
        """MongoDB checkpointer timeouts are operator-tunable in seconds."""
        from agent_engine_runner_shared import RuntimeMode

        monkeypatch.setenv("CHECKPOINTER_SERVER_SELECTION_TIMEOUT", "2.5")
        monkeypatch.setenv("CHECKPOINTER_CONNECT_TIMEOUT", "3")
        monkeypatch.setenv("CHECKPOINTER_SOCKET_TIMEOUT", "4.25")

        app = App(app_name="Test Agent")
        mock_runtime = MagicMock()
        mock_runtime.mode = RuntimeMode.AER
        mock_runtime.mongodb_uri = "mongodb://localhost:27017"
        app._runtime = mock_runtime

        mock_saver = MagicMock()
        with (
            patch("pymongo.MongoClient", return_value=MagicMock()) as mock_client,
            patch("langgraph.checkpoint.mongodb.MongoDBSaver", return_value=mock_saver),
        ):
            result = app.checkpointer()

        assert result is not None
        assert result.native is mock_saver
        mock_client.assert_called_once_with(
            "mongodb://localhost:27017",
            serverSelectionTimeoutMS=2500,
            connectTimeoutMS=3000,
            socketTimeoutMS=4250,
            appname="Agent Engine",
        )

    def test_close_releases_mongo_client(self):
        """App.close() calls close() on the cached MongoClient."""
        from agent_engine_runner_shared import RuntimeMode

        app = App(app_name="Test Agent")
        mock_runtime = MagicMock()
        mock_runtime.mode = RuntimeMode.AER
        mock_runtime.mongodb_uri = "mongodb://localhost:27017"
        app._runtime = mock_runtime

        mock_client = MagicMock()
        with (
            patch("pymongo.MongoClient", return_value=mock_client),
            patch(
                "langgraph.checkpoint.mongodb.MongoDBSaver", return_value=MagicMock()
            ),
        ):
            app.checkpointer()

        app.close()

        mock_client.close.assert_called_once()
        assert app._mongo_client is None
        assert app._checkpointer is None

    def test_checkpointer_closes_client_when_saver_construction_fails(self):
        """If MongoDBSaver(...) raises, the freshly-opened MongoClient must be
        closed before the exception propagates — otherwise every failed
        init would leak a pool connection. The runtime.py try/except/raise
        is there specifically to prevent that leak; keep a test locked on
        it so regressions don't slip past review.
        """
        from agent_engine_runner_shared import RuntimeMode

        app = App(app_name="Test Agent")
        mock_runtime = MagicMock()
        mock_runtime.mode = RuntimeMode.AER
        mock_runtime.mongodb_uri = "mongodb://localhost:27017"
        app._runtime = mock_runtime

        mock_client = MagicMock()
        with (
            patch("pymongo.MongoClient", return_value=mock_client),
            patch(
                "langgraph.checkpoint.mongodb.MongoDBSaver",
                side_effect=RuntimeError("boom"),
            ),
        ):
            with pytest.raises(RuntimeError, match="boom"):
                app.checkpointer()

        mock_client.close.assert_called_once()
        # The freshly-opened client must NOT be cached on the App when
        # construction failed — otherwise the next call would return None
        # for the checkpointer but hold a dead client reference.
        assert app._mongo_client is None
        assert app._checkpointer is None


class TestAppSuspend:
    """Tests for App.suspend()."""

    def test_suspend_returns_json_string(self):
        """App.suspend() returns a JSON string from SuspendPayload."""
        app = App(app_name="Test Agent")

        mock_payload = MagicMock()
        mock_payload.to_json.return_value = '{"suspend_reason": "needs_approval"}'

        with patch(
            "agent_engine_sdk_langgraph.runtime.SuspendPayload",
            return_value=mock_payload,
        ) as mock_cls:
            result = app.suspend(
                reason="needs_approval", context={"ticket": "TICKET-123"}
            )

        mock_cls.assert_called_once_with(
            suspend_reason="needs_approval",
            suspend_context={"ticket": "TICKET-123"},
        )
        mock_payload.to_json.assert_called_once()
        assert result == '{"suspend_reason": "needs_approval"}'

    def test_durable_tool_wait_is_rejected_with_native_interrupt_guidance(self):
        from agent_engine_runner_shared import ToolExecutionError

        from agent_engine_sdk_langgraph.runtime import _suspend_durable_activity

        with pytest.raises(ToolExecutionError) as raised:
            _suspend_durable_activity(
                {
                    "suspend_reason": "awaiting_human_review",
                    "suspend_context": {
                        "allowed_decisions": ["approve", "reject"],
                        "claim_id": "claim-1",
                    },
                }
            )

        assert "app.suspend()" in raised.value.error
        assert "langgraph.types.interrupt()" in raised.value.error

    def test_native_suspend_is_available_in_a_durable_attempt(self):
        from agent_engine_runner_shared.generated.workflow.v1.runtime_pb2 import (
            AttemptContext,
        )
        from agent_engine_runner_shared.workflow import attempt_context_scope

        from agent_engine_sdk_langgraph.runtime import _suspend

        payload = {
            "suspend_reason": "guardrail_require_review",
            "suspend_context": {},
        }
        with attempt_context_scope(AttemptContext(attempt_id="attempt-1")):
            with patch(
                "langgraph.types.interrupt", return_value="approved"
            ) as interrupt:
                assert _suspend(payload) == "approved"

        interrupt.assert_called_once_with(payload)

    @pytest.mark.anyio
    async def test_durable_tool_wait_rejection_survives_the_default_tool_node(self):
        from agent_engine_runner_shared import ToolExecutionError
        from langchain_core.messages import AIMessage
        from langchain_core.tools import tool
        from langgraph.prebuilt import ToolNode
        from langgraph.prebuilt.tool_node import ToolRuntime

        from agent_engine_sdk_langgraph.runtime import _suspend_durable_activity

        @tool
        async def wait_for_review() -> str:
            """Wait for human review."""
            _suspend_durable_activity(
                {
                    "suspend_reason": "awaiting_human_review",
                    "suspend_context": {},
                }
            )
            return "unreachable"

        # The default ToolNode handler only converts ToolInvocationError;
        # every other exception, including this ToolExecutionError, is
        # re-raised, so the turn fails with the guidance instead of a
        # synthetic tool message. A pinned langgraph bump that changes that
        # default must revisit this test.
        node = ToolNode([wait_for_review])
        call: ToolCall = {
            "name": "wait_for_review",
            "args": {},
            "id": "call-1",
            "type": "tool_call",
        }
        runtime = ToolRuntime(
            state={"messages": [AIMessage(content="", tool_calls=[call])]},
            context=None,
            config={},
            stream_writer=lambda _: None,
            tool_call_id="call-1",
            store=None,
        )

        with pytest.raises(ToolExecutionError) as raised:
            await node._arun_one(call, "dict", runtime)

        assert "app.suspend()" in raised.value.error
        assert "langgraph.types.interrupt()" in raised.value.error


class TestAppLlm:
    """Tests for App.llm()."""

    @pytest.fixture(autouse=True)
    def _reset_hooks(self):
        from agent_engine_runner_shared.hooks import entrypoint_scope, reset_hooks

        reset_hooks()
        # app.llm() is only callable inside the entrypoint's dynamic extent;
        # these tests call App.llm() directly (not via get_agent()).
        with entrypoint_scope():
            yield
        reset_hooks()

    def test_llm_wraps_with_secure_wrapped_llm(self):
        """App.llm() returns a SecureWrappedLLM wrapping the provided model."""
        from agent_engine_runner_shared import RuntimeMode

        app = App(app_name="Test Agent")
        app._runtime.mode = RuntimeMode.AER
        mock_llm = MagicMock()
        mock_wrapper_fn = MagicMock()
        mock_secure_llm = MagicMock()

        llm_path = "agent_engine_sdk_langgraph.runtime.SecureWrappedLLM"
        wrapper_path = "agent_engine_sdk_langgraph.runtime.get_current_wrapper"
        with (
            patch(wrapper_path, mock_wrapper_fn),
            patch(llm_path, return_value=mock_secure_llm) as mock_cls,
        ):
            result = app.llm(mock_llm)

        mock_cls.assert_called_once_with(
            llm=mock_llm, get_wrapper=mock_wrapper_fn, llm_id="__default__"
        )
        assert result is mock_secure_llm

    def test_llm_registers_into_named_registry_in_tool_mode(self):
        """In TOOL mode, App.llm() registers under '__default__' and returns it raw."""
        from agent_engine_runner_shared import RuntimeMode
        from agent_engine_runner_shared.hooks import get_named_llm, reset_hooks

        app = App(app_name="Test Agent")
        app._runtime.mode = RuntimeMode.TOOL
        mock_llm = MagicMock()

        try:
            result = app.llm(mock_llm)

            assert result is mock_llm
            assert get_named_llm("__default__") is mock_llm
        finally:
            reset_hooks()


class TestAppGetAgent:
    """Tests for App.get_agent()."""

    @pytest.fixture(autouse=True)
    def _reset_hooks(self):
        from agent_engine_runner_shared.hooks import reset_hooks

        reset_hooks()
        yield
        reset_hooks()

    def test_get_agent_returns_langgraph_base_agent(self):
        """App.get_agent() returns a LangGraphBaseAgent wrapping the built graph."""
        from agent_engine_sdk_langgraph.agent import LangGraphBaseAgent

        app = App(app_name="Test Agent")
        mock_graph = MagicMock()

        @app.entrypoint
        def build_graph():
            return mock_graph

        agent = app.get_agent()

        assert isinstance(agent, LangGraphBaseAgent)
        assert agent._graph is mock_graph

    def test_get_agent_wraps_execution_callbacks(self):
        """App.get_agent() wraps BaseExecutionCallback."""
        from agent_engine_sdk_langgraph.node_logger_adapter import (
            GraphBranchLinkHandler,
            LangGraphCallbackAdapter,
        )

        app = App(app_name="Test Agent")
        mock_graph = MagicMock()

        # Create a mock BaseExecutionCallback (has on_node_start but not on_chain_start)
        execution_callback = MagicMock(
            spec=["on_node_start", "on_node_end", "on_node_error", "on_node_suspend"],
        )

        @app.entrypoint
        def build_graph():
            return mock_graph

        agent = app.get_agent(callbacks=[execution_callback])

        assert len(agent._callbacks) == 2
        assert isinstance(agent._callbacks[0], GraphBranchLinkHandler)
        assert isinstance(agent._callbacks[1], LangGraphCallbackAdapter)

    def test_get_agent_cache_hit_does_not_reset_llm_registry(self):
        """get_agent() caches the built graph, so a second call with the
        same adapter version is a cache hit -- the entrypoint does not
        re-run and the registry keeps the first build's LLM."""
        from agent_engine_runner_shared import RuntimeMode
        from agent_engine_runner_shared.hooks import get_named_llm

        app = App(app_name="Test Agent")
        app._runtime.mode = RuntimeMode.AER
        first_llm = MagicMock(name="first_llm")
        second_llm = MagicMock(name="second_llm")
        llms = iter([first_llm, second_llm])

        @app.entrypoint
        def build_graph():
            app.llm(next(llms), llm_id="primary")
            return MagicMock()

        app.get_agent()
        assert get_named_llm("primary") is first_llm

        app.get_agent()
        assert get_named_llm("primary") is first_llm, (
            "a cache hit must not re-run the entrypoint or reset the registry"
        )

    def test_get_agent_rebuilds_and_resets_llm_registry_on_version_change(self):
        """A runtime/adapter version change invalidates the graph cache, so
        the entrypoint re-runs and can register the same llm_id again."""
        from unittest.mock import patch

        from agent_engine_runner_shared import RuntimeMode
        from agent_engine_runner_shared.hooks import get_named_llm

        app = App(app_name="Test Agent")
        app._runtime.mode = RuntimeMode.AER
        first_llm = MagicMock(name="first_llm")
        second_llm = MagicMock(name="second_llm")
        llms = iter([first_llm, second_llm])

        @app.entrypoint
        def build_graph():
            app.llm(next(llms), llm_id="primary")
            return MagicMock()

        with patch(
            "agent_engine_sdk_langgraph.runtime._adapter_version", return_value="v1"
        ):
            app.get_agent()
        assert get_named_llm("primary") is first_llm

        with patch(
            "agent_engine_sdk_langgraph.runtime._adapter_version", return_value="v2"
        ):
            app.get_agent()
        assert get_named_llm("primary") is second_llm

    def test_get_agent_raises_without_entrypoint(self):
        """App.get_agent() raises RuntimeError if no entrypoint registered."""
        app = App(app_name="Test Agent")

        with pytest.raises(RuntimeError, match="No entrypoint registered"):
            app.get_agent()


class TestAppDeepAgent:
    """Tests for App.deep_agent() checkpointer resolution and feature-flag guard."""

    @pytest.fixture(autouse=True)
    def _reset_hooks(self):
        # deep_agent() registers the orchestrator LLM under "__default__" via
        # self.llm(). The registry is process-global, so reset it around every
        # test — otherwise a second test hits "llm_id already registered".
        from agent_engine_runner_shared.hooks import reset_hooks

        reset_hooks()
        yield
        reset_hooks()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _make_app(self, mode, mongodb_uri="mongodb://localhost:27017"):
        """Return an App wired with a mock runtime in the given mode."""
        app = App(app_name="Test Agent")
        mock_runtime = MagicMock()
        mock_runtime.mode = mode
        mock_runtime.mongodb_uri = mongodb_uri
        mock_runtime.agent_config.path = None
        mock_runtime.agent_config.feature_enabled.return_value = True
        app._runtime = mock_runtime
        return app

    def _deep_agent_patches(self):
        """Return a patch.dict that satisfies deep_agent()'s optional imports."""
        import sys

        mock_deep_agent_mod = MagicMock()
        self._mock_create = MagicMock(return_value=MagicMock())
        mock_deep_agent_mod.create_agent_engine_deep_agent = self._mock_create

        mock_toolpod_mod = MagicMock()
        self._mock_backend_cls = MagicMock(return_value=MagicMock())
        mock_toolpod_mod.AgentEngineToolPodBackend = self._mock_backend_cls

        return patch.dict(
            sys.modules,
            {
                "agent_engine_sdk_langgraph.deep_agent": mock_deep_agent_mod,
                "agent_engine_sdk_langgraph.backends.toolpod": mock_toolpod_mod,
            },
        )

    def _call_deep_agent(self, app, **kwargs):
        """Call app.deep_agent() with all optional dependencies mocked out."""
        from agent_engine_runner_shared.hooks import entrypoint_scope

        mock_llm = MagicMock()
        with (
            self._deep_agent_patches(),
            patch("agent_engine_sdk_langgraph.runtime.SecureWrappedLLM"),
            patch("agent_engine_sdk_langgraph.runtime.get_current_wrapper"),
            # deep_agent() calls self.llm(...) internally, which is only
            # callable inside the entrypoint's dynamic extent.
            entrypoint_scope(),
        ):
            app.deep_agent(mock_llm, backend=MagicMock(), **kwargs)
        return self._mock_create

    # ------------------------------------------------------------------
    # Feature-flag guard
    # ------------------------------------------------------------------

    def test_deep_agent_raises_when_feature_flag_disabled(self):
        """App.deep_agent() raises RuntimeError when deep_agent feature flag is off."""
        from agent_engine_runner_shared import RuntimeMode

        app = App(app_name="Test Agent")
        mock_runtime = MagicMock()
        mock_runtime.mode = RuntimeMode.AER
        mock_runtime.agent_config.feature_enabled.return_value = False
        app._runtime = mock_runtime

        with (
            self._deep_agent_patches(),
            pytest.raises(RuntimeError, match="features.deep_agent: true"),
        ):
            app.deep_agent(MagicMock())

    # ------------------------------------------------------------------
    # Checkpointer sentinel resolution — default (_UNSET)
    # ------------------------------------------------------------------

    def test_deep_agent_uses_checkpointer_in_aer_mode(self):
        """Default checkpointer resolves to app.checkpointer() in AER mode."""
        from agent_engine_runner_shared import RuntimeMode
        from agent_engine_runner_shared.hooks import entrypoint_scope

        app = self._make_app(RuntimeMode.AER)
        mock_saver = MagicMock()

        with (
            self._deep_agent_patches(),
            patch("agent_engine_sdk_langgraph.runtime.SecureWrappedLLM"),
            patch("agent_engine_sdk_langgraph.runtime.get_current_wrapper"),
            patch("pymongo.MongoClient"),
            patch("langgraph.checkpoint.mongodb.MongoDBSaver", return_value=mock_saver),
            entrypoint_scope(),
        ):
            app.deep_agent(MagicMock(), backend=MagicMock())

        from agent_engine_sdk_langgraph.platform_checkpointer import (
            PlatformCheckpointer,
        )

        _, kwargs = self._mock_create.call_args
        assert isinstance(kwargs["checkpointer"], PlatformCheckpointer)
        assert kwargs["checkpointer"].native is mock_saver

    def test_deep_agent_disables_checkpointer_in_tool_mode(self):
        """Default checkpointer resolves to None in TOOL mode (no crash)."""
        from agent_engine_runner_shared import RuntimeMode

        app = self._make_app(RuntimeMode.TOOL)
        mock_create = self._call_deep_agent(app)

        _, kwargs = mock_create.call_args
        assert kwargs["checkpointer"] is None

    def test_deep_agent_passes_agent_config_dir_as_skills_base_dir(self, tmp_path):
        """Relative skill paths resolve from the deployed agent.yaml directory."""
        from agent_engine_runner_shared import RuntimeMode

        app = self._make_app(RuntimeMode.TOOL)
        app._runtime.agent_config.path = tmp_path / "agent.yaml"

        mock_create = self._call_deep_agent(app)

        _, kwargs = mock_create.call_args
        assert kwargs["skills_base_dir"] == tmp_path

    def test_deep_agent_resolves_relative_agent_config_dir(self, monkeypatch, tmp_path):
        """Relative agent.yaml paths still produce absolute skill paths."""
        from agent_engine_runner_shared import RuntimeMode

        monkeypatch.chdir(tmp_path)
        app = self._make_app(RuntimeMode.TOOL)
        app._runtime.agent_config.path = Path("agent.yaml")

        mock_create = self._call_deep_agent(app)

        _, kwargs = mock_create.call_args
        assert kwargs["skills_base_dir"] == tmp_path

    def test_deep_agent_uses_custom_skills_dir_env(self, monkeypatch, tmp_path):
        """AGENTIC_SKILLS_DIR can move skill resolution within the agent root."""
        from agent_engine_runner_shared import RuntimeMode

        skills_root = tmp_path / "src" / "reviewer" / "skills"
        app = self._make_app(RuntimeMode.TOOL)
        app._runtime.agent_config.path = tmp_path / "agent.yaml"
        monkeypatch.setenv("AGENTIC_SKILLS_DIR", "src/reviewer/skills")

        mock_create = self._call_deep_agent(app)

        _, kwargs = mock_create.call_args
        assert kwargs["skills_base_dir"] == skills_root

    def test_deep_agent_rejects_absolute_custom_skills_dir_env(
        self,
        monkeypatch,
    ):
        """AGENTIC_SKILLS_DIR must be relative to the agent source root."""
        from agent_engine_runner_shared import RuntimeMode

        app = self._make_app(RuntimeMode.TOOL)
        monkeypatch.setenv("AGENTIC_SKILLS_DIR", "/app/skills")

        with pytest.raises(ValueError, match="AGENTIC_SKILLS_DIR must be relative"):
            self._call_deep_agent(app)

    def test_deep_agent_rejects_custom_skills_dir_outside_agent_root(
        self,
        monkeypatch,
        tmp_path,
    ):
        """AGENTIC_SKILLS_DIR cannot traverse above the agent source root."""
        from agent_engine_runner_shared import RuntimeMode

        app = self._make_app(RuntimeMode.TOOL)
        app._runtime.agent_config.path = tmp_path / "agent.yaml"
        monkeypatch.setenv("AGENTIC_SKILLS_DIR", "../shared-skills")

        with pytest.raises(ValueError, match="AGENTIC_SKILLS_DIR must stay within"):
            self._call_deep_agent(app)

    def test_deep_agent_warns_when_relative_skills_have_no_base_dir(
        self,
    ):
        """Relative skills need agent.yaml or AGENTIC_SKILLS_DIR for a stable root."""
        from agent_engine_runner_shared import RuntimeMode

        app = self._make_app(RuntimeMode.TOOL)
        app._runtime.agent_config.path = None

        with patch("agent_engine_sdk_langgraph.runtime.logger.warning") as mock_warning:
            mock_create = self._call_deep_agent(
                app,
                skills=["skills/review-skill", "/app/skills/absolute-skill"],
            )

        _, kwargs = mock_create.call_args
        assert kwargs["skills_base_dir"] is None
        mock_warning.assert_any_call(
            "Relative skill paths %s cannot be resolved because agent.yaml "
            "was not found and AGENTIC_SKILLS_DIR is unset",
            ["skills/review-skill"],
        )

    # ------------------------------------------------------------------
    # Checkpointer sentinel resolution — explicit values
    # ------------------------------------------------------------------

    def test_deep_agent_passes_explicit_none_checkpointer(self):
        """Explicit checkpointer=None disables checkpointing even in AER mode."""
        from agent_engine_runner_shared import RuntimeMode

        app = self._make_app(RuntimeMode.AER)
        mock_create = self._call_deep_agent(app, checkpointer=None)

        _, kwargs = mock_create.call_args
        assert kwargs["checkpointer"] is None

    def test_deep_agent_passes_explicit_checkpointer_instance(self):
        """Explicit checkpointer instance is forwarded as-is, regardless of mode."""
        from agent_engine_runner_shared import RuntimeMode
        from agent_engine_runner_shared.hooks import reset_llm_registry

        custom_checkpointer = MagicMock()
        for mode in [RuntimeMode.AER, RuntimeMode.TOOL]:
            # Each iteration builds a fresh deep agent, which registers the
            # orchestrator under "__default__"; clear the process-global
            # registry between builds so the second call doesn't collide.
            reset_llm_registry()
            app = self._make_app(mode)
            mock_create = self._call_deep_agent(app, checkpointer=custom_checkpointer)

            _, kwargs = mock_create.call_args
            assert kwargs["checkpointer"] is custom_checkpointer

    # ------------------------------------------------------------------
    # Named-LLM registry preservation
    # ------------------------------------------------------------------

    def test_deep_agent_preserves_named_subagent_registrations(self):
        """deep_agent() must not clear the named-LLM registry.

        A subagent model built inline as ``app.llm(model, "researcher")`` in
        the ``subagents=[...]`` argument registers before the method body runs
        (Python evaluates arguments first). If deep_agent() reset the registry
        it would wipe that entry and the Tool Pod's /invoke_llm could no longer
        resolve the subagent LLM by id.
        """
        from agent_engine_runner_shared import RuntimeMode
        from agent_engine_runner_shared.hooks import (
            entrypoint_scope,
            get_named_llm,
            register_llm,
        )

        subagent_llm = MagicMock(name="subagent_llm")
        # entrypoint_scope() is framework-internal; user code never calls it.
        # It stands in here for the SDK evaluating @app.entrypoint, during
        # which the inline app.llm(model, "researcher") argument registers.
        with entrypoint_scope():
            register_llm("researcher", subagent_llm)

        app = self._make_app(RuntimeMode.TOOL)
        self._call_deep_agent(app)

        assert get_named_llm("researcher") is subagent_llm


@pytest.mark.anyio
@pytest.mark.parametrize("durable", [True, False], ids=["durable", "native"])
@pytest.mark.parametrize(
    ("recorded", "changed"),
    [("a", "changed"), (1, True), ({1: "x"}, {True: "x"})],
    ids=["value", "1-to-true", "key-1-to-true"],
)
async def test_oauth_task_cache_rejects_changed_call_arguments(
    durable: bool, recorded: object, changed: object
) -> None:
    """A cached framework slot must fail before delivering another call's data or repeating effects.

    Python treats 1 and True as equal, as values and as dict keys, but they are
    different JSON arguments.
    """
    from contextlib import nullcontext
    from typing import TypedDict

    from agent_engine_runner_shared.generated.workflow.v1.common_pb2 import (
        WorkflowIdentity,
    )
    from agent_engine_runner_shared.generated.workflow.v1.runtime_pb2 import (
        AttemptContext,
    )
    from agent_engine_runner_shared.secure_wrapper import ToolExecutionError
    from agent_engine_runner_shared.workflow import attempt_context_scope
    from agent_engine_sdk import RequestContext
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import Command, interrupt

    from agent_engine_sdk_langgraph.runtime import _with_oauth_task

    class State(TypedDict):
        results: dict

    effects = []
    reverse = False

    def resource(**arguments):
        """Observe this task's real dispatch separately from its cached result."""
        effects.append(arguments["case"])
        return {"requested": arguments["case"]}, None

    _, call = _with_oauth_task(resource, tool_name="cache-binding")

    async def node(state):
        """Reproduce changed worker admission into the framework's positional cache."""
        keys = ["a", "b"]
        results = {
            key: await call(
                case=(changed if reverse else recorded) if key == "a" else key,
                tool_call_id=key,
            )
            for key in keys
        }
        interrupt("continue")
        return {"results": results}

    builder = StateGraph(State)
    builder.add_node("tools", node)
    builder.add_edge(START, "tools")
    builder.add_edge("tools", END)
    graph = builder.compile(checkpointer=InMemorySaver())
    config: RunnableConfig = {"configurable": {"thread_id": "cache-binding"}}
    initial_state: State = {"results": {}}
    if not durable:
        config["configurable"]["request_context"] = RequestContext(
            session_id="native-binding"
        )
    attempt = AttemptContext(
        workflow_identity=WorkflowIdentity(execution_id="execution"),
        attempt_id="attempt",
        fencing_token=1,
    )
    with attempt_context_scope(attempt) if durable else nullcontext():
        first = await graph.ainvoke(initial_state, config)
        reverse = True
        with pytest.raises(ToolExecutionError, match="arguments changed"):
            await graph.ainvoke(
                Command(resume={first["__interrupt__"][0].id: True}), config
            )
    assert effects == [recorded, "b"]


@pytest.mark.anyio
async def test_durable_oauth_replays_an_unchanged_dict_subclass_argument() -> None:
    """An unchanged durable call with a dict-subclass argument returns its recorded result after a later wait."""
    from typing import TypedDict

    from agent_engine_runner_shared.generated.workflow.v1.common_pb2 import (
        WorkflowIdentity,
    )
    from agent_engine_runner_shared.generated.workflow.v1.runtime_pb2 import (
        AttemptContext,
    )
    from agent_engine_runner_shared.workflow import attempt_context_scope
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import Command, interrupt

    from agent_engine_sdk_langgraph.runtime import _with_oauth_task

    class Options(dict):
        """A dict subclass, which the attempt scratch reads back as a plain dict."""

    class State(TypedDict):
        result: dict

    effects: list[dict] = []

    def resource(**arguments):
        """Record the provider call and return the options it received."""
        effects.append(dict(arguments["options"]))
        return {"options": dict(arguments["options"])}, None

    _, call = _with_oauth_task(resource, tool_name="subclass-arguments")

    async def node(state):
        """Call the tool, then wait for the application, which replays this node."""
        result, _ = await call(options=Options(limit=1), tool_call_id="call-1")
        interrupt("continue")
        return {"result": result}

    builder = StateGraph(State)
    builder.add_node("tool", node)
    builder.add_edge(START, "tool")
    builder.add_edge("tool", END)
    graph = builder.compile(checkpointer=InMemorySaver())
    config: RunnableConfig = {"configurable": {"thread_id": "durable-subclass"}}
    attempt = AttemptContext(
        workflow_identity=WorkflowIdentity(execution_id="execution"),
        attempt_id="attempt",
        fencing_token=1,
    )
    initial_state: State = {"result": {}}
    with attempt_context_scope(attempt):
        waiting = await graph.ainvoke(initial_state, config)
        result = await graph.ainvoke(
            Command(resume={waiting["__interrupt__"][0].id: True}), config
        )
    assert result["result"] == {"options": {"limit": 1}}
    assert effects == [{"limit": 1}]


@pytest.mark.anyio
async def test_oauth_reordered_cache_replays_sync_owner_off_event_loop() -> None:
    """Reordered cached task slots must replay their OE owner without blocking the event loop."""
    import threading
    from typing import TypedDict

    from agent_engine_runner_shared.generated.workflow.v1.common_pb2 import (
        WorkflowIdentity,
    )
    from agent_engine_runner_shared.generated.workflow.v1.runtime_pb2 import (
        AttemptContext,
    )
    from agent_engine_runner_shared.workflow import attempt_context_scope
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import Command, interrupt

    from agent_engine_sdk_langgraph.runtime import _with_oauth_task

    class State(TypedDict):
        results: dict

    loop_thread = threading.get_ident()
    owner_calls: list[str] = []
    reverse = False

    def replay_owner(**arguments):
        """Observe the synchronous replay boundary independently of framework cache contents."""
        assert threading.get_ident() != loop_thread, "sync replay ran on the event loop"
        owner_calls.append(arguments["case"])
        return {"requested": arguments["case"]}, None

    _, call = _with_oauth_task(replay_owner, tool_name="reordered-replay")

    async def node(state):
        """Reverse admission after the pause so each cached slot belongs to its sibling."""
        keys = ["b", "a"] if reverse else ["a", "b"]
        results = {key: (await call(case=key, tool_call_id=key))[0] for key in keys}
        interrupt("continue")
        return {"results": results}

    builder = StateGraph(State)
    builder.add_node("tools", node)
    builder.add_edge(START, "tools")
    builder.add_edge("tools", END)
    graph = builder.compile(checkpointer=InMemorySaver())
    config: RunnableConfig = {"configurable": {"thread_id": "reordered-replay"}}
    initial_state: State = {"results": {}}
    attempt = AttemptContext(
        workflow_identity=WorkflowIdentity(execution_id="execution"),
        attempt_id="attempt",
        fencing_token=1,
    )
    with attempt_context_scope(attempt):
        first = await graph.ainvoke(initial_state, config)
        reverse = True
        final = await graph.ainvoke(
            Command(resume={first["__interrupt__"][0].id: True}), config
        )

    assert final["results"] == {"a": {"requested": "a"}, "b": {"requested": "b"}}
    assert owner_calls == ["a", "b", "b", "a"]


@pytest.mark.anyio
@pytest.mark.parametrize("synchronous", [False, True], ids=["async", "sync"])
@pytest.mark.parametrize("identified", [False, True], ids=["positional", "call-id"])
async def test_native_oauth_task_rejects_reordered_tool_identity(
    synchronous: bool,
    identified: bool,
) -> None:
    """Reordered named tools cannot repeat effects or exchange results at a saved native slot."""
    from typing import TypedDict

    from agent_engine_runner_shared.secure_wrapper import ToolExecutionError
    from agent_engine_sdk import RequestContext
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import Command, interrupt

    from agent_engine_sdk_langgraph.runtime import _with_oauth_task

    class State(TypedDict):
        results: list

    effects = []
    reverse = False

    def resource(name):
        """Name the independent resource effect, keeping both calls' arguments identical."""

        def execute(**arguments):
            """Observe a real dispatch, outside the framework's cached response."""
            effects.append(name)
            return {"tool": name}, None

        return _with_oauth_task(execute, tool_name=name)

    tools = [resource("github"), resource("calendar")]

    async def node(state):
        """Reverse admission only after both named resource tasks are checkpointed."""
        results = []
        ordered = reversed(tools) if reverse else tools
        for index, (sync, asynchronous) in enumerate(ordered):
            arguments: dict[str, int | str] = {"value": 1}
            if identified:
                arguments["tool_call_id"] = f"call-{index}"
            results.append(await asynchronous(**arguments))
        interrupt("continue")
        return {"results": results}

    def sync_node(state):
        """Exercise the same admission order through a synchronous graph worker."""
        ordered = reversed(tools) if reverse else tools
        results = [
            sync(value=1, **({"tool_call_id": f"call-{index}"} if identified else {}))
            for index, (sync, _) in enumerate(ordered)
        ]
        interrupt("continue")
        return {"results": results}

    builder = StateGraph(State)
    builder.add_node("tools", sync_node if synchronous else node)
    builder.add_edge(START, "tools")
    builder.add_edge("tools", END)
    graph = builder.compile(checkpointer=InMemorySaver())
    config: RunnableConfig = {
        "configurable": {
            "thread_id": "native-order",
            "request_context": RequestContext(session_id="native-order"),
        }
    }
    initial_state: State = {"results": []}
    first = await graph.ainvoke(initial_state, config)
    reverse = True
    with pytest.raises(ToolExecutionError, match="identity changed"):
        await graph.ainvoke(
            Command(resume={first["__interrupt__"][0].id: True}), config
        )
    assert effects == ["github", "calendar"]


@pytest.mark.anyio
@pytest.mark.parametrize(
    "changed_arguments", [False, True], ids=["identity", "arguments"]
)
async def test_native_oauth_reorder_binds_an_interrupted_slot_before_dispatch(
    changed_arguments: bool,
) -> None:
    """An unfinished consent slot cannot redispatch its completed sibling after reordered admission."""
    import asyncio
    import threading
    from typing import TypedDict

    from agent_engine_runner_shared.secure_wrapper import ToolExecutionError
    from agent_engine_sdk import RequestContext
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import Command, interrupt

    from agent_engine_sdk_langgraph.runtime import _with_oauth_task

    class State(TypedDict):
        results: list

    effects = []
    reverse = False
    ready_done = threading.Event()

    def ready_resource(**arguments):
        """Observe the sibling effect that already completed before consent."""
        effects.append("ready")
        return {"tool": "ready"}, None

    def pending_resource(**arguments):
        """Keep this task unfinished at the existing native consent boundary."""
        # Pause only after the sibling's child checkpoint has completed, so the
        # first turn always records one finished and one unfinished slot.
        assert ready_done.wait(timeout=5)
        interrupt("consent")
        effects.append("pending")
        return {"tool": "pending"}, None

    _, ready_call = _with_oauth_task(ready_resource, tool_name="ready")
    _, pending = _with_oauth_task(pending_resource, tool_name="pending")

    async def ready(**arguments):
        """Signal the pending sibling once this call's child checkpoint has returned."""
        try:
            return await ready_call(**arguments)
        finally:
            ready_done.set()

    async def node(state):
        """Admit both siblings, then swap the unfinished and completed native positions."""
        calls = (
            [ready, pending] if reverse and not changed_arguments else [pending, ready]
        )
        results = await asyncio.gather(
            *(
                call(
                    value=2 if reverse and changed_arguments and call is pending else 1
                )
                for call in calls
            )
        )
        return {"results": results}

    builder = StateGraph(State)
    builder.add_node("tools", node)
    builder.add_edge(START, "tools")
    builder.add_edge("tools", END)
    graph = builder.compile(checkpointer=InMemorySaver())
    config: RunnableConfig = {
        "configurable": {
            "thread_id": "native-partial",
            "request_context": RequestContext(session_id="native-partial"),
        }
    }
    initial_state: State = {"results": []}
    first = await graph.ainvoke(initial_state, config)
    assert effects == ["ready"]
    reverse = True
    with pytest.raises(
        ToolExecutionError,
        match="arguments changed" if changed_arguments else "identity changed",
    ):
        await graph.ainvoke(
            Command(resume={first["__interrupt__"][0].id: True}), config
        )
    assert effects == ["ready"]


@pytest.mark.anyio
@pytest.mark.parametrize("streaming", [False, True], ids=["invoke", "stream"])
@pytest.mark.parametrize("sibling", [False, True], ids=["single", "branched"])
async def test_native_oauth_task_completes_with_serial_concurrency(
    streaming: bool, sibling: bool
) -> None:
    """A one-permit native graph returns its resource response without a nested-task deadlock."""
    import asyncio
    from typing import TypedDict

    from agent_engine_sdk import RequestContext
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph import END, START, StateGraph

    from agent_engine_sdk_langgraph.runtime import _with_oauth_task

    class State(TypedDict):
        result: dict

    effects = []

    def resource(**arguments):
        """Expose the actual effect and response independently of framework control."""
        effects.append(arguments["value"])
        return {"value": arguments["value"]}, None

    _, call = _with_oauth_task(resource, tool_name="serial")

    async def node(state):
        """Await the configured connector in an ordinary single-node graph."""
        result, _ = await call(value=7)
        return {"result": result}

    builder = StateGraph(State)
    builder.add_node("tool", node)
    builder.add_edge(START, "tool")
    builder.add_edge("tool", END)
    if sibling:

        async def ordinary(state):
            """Keep another graph task queued under the same caller's one-permit executor."""
            return {}

        builder.add_node("ordinary", ordinary)
        builder.add_edge(START, "ordinary")
        builder.add_edge("ordinary", END)
    graph = builder.compile(checkpointer=InMemorySaver())
    config: RunnableConfig = {
        "max_concurrency": 1,
        "configurable": {
            "thread_id": "native-serial",
            "request_context": RequestContext(session_id="native-serial"),
        },
    }

    initial_state: State = {"result": {}}

    async def run():
        """Exercise both native runner transports with a bounded completion oracle."""
        if not streaming:
            return await graph.ainvoke(initial_state, config)
        values = [
            value
            async for value in graph.astream(
                initial_state, config, stream_mode="values"
            )
        ]
        return values[-1]

    result = await asyncio.wait_for(run(), timeout=3)
    assert result["result"] == {"value": 7}
    assert effects == [7]


@pytest.mark.anyio
async def test_stateless_native_oauth_keeps_direct_execution() -> None:
    """Disabling native checkpointing still permits an already-authorized resource call."""
    from typing import TypedDict

    from agent_engine_sdk import RequestContext
    from langgraph.graph import END, START, StateGraph

    from agent_engine_sdk_langgraph.runtime import _with_oauth_task

    class State(TypedDict):
        result: dict

    effects = []

    def resource(**arguments):
        """Return a genuine resource response without recording a native checkpoint."""
        effects.append(arguments["value"])
        return {"value": arguments["value"]}, None

    _, call = _with_oauth_task(resource, tool_name="stateless")

    async def node(state):
        """Call the configured connector in a platform-context graph with no saver."""
        result, _ = await call(value=3)
        return {"result": result}

    builder = StateGraph(State)
    builder.add_node("tool", node)
    builder.add_edge(START, "tool")
    builder.add_edge("tool", END)
    graph = builder.compile(checkpointer=False)
    config: RunnableConfig = {
        "configurable": {"request_context": RequestContext(session_id="stateless")}
    }
    initial_state: State = {"result": {}}
    result = await graph.ainvoke(initial_state, config)
    assert result["result"] == {"value": 3}
    assert effects == [3]


@pytest.mark.anyio
@pytest.mark.parametrize(
    "unsupported", ["scratchpad", "saver"], ids=["no-scratchpad", "loop-bound-saver"]
)
async def test_native_oauth_without_a_usable_child_checkpoint_runs_directly(
    monkeypatch: pytest.MonkeyPatch, unsupported: str
) -> None:
    """Native consent still completes when the child checkpoint cannot be used.

    Without LangGraph's private scratchpad, or with an application saver whose
    async methods are bound to the caller's event loop, the call runs directly.
    """
    import asyncio
    from collections.abc import AsyncIterator
    from typing import TypedDict

    from agent_engine_sdk import RequestContext
    from langgraph.checkpoint.base import BaseCheckpointSaver
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import Command, interrupt

    from agent_engine_sdk_langgraph import runtime

    class LoopBoundSaver(BaseCheckpointSaver):
        """Serve async calls only on the event loop that first used the saver."""

        def __init__(self) -> None:
            super().__init__()
            self.inner = InMemorySaver()
            self.loop: asyncio.AbstractEventLoop | None = None

        def bound(self) -> InMemorySaver:
            """Fail like a saver whose connection belongs to another event loop."""
            loop = asyncio.get_running_loop()
            self.loop = self.loop or loop
            if loop is not self.loop:
                raise RuntimeError("saver is bound to another event loop")
            return self.inner

        def get_next_version(self, current, channel):
            return self.inner.get_next_version(current, channel)

        def get_tuple(self, config):
            return self.inner.get_tuple(config)

        def list(self, config, **kwargs):
            return self.inner.list(config, **kwargs)

        def put(self, config, checkpoint, metadata, new_versions):
            return self.inner.put(config, checkpoint, metadata, new_versions)

        def put_writes(self, config, writes, task_id, task_path=""):
            return self.inner.put_writes(config, writes, task_id, task_path)

        async def aget_tuple(self, config):
            return self.bound().get_tuple(config)

        async def alist(self, config, **kwargs) -> AsyncIterator:
            for item in self.bound().list(config, **kwargs):
                yield item

        async def aput(self, config, checkpoint, metadata, new_versions):
            return self.bound().put(config, checkpoint, metadata, new_versions)

        async def aput_writes(self, config, writes, task_id, task_path=""):
            return self.bound().put_writes(config, writes, task_id, task_path)

    if unsupported == "scratchpad":
        monkeypatch.setattr(runtime, "CONFIG_KEY_SCRATCHPAD", None)
        checkpointer: BaseCheckpointSaver = InMemorySaver()
    else:
        checkpointer = LoopBoundSaver()

    class State(TypedDict):
        result: dict

    effects: list[int] = []

    def resource(**arguments):
        """Pause for consent, then produce the real result on continuation."""
        interrupt("consent")
        effects.append(arguments["value"])
        return {"value": arguments["value"]}, None

    _, call = runtime._with_oauth_task(resource, tool_name="fallback")

    async def node(state):
        """Call the connector in a checkpointed platform graph."""
        result, _ = await call(value=5)
        return {"result": result}

    builder = StateGraph(State)
    builder.add_node("tool", node)
    builder.add_edge(START, "tool")
    builder.add_edge("tool", END)
    graph = builder.compile(checkpointer=checkpointer)
    config: RunnableConfig = {
        "configurable": {
            "thread_id": "native-fallback",
            "request_context": RequestContext(session_id="native-fallback"),
        }
    }
    initial_state: State = {"result": {}}
    paused = await asyncio.wait_for(graph.ainvoke(initial_state, config), timeout=5)
    assert effects == []
    result = await asyncio.wait_for(
        graph.ainvoke(Command(resume={paused["__interrupt__"][0].id: True}), config),
        timeout=5,
    )
    assert result["result"] == {"value": 5}
    assert effects == [5]


@pytest.mark.anyio
async def test_native_oauth_tuple_arguments_resume_after_consent() -> None:
    """An unchanged call whose arguments hold a tuple resumes and replays instead of failing as changed."""
    from typing import TypedDict

    from agent_engine_sdk import RequestContext
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import Command, interrupt

    from agent_engine_sdk_langgraph.runtime import _with_oauth_task

    class State(TypedDict):
        result: dict

    effects: list[object] = []

    def resource(**arguments):
        """Pause for consent, then return the requested repositories."""
        interrupt("consent")
        effects.append(arguments["repos"])
        return {"repos": list(arguments["repos"])}, None

    _, call = _with_oauth_task(resource, tool_name="tuple-arguments")

    async def node(state):
        """Pass a tuple argument, which the checkpoint serializer stores as a list."""
        result, _ = await call(repos=("a", "b"), tool_call_id="call-1")
        # A later application wait replays this node and its recorded call.
        interrupt("continue")
        return {"result": result}

    builder = StateGraph(State)
    builder.add_node("tool", node)
    builder.add_edge(START, "tool")
    builder.add_edge("tool", END)
    graph = builder.compile(checkpointer=InMemorySaver())
    config: RunnableConfig = {
        "configurable": {
            "thread_id": "native-tuple",
            "request_context": RequestContext(session_id="native-tuple"),
        }
    }
    initial_state: State = {"result": {}}
    consent = await graph.ainvoke(initial_state, config)
    waiting = await graph.ainvoke(
        Command(resume={consent["__interrupt__"][0].id: True}), config
    )
    assert len(effects) == 1
    result = await graph.ainvoke(
        Command(resume={waiting["__interrupt__"][0].id: True}), config
    )
    assert result["result"] == {"repos": ["a", "b"]}
    assert len(effects) == 1


@pytest.mark.anyio
@pytest.mark.parametrize("streaming", [False, True], ids=["invoke", "stream"])
@pytest.mark.parametrize("consent", [False, True], ids=["authorized", "consent"])
async def test_native_sync_oauth_tool_inside_async_node_resumes_consent(
    streaming: bool, consent: bool
) -> None:
    """The public sync tool API must work on an async graph's event-loop thread."""
    from typing import TypedDict

    from agent_engine_sdk import RequestContext
    from langchain_core.tools import StructuredTool
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import Command, interrupt

    from agent_engine_sdk_langgraph.runtime import _with_oauth_task

    class State(TypedDict):
        result: dict

    effects: list[int] = []

    def resource(value: int):
        """Produce the real result only after the checkpoint's consent is answered."""
        if consent:
            interrupt("consent")
        effects.append(value)
        return {"value": value}, None

    sync, asynchronous = _with_oauth_task(resource, tool_name="native-sync")
    tool = StructuredTool.from_function(
        func=sync,
        coroutine=asynchronous,
        name="native-sync",
        description="Read the authorized resource",
        response_format="content_and_artifact",
    )

    async def node(state: State):
        """Call the existing synchronous tool interface from an async application node."""
        return {"result": tool.invoke({"value": 7})}

    builder = StateGraph(State)
    builder.add_node("tool", node)
    builder.add_edge(START, "tool")
    builder.add_edge("tool", END)
    graph = builder.compile(checkpointer=InMemorySaver())
    config: RunnableConfig = {
        "configurable": {
            "thread_id": "native-sync-in-async",
            "request_context": RequestContext(session_id="native-sync-in-async"),
        }
    }
    initial: State = {"result": {}}

    async def run(value):
        """Collect the completed checkpoint state through either graph transport."""
        if not streaming:
            return await graph.ainvoke(value, config)
        states = [
            state async for state in graph.astream(value, config, stream_mode="values")
        ]
        return states[-1]

    result = await run(initial)
    if consent:
        assert effects == []
        result = await run(Command(resume={result["__interrupt__"][0].id: True}))
    assert result["result"] == {"value": 7}
    assert effects == [7]


@pytest.mark.anyio
async def test_native_oauth_toolnode_resumes_after_reordered_admission() -> None:
    """Stable ToolNode calls retain their own checkpoints when callback scheduling changes."""
    import asyncio
    import json
    import threading
    from typing import Annotated, TypedDict

    from agent_engine_sdk import RequestContext
    from langchain_core.callbacks import BaseCallbackHandler
    from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
    from langchain_core.tools import InjectedToolCallId, StructuredTool
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph import END, START, StateGraph
    from langgraph.graph.message import add_messages
    from langgraph.prebuilt import ToolNode
    from langgraph.types import Command, interrupt

    from agent_engine_sdk_langgraph.runtime import _with_oauth_task

    class State(TypedDict):
        messages: Annotated[list[BaseMessage], add_messages]

    loop_thread = threading.get_ident()
    callback_threads: list[int] = []

    class Callback(BaseCallbackHandler):
        def on_tool_start(self, serialized, input_str, **kwargs):
            """Observe production's non-inline callback executor before native admission."""
            callback_threads.append(threading.get_ident())

    effects: list[str] = []
    reverse = False
    admitted = asyncio.Event()

    def resource(case: str, tool_call_id: Annotated[str, InjectedToolCallId]):
        """Leave one sibling pending while independently observing completed API effects."""
        if case == "b":
            interrupt("consent")
        effects.append(case)
        return {"owner": case}, None

    sync, asynchronous = _with_oauth_task(resource, tool_name="repositories")

    async def ordered(**arguments):
        """Force opposite admission on resume, as non-inline tool callbacks may do."""
        first = "b" if reverse else "a"
        if arguments["case"] != first:
            await admitted.wait()
            return await asynchronous(**arguments)
        try:
            return await asynchronous(**arguments)
        finally:
            admitted.set()

    tool = StructuredTool.from_function(
        func=sync,
        coroutine=ordered,
        name="repositories",
        description="Read a user's repositories",
        response_format="content_and_artifact",
    )
    builder = StateGraph(State)
    builder.add_node("tools", ToolNode([tool]))
    builder.add_edge(START, "tools")
    builder.add_edge("tools", END)
    graph = builder.compile(checkpointer=InMemorySaver())
    config: RunnableConfig = {
        "callbacks": [Callback()],
        "configurable": {
            "thread_id": "native-toolnode-admission",
            "request_context": RequestContext(session_id="native-toolnode-admission"),
        },
    }
    initial: State = {
        "messages": [
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "lookup-a", "name": tool.name, "args": {"case": "a"}},
                    {"id": "lookup-b", "name": tool.name, "args": {"case": "b"}},
                ],
            )
        ]
    }
    paused = await graph.ainvoke(initial, config)
    assert effects == ["a"]
    reverse = True
    admitted = asyncio.Event()
    result = await graph.ainvoke(
        Command(resume={paused["__interrupt__"][0].id: True}), config
    )
    assert effects == ["a", "b"]
    actual = {}
    for message in result["messages"]:
        if isinstance(message, ToolMessage):
            assert isinstance(message.content, str)
            actual[message.tool_call_id] = json.loads(message.content)
    assert actual == {"lookup-a": {"owner": "a"}, "lookup-b": {"owner": "b"}}
    assert callback_threads and all(
        thread != loop_thread for thread in callback_threads
    )


@pytest.mark.anyio
@pytest.mark.parametrize(
    "platform", [False, True], ids=["own-failure", "platform-failure"]
)
async def test_native_oauth_failure_replay_on_a_replacement_runtime(
    platform: bool,
) -> None:
    """A call's own failure is raised again with its type, without a second provider call.

    A platform failure is not the call's outcome, so it is not recorded and the
    replacement runtime calls the provider again.
    """
    from typing import TypedDict

    from agent_engine_runner_shared import (
        ExternalAPICallError,
        ToolExecutionError,
        ToolPlatformError,
    )
    from agent_engine_runner_shared.tool_api_error import ToolAPIError
    from agent_engine_sdk import RequestContext
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import Command, interrupt

    from agent_engine_sdk_langgraph.runtime import _with_oauth_task

    class State(TypedDict):
        done: bool

    provider_calls: list[str] = []
    failures: list[ToolExecutionError] = []
    rejected = ToolAPIError(
        provider_type="github", classification="AUTH_FAILED", http_status=401
    )

    def resource(owner: str, tool_call_id: str):
        """Fail as the provider rejects the delegated token, or as OE loses the result."""
        provider_calls.append(owner)
        if platform:
            raise ToolPlatformError("OE did not acknowledge tool result settlement")
        raise ExternalAPICallError(f"GitHub has no user {owner}", rejected)

    def runtime_graph(checkpointer: InMemorySaver):
        """Build the graph a runner process compiles, with its own tool wrapper."""
        _, call = _with_oauth_task(resource, tool_name="list_repositories")

        async def node(state: State):
            """Report the call's failure, then wait so the node runs again on resume."""
            try:
                await call(owner="alice", tool_call_id="call-alice")
            except ToolExecutionError as error:
                failures.append(error)
            interrupt("continue")
            return {"done": True}

        builder = StateGraph(State)
        builder.add_node("calls", node)
        builder.add_edge(START, "calls")
        builder.add_edge("calls", END)
        return builder.compile(checkpointer=checkpointer)

    # One saver stands in for the MongoDB checkpointer both runners share.
    checkpointer = InMemorySaver()
    config: RunnableConfig = {
        "configurable": {
            "thread_id": "native-failure",
            "request_context": RequestContext(session_id="native-failure"),
        }
    }
    initial: State = {"done": False}
    paused = await runtime_graph(checkpointer).ainvoke(initial, config)
    result = await runtime_graph(checkpointer).ainvoke(
        Command(resume={paused["__interrupt__"][0].id: True}), config
    )

    assert result["done"] is True
    assert len(failures) == 2
    if platform:
        assert provider_calls == ["alice", "alice"]
        assert all(type(failure) is ToolPlatformError for failure in failures)
        return
    assert provider_calls == ["alice"]
    for failure in failures:
        assert type(failure) is ExternalAPICallError
        assert str(failure) == "Tool execution error: GitHub has no user alice"
        assert failure.tool_api_error == rejected


@pytest.mark.anyio
@pytest.mark.parametrize("durable", [False, True], ids=["direct-sync", "durable-async"])
@pytest.mark.parametrize("failure", ["api-answered", "api-timeout", "platform"])
async def test_delegated_tool_api_error_reaches_the_model_and_unknown_outcomes_end_the_run(
    failure: str, durable: bool
) -> None:
    """A delegated call's API answer is the tool's answer; an unknown outcome fails the run.

    ToolNode re-raises every error except invalid arguments, so an API error
    such as an unknown user would otherwise fail the run. A timeout or a
    platform failure may follow a call that took effect, so the model must
    not see it as a failed call to try again.
    """
    from agent_engine_runner_shared import (
        ExternalAPICallError,
        RuntimeMode,
        ToolPlatformError,
    )
    from agent_engine_runner_shared.generated.workflow.v1.common_pb2 import (
        WorkflowIdentity,
    )
    from agent_engine_runner_shared.generated.workflow.v1.runtime_pb2 import (
        AttemptContext,
    )
    from agent_engine_runner_shared.tool_api_error import ToolAPIError
    from agent_engine_runner_shared.workflow import attempt_context_scope
    from langchain_core.messages import AIMessage
    from langgraph.graph import END, START, MessagesState, StateGraph
    from langgraph.prebuilt import ToolNode

    app = App(app_name="Test Agent")
    app._runtime.mode = RuntimeMode.AER

    @app.tool(is_local=False, provider="github", scopes=["repo"])
    def list_repositories(owner: str) -> str:
        """List a user's repositories."""
        raise AssertionError("the platform makes delegated calls")

    mock_wrapper = MagicMock()
    raised = {
        "api-answered": ExternalAPICallError(
            "GitHub has no user alice",
            ToolAPIError(
                provider_type="github", classification="AUTH_FAILED", http_status=401
            ),
        ),
        "api-timeout": ExternalAPICallError(
            "GitHub did not answer",
            ToolAPIError(
                provider_type="github", classification="TIMEOUT", http_status=None
            ),
        ),
        "platform": ToolPlatformError("OE did not acknowledge tool result settlement"),
    }[failure]
    mock_wrapper.execute_tool.side_effect = raised
    builder = StateGraph(MessagesState)
    builder.add_node("tools", ToolNode(app.get_tools()))
    builder.add_edge(START, "tools")
    builder.add_edge("tools", END)
    graph = builder.compile()
    call = {"id": "call-1", "name": "list_repositories", "args": {"owner": "alice"}}
    initial = {"messages": [AIMessage(content="", tool_calls=[call])]}
    attempt = AttemptContext(
        workflow_identity=WorkflowIdentity(execution_id="execution"),
        attempt_id="attempt",
        fencing_token=1,
    )

    async def run() -> dict:
        """Run the graph as a plain sync call, or async inside a durable attempt."""
        if not durable:
            return graph.invoke(initial)
        with attempt_context_scope(attempt):
            return await graph.ainvoke(initial)

    tokens = set_execution_context(
        execution_id="exec-1",
        wrapper=mock_wrapper,
        oe_url="http://localhost:8080",
    )
    try:
        if failure != "api-answered":
            with pytest.raises(type(raised)):
                await run()
            return
        result = await run()
    finally:
        clear_execution_context(tokens)

    [message] = result["messages"][1:]
    assert message.status == "error"
    assert "GitHub has no user alice" in message.content


def test_oauth_app_server_builds_tools_from_the_lock_without_network(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "agent.yaml").write_text(
        "name: mcp-agent\n"
        "mcp:\n"
        "  servers:\n"
        "    atlas:\n"
        "      allowed_tools:\n"
        "        - find\n",
        encoding="utf-8",
    )
    (tmp_path / "mcp-tools.lock.json").write_text(
        json.dumps(
            {
                "version": 1,
                "servers": [
                    {
                        "name": "atlas",
                        "url": "https://mcp.atlas.example.com/mcp",
                        "resource": "https://mcp.atlas.example.com/mcp",
                        "tools": [
                            {
                                "name": "find",
                                "description": "Find documents.",
                                "input_schema": {"type": "object"},
                            }
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    def refuse(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("network access while constructing the agent")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)

    app = App(app_name="Lock Agent")

    metadata = app._runtime.get_tool_metadata("atlas__find")
    assert metadata["mcp_server"] == "atlas"
    assert metadata["network"] == ["mcp.atlas.example.com"]
    assert app._lc_tools["atlas__find"].description == "Find documents."

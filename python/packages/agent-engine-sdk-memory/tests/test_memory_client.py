"""Tests for MemoryClient HTTP wrapper."""

import json
from datetime import datetime, timedelta, timezone
from unittest.mock import Mock, patch

import httpx
import pytest
from agent_engine_sdk_memory._client import MemoryClient
from agent_engine_sdk_memory.errors import MemoryIdentityError, MemoryServerError
from agent_engine_sdk_memory.models import (
    ContextResponse,
    CreateEpisodicResult,
    CreateSemanticResult,
    CreateTaxonomicResult,
    SourceSpec,
    WriteTurnResult,
)


class TestMemoryClientInit:
    def test_init_strips_trailing_slash(self, mock_httpx_client):
        client = MemoryClient("http://localhost:8081/")
        assert client._base_url == "http://localhost:8081"

    def test_init_without_trailing_slash(self, mock_httpx_client):
        client = MemoryClient("http://localhost:8081")
        assert client._base_url == "http://localhost:8081"

    def test_init_with_ca_bundle_path(self):
        """Test that ca_bundle parameter is passed to httpx.Client as verify."""
        with patch("agent_engine_sdk_memory._client.httpx.Client") as mock_client:
            MemoryClient("https://localhost:8443", ca_bundle="/path/to/ca.crt")
            mock_client.assert_called_once()
            call_kwargs = mock_client.call_args[1]
            assert call_kwargs["verify"] == "/path/to/ca.crt"

    def test_init_with_ca_bundle_false(self):
        """Test that ca_bundle=False disables SSL verification."""
        with patch("agent_engine_sdk_memory._client.httpx.Client") as mock_client:
            MemoryClient("https://localhost:8443", ca_bundle=False)
            mock_client.assert_called_once()
            call_kwargs = mock_client.call_args[1]
            assert call_kwargs["verify"] is False

    def test_init_with_ca_bundle_none(self):
        """Test that ca_bundle=None uses system default CA bundle."""
        with patch("agent_engine_sdk_memory._client.httpx.Client") as mock_client:
            MemoryClient("https://localhost:8443", ca_bundle=None)
            mock_client.assert_called_once()
            call_kwargs = mock_client.call_args[1]
            assert call_kwargs["verify"] is True

    def test_init_with_http_client(self):
        """Test that http_client parameter bypasses internal client creation."""
        import httpx

        injected_client = httpx.Client(timeout=60.0)
        with patch("agent_engine_sdk_memory._client.httpx.Client") as mock_client:
            client = MemoryClient("https://localhost:8443", http_client=injected_client)
            # Verify httpx.Client was NOT called (injected client used instead)
            mock_client.assert_not_called()
            # Verify the injected client is used
            assert client._client is injected_client


class TestWriteTurn:
    def test_write_turn_success(self, mock_httpx_client):
        mock_response = Mock()
        mock_response.json.return_value = {
            "id": "turn123",
            "session_id": "sess1",
            "turn_seq": 1,
            "acknowledged": True,
        }
        mock_httpx_client.post.return_value = mock_response

        client = MemoryClient("http://localhost:8081")
        result = client.write_turn(
            session_id="sess1",
            role="user",
            org_id="org1",
            user_id="user1",
            project_id="proj1",
            content="Hello",
        )

        mock_httpx_client.post.assert_called_once()
        call_args = mock_httpx_client.post.call_args
        assert call_args[0][0] == "http://localhost:8081/api/v1/memory/stm/turns"
        assert call_args[1]["json"]["session_id"] == "sess1"
        assert call_args[1]["json"]["role"] == "user"
        assert isinstance(result, WriteTurnResult)

    def test_write_turn_requires_session_id(self, mock_httpx_client):
        client = MemoryClient("http://localhost:8081")

        with pytest.raises(ValueError, match="session_id is required"):
            client.write_turn(
                session_id=None,
                role="user",
                org_id="org1",
                user_id="user1",
                project_id="proj1",
                content="Hello",
            )

        mock_httpx_client.post.assert_not_called()


class TestSemanticMemory:
    def test_create_semantic_success(self, mock_httpx_client):
        mock_response = Mock()
        mock_response.json.return_value = {
            "id": "mem123",
            "label": "test",
            "text": "Test memory",
            "org_id": "org1",
            "user_id": "user1",
            "visibility": "private",
            "has_embedding": True,
        }
        mock_httpx_client.post.return_value = mock_response

        client = MemoryClient("http://localhost:8081")
        result = client.create_semantic(
            label="test",
            text="Test memory",
            org_id="org1",
            user_id="user1",
            project_id="proj1",
        )

        mock_httpx_client.post.assert_called_once()
        call_args = mock_httpx_client.post.call_args
        assert call_args[0][0] == "http://localhost:8081/api/v1/memory/semantic"
        assert isinstance(result, CreateSemanticResult)

    def test_create_semantic_sends_upsert_flag(self, mock_httpx_client):
        mock_response = Mock()
        mock_response.json.return_value = {
            "id": "mem123",
            "label": "test",
            "has_embedding": True,
            "acknowledged": True,
        }
        mock_httpx_client.post.return_value = mock_response

        client = MemoryClient("http://localhost:8081")
        client.create_semantic(
            label="test",
            text="Test memory",
            org_id="org1",
            user_id="user1",
            project_id="proj1",
            upsert=True,
        )

        call_args = mock_httpx_client.post.call_args
        assert call_args[1]["json"]["upsert"] is True

    def test_create_semantic_includes_metadata_when_provided(self, mock_httpx_client):
        mock_response = Mock()
        mock_response.json.return_value = {
            "id": "mem123",
            "label": "test",
            "has_embedding": True,
            "acknowledged": True,
        }
        mock_httpx_client.post.return_value = mock_response

        client = MemoryClient("http://localhost:8081")
        client.create_semantic(
            label="test",
            text="Test memory",
            org_id="org1",
            user_id="user1",
            project_id="proj1",
            metadata={"channel": "web"},
        )

        call_args = mock_httpx_client.post.call_args
        assert call_args[1]["json"]["metadata"] == {"channel": "web"}

    def test_create_semantic_forwards_deprecated_contextual_metadata(
        self, mock_httpx_client
    ):
        mock_response = Mock()
        mock_response.json.return_value = {
            "id": "mem123",
            "label": "test",
            "has_embedding": True,
            "acknowledged": True,
        }
        mock_httpx_client.post.return_value = mock_response

        client = MemoryClient("http://localhost:8081")
        with pytest.warns(DeprecationWarning, match="contextual_metadata"):
            client.create_semantic(
                label="test",
                text="Test memory",
                org_id="org1",
                user_id="user1",
                project_id="proj1",
                contextual_metadata={"channel": "web"},
            )

        call_args = mock_httpx_client.post.call_args
        assert call_args[1]["json"]["metadata"] == {"channel": "web"}

    def test_create_semantic_prefers_metadata_over_deprecated_alias(
        self, mock_httpx_client
    ):
        mock_response = Mock()
        mock_response.json.return_value = {
            "id": "mem123",
            "label": "test",
            "has_embedding": True,
            "acknowledged": True,
        }
        mock_httpx_client.post.return_value = mock_response

        client = MemoryClient("http://localhost:8081")
        with pytest.warns(DeprecationWarning, match="contextual_metadata"):
            client.create_semantic(
                label="test",
                text="Test memory",
                org_id="org1",
                user_id="user1",
                project_id="proj1",
                metadata={"channel": "web"},
                contextual_metadata={"channel": "legacy"},
            )

        call_args = mock_httpx_client.post.call_args
        assert call_args[1]["json"]["metadata"] == {"channel": "web"}

    def test_fetch_semantic_memories_uses_correct_endpoint(self, mock_httpx_client):
        mock_response = Mock(status_code=200)
        mock_response.json.return_value = {"memories": []}
        mock_httpx_client.post.return_value = mock_response

        client = MemoryClient("http://localhost:8081")
        result = client.fetch_semantic_memories(
            query="test query",
            org_id="org1",
            project_id="proj1",
            user_id="user1",
        )

        mock_httpx_client.post.assert_called_once()
        call_args = mock_httpx_client.post.call_args
        assert (
            call_args[0][0] == "http://localhost:8081/api/v1/memory/retrieval/semantic"
        )
        assert call_args[1]["json"]["query"] == "test query"
        assert call_args[1]["json"]["include_history"] is False
        assert isinstance(result, list)

    def test_fetch_semantic_memories_forwards_history_opt_in(self, mock_httpx_client):
        mock_response = Mock(status_code=200)
        mock_response.json.return_value = {"memories": []}
        mock_httpx_client.post.return_value = mock_response

        MemoryClient("http://localhost:8081").fetch_semantic_memories(
            query="test query",
            org_id="org1",
            project_id="proj1",
            user_id="user1",
            visibility="private",
            include_history=True,
        )

        body = mock_httpx_client.post.call_args.kwargs["json"]
        assert body["include_history"] is True
        assert body["project_id"] == "proj1"
        assert body["user_id"] == "user1"
        assert body["visibility"] == "private"

    def test_get_semantic_by_label(self, mock_httpx_client):
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"entries": [{"id": "mem1", "label": "test"}]}
        mock_httpx_client.get.return_value = mock_response

        client = MemoryClient("http://localhost:8081")
        result = client.get_semantic(org_id="org1", project_id="proj1", label="test")

        mock_httpx_client.get.assert_called_once()
        call_args = mock_httpx_client.get.call_args
        assert call_args[0][0] == "http://localhost:8081/api/v1/memory/semantic"
        assert result["label"] == "test"

    def test_get_semantic_not_found(self, mock_httpx_client):
        mock_httpx_client.get.return_value = httpx.Response(
            404, json={"detail": "Semantic memory not found: missing"}
        )

        client = MemoryClient("http://localhost:8081")
        result = client.get_semantic(org_id="org1", project_id="proj1", label="missing")

        assert result is None

    def test_get_semantic_history_by_id(self, mock_httpx_client):
        mock_httpx_client.get.return_value = httpx.Response(
            200,
            json={
                "entries": [
                    {
                        "id": "old",
                        "memory_lineage_id": "lineage",
                        "version": 1,
                        "is_latest": False,
                        "consolidation_decision": None,
                    }
                ],
                "count": 1,
                "next_cursor": "next",
                "replacement_decision": {
                    "method": "recency",
                    "action": "UPDATE",
                    "reason": "newer_source",
                    "changed_at": "2026-10-17T12:00:00Z",
                    "previous_version_id": "old",
                    "version_id": "latest",
                },
            },
        )

        client = MemoryClient("http://localhost:8081")
        result = client.get_semantic_history(
            "org1", "proj1", "latest", user_id="user1", limit=10, cursor="prior"
        )

        url = mock_httpx_client.get.call_args.args[0]
        assert url == "http://localhost:8081/api/v1/memory/semantic/latest/history"
        assert mock_httpx_client.get.call_args.kwargs["params"] == {
            "org_id": "org1",
            "project_id": "proj1",
            "user_id": "user1",
            "limit": 10,
            "cursor": "prior",
        }
        assert result == {
            "entries": [
                {
                    "id": "old",
                    "memory_lineage_id": "lineage",
                    "version": 1,
                    "is_latest": False,
                    "consolidation_decision": None,
                }
            ],
            "count": 1,
            "next_cursor": "next",
            "replacement_decision": {
                "method": "recency",
                "action": "UPDATE",
                "reason": "newer_source",
                "changed_at": "2026-10-17T12:00:00Z",
                "previous_version_id": "old",
                "version_id": "latest",
            },
        }

    def test_get_procedural_history_by_id(self, mock_httpx_client):
        mock_httpx_client.get.return_value = httpx.Response(
            200,
            json={
                "entries": [
                    {
                        "id": "old",
                        "memory_lineage_id": "lineage",
                        "version": 1,
                        "is_latest": False,
                        "consolidation_decision": None,
                    }
                ],
                "count": 1,
                "next_cursor": "next",
                "replacement_decision": {
                    "method": "recency",
                    "action": "UPDATE",
                    "reason": "newer_source",
                    "changed_at": "2026-10-17T12:00:00Z",
                    "previous_version_id": "old",
                    "version_id": "latest",
                },
            },
        )

        client = MemoryClient("http://localhost:8081")
        result = client.get_procedural_history(
            "org1", "proj1", "latest", user_id="user1", limit=10, cursor="prior"
        )

        url = mock_httpx_client.get.call_args.args[0]
        assert url == "http://localhost:8081/api/v1/memory/procedural/latest/history"
        assert mock_httpx_client.get.call_args.kwargs["params"] == {
            "org_id": "org1",
            "project_id": "proj1",
            "user_id": "user1",
            "limit": 10,
            "cursor": "prior",
        }
        assert result == {
            "entries": [
                {
                    "id": "old",
                    "memory_lineage_id": "lineage",
                    "version": 1,
                    "is_latest": False,
                    "consolidation_decision": None,
                }
            ],
            "count": 1,
            "next_cursor": "next",
            "replacement_decision": {
                "method": "recency",
                "action": "UPDATE",
                "reason": "newer_source",
                "changed_at": "2026-10-17T12:00:00Z",
                "previous_version_id": "old",
                "version_id": "latest",
            },
        }

    @pytest.mark.parametrize(
        "method", ["get_semantic_history", "get_procedural_history"]
    )
    def test_history_without_replacement_decision_returns_page_unchanged(
        self, mock_httpx_client, method
    ):
        mock_httpx_client.get.return_value = httpx.Response(
            200,
            json={"entries": [], "count": 0, "next_cursor": None},
        )
        client = MemoryClient("http://localhost:8081")

        result = getattr(client, method)("org1", "proj1", "latest")

        assert result == {"entries": [], "count": 0, "next_cursor": None}
        assert "replacement_decision" not in result

    def test_get_semantic_history_missing_reference(self, mock_httpx_client):
        mock_httpx_client.get.return_value = httpx.Response(
            404, json={"detail": "Semantic memory not found"}
        )
        client = MemoryClient("http://localhost:8081")

        assert client.get_semantic_history("org1", "proj1", "missing") is None

    def test_get_procedural_history_missing_reference(self, mock_httpx_client):
        mock_httpx_client.get.return_value = httpx.Response(
            404, json={"detail": "Procedural memory not found"}
        )
        client = MemoryClient("http://localhost:8081")

        assert client.get_procedural_history("org1", "proj1", "missing") is None

    @pytest.mark.parametrize(
        "method", ["get_semantic_history", "get_procedural_history"]
    )
    def test_history_router_404_raises_instead_of_returning_none(
        self, mock_httpx_client, method
    ):
        from agent_engine_sdk_memory.errors import MemoryBadRequestError

        mock_httpx_client.get.return_value = httpx.Response(
            404, json={"detail": "Not Found"}
        )
        client = MemoryClient("http://localhost:8081")

        with pytest.raises(MemoryBadRequestError, match="Not Found") as exc:
            getattr(client, method)("org1", "proj1", "latest")
        assert exc.value.status == 404

    def test_get_semantic_history_preserves_service_failure(self, mock_httpx_client):
        from agent_engine_sdk_memory.errors import MemoryBadRequestError

        response = httpx.Response(400, json={"detail": "invalid cursor"})
        mock_httpx_client.get.return_value = response
        client = MemoryClient("http://localhost:8081")

        with pytest.raises(MemoryBadRequestError, match="invalid cursor") as exc:
            client.get_semantic_history("org1", "proj1", "latest", cursor="tampered")
        assert exc.value.status == 400

    def test_get_procedural_history_preserves_service_failure(self, mock_httpx_client):
        from agent_engine_sdk_memory.errors import MemoryBadRequestError

        response = httpx.Response(400, json={"detail": "invalid cursor"})
        mock_httpx_client.get.return_value = response
        client = MemoryClient("http://localhost:8081")

        with pytest.raises(MemoryBadRequestError, match="invalid cursor") as exc:
            client.get_procedural_history("org1", "proj1", "latest", cursor="tampered")
        assert exc.value.status == 400

    @pytest.mark.parametrize("memory_id", ["", "   ", ".", ".."])
    def test_get_semantic_history_rejects_dot_segments(
        self, mock_httpx_client, memory_id
    ):
        client = MemoryClient("http://localhost:8081")
        with pytest.raises(ValueError):
            client.get_semantic_history("org1", "proj1", memory_id)
        mock_httpx_client.get.assert_not_called()

    @pytest.mark.parametrize("memory_id", ["", "   ", ".", ".."])
    def test_get_procedural_history_rejects_dot_segments(
        self, mock_httpx_client, memory_id
    ):
        client = MemoryClient("http://localhost:8081")
        with pytest.raises(ValueError):
            client.get_procedural_history("org1", "proj1", memory_id)
        mock_httpx_client.get.assert_not_called()


class TestEpisodicMemory:
    def test_create_episodic_success(self, mock_httpx_client):
        mock_response = Mock()
        mock_response.json.return_value = {
            "id": "ep123",
            "title": "Test episode",
            "has_embedding": True,
            "acknowledged": True,
        }
        mock_httpx_client.post.return_value = mock_response

        client = MemoryClient("http://localhost:8081")
        result = client.create_episodic(
            title="Test episode",
            content="Content",
            summary_text="Summary",
            org_id="org1",
            user_id="user1",
            session_id="sess1",
            project_id="proj1",
            snapshot_ref_id="snap1",
            summary_type="llm",
            source_agent="agent",
            participants=["Customer", "Alex"],
            tags=["policy_created"],
        )

        mock_httpx_client.post.assert_called_once()
        call_args = mock_httpx_client.post.call_args
        assert call_args[0][0] == "http://localhost:8081/api/v1/memory/episodic"
        assert call_args[1]["json"]["session_id"] == "sess1"
        assert call_args[1]["json"]["snapshot_ref_id"] == "snap1"
        assert call_args[1]["json"]["summary_type"] == "llm"
        assert call_args[1]["json"]["source_agent"] == "agent"
        assert call_args[1]["json"]["participants"] == ["Customer", "Alex"]
        assert call_args[1]["json"]["tags"] == ["policy_created"]
        # metadata omitted -> absent from body (unchanged behavior for callers)
        assert "metadata" not in call_args[1]["json"]
        assert isinstance(result, CreateEpisodicResult)

    def test_create_episodic_includes_metadata_when_provided(self, mock_httpx_client):
        mock_response = Mock()
        mock_response.json.return_value = {
            "id": "ep123",
            "title": "Test episode",
            "has_embedding": True,
            "acknowledged": True,
        }
        mock_httpx_client.post.return_value = mock_response

        client = MemoryClient("http://localhost:8081")
        client.create_episodic(
            title="Test episode",
            content="Content",
            summary_text="Summary",
            org_id="org1",
            user_id="user1",
            session_id="sess1",
            project_id="proj1",
            metadata={"channel": "web"},
        )

        call_args = mock_httpx_client.post.call_args
        assert call_args[1]["json"]["metadata"] == {"channel": "web"}

    def test_create_episodic_requires_session_id(self, mock_httpx_client):
        client = MemoryClient("http://localhost:8081")

        with pytest.raises(ValueError, match="session_id is required"):
            client.create_episodic(
                title="Test episode",
                content="Content",
                summary_text="Summary",
                org_id="org1",
                user_id="user1",
                session_id=None,
                project_id="proj1",
            )

        mock_httpx_client.post.assert_not_called()

    def test_fetch_episodic_memories_uses_correct_endpoint(self, mock_httpx_client):
        mock_response = Mock()
        mock_response.json.return_value = {"memories": []}
        mock_httpx_client.post.return_value = mock_response

        client = MemoryClient("http://localhost:8081")
        result = client.fetch_episodic_memories(
            query="test query",
            org_id="org1",
            project_id="proj1",
        )

        mock_httpx_client.post.assert_called_once()
        call_args = mock_httpx_client.post.call_args
        assert (
            call_args[0][0] == "http://localhost:8081/api/v1/memory/retrieval/episodic"
        )
        assert isinstance(result, list)

    def test_list_episodic(self, mock_httpx_client):
        mock_response = Mock()
        mock_response.json.return_value = {"entries": [{"id": "ep1"}, {"id": "ep2"}]}
        mock_httpx_client.get.return_value = mock_response

        client = MemoryClient("http://localhost:8081")
        result = client.list_episodic(
            org_id="org1", project_id="proj1", user_id="user1"
        )

        mock_httpx_client.get.assert_called_once()
        call_args = mock_httpx_client.get.call_args
        assert call_args[0][0] == "http://localhost:8081/api/v1/memory/episodic"
        assert len(result) == 2

    def test_list_episodic_omits_unset_session_id(self, mock_httpx_client):
        # A None session_id must not be sent as a query param (which
        # would filter to the session-unscoped null bucket server-side).
        mock_response = Mock()
        mock_response.json.return_value = {"entries": []}
        mock_httpx_client.get.return_value = mock_response

        client = MemoryClient("http://localhost:8081")
        client.list_episodic(org_id="org1", project_id="proj1", user_id="user1")

        params = mock_httpx_client.get.call_args[1]["params"]
        assert "session_id" not in params

    def test_list_episodic_includes_explicit_session_id(self, mock_httpx_client):
        mock_response = Mock()
        mock_response.json.return_value = {"entries": []}
        mock_httpx_client.get.return_value = mock_response

        client = MemoryClient("http://localhost:8081")
        client.list_episodic(
            org_id="org1", project_id="proj1", user_id="user1", session_id="sess1"
        )

        params = mock_httpx_client.get.call_args[1]["params"]
        assert params["session_id"] == "sess1"

    def test_list_episodic_omits_blank_session_id(self, mock_httpx_client):
        # A blank/whitespace session_id counts as unset (matches _normalize), so
        # it must not be sent as an empty query param either.
        mock_response = Mock()
        mock_response.json.return_value = {"entries": []}
        mock_httpx_client.get.return_value = mock_response

        client = MemoryClient("http://localhost:8081")
        client.list_episodic(
            org_id="org1", project_id="proj1", user_id="user1", session_id="   "
        )

        params = mock_httpx_client.get.call_args[1]["params"]
        assert "session_id" not in params


class TestTaxonomicMemory:
    def test_create_taxonomic_success(self, mock_httpx_client):
        mock_response = Mock()
        mock_response.json.return_value = {
            "id": "tax123",
            "domain": "insurance",
            "term": "premium",
            "has_embedding": True,
            "acknowledged": True,
        }
        mock_httpx_client.post.return_value = mock_response

        client = MemoryClient("http://localhost:8081")
        result = client.create_taxonomic(
            domain="insurance",
            term="premium",
            definition="Amount paid",
            org_id="org1",
            user_id="user1",
            project_id="proj1",
        )

        mock_httpx_client.post.assert_called_once()
        call_args = mock_httpx_client.post.call_args
        assert call_args[0][0] == "http://localhost:8081/api/v1/memory/taxonomic"
        assert isinstance(result, CreateTaxonomicResult)

    def test_fetch_taxonomic_memories_uses_correct_endpoint(self, mock_httpx_client):
        """Verify taxonomic fetch uses retrieval/taxonomic NOT procedural."""
        mock_response = Mock()
        mock_response.json.return_value = {"memories": []}
        mock_httpx_client.post.return_value = mock_response

        client = MemoryClient("http://localhost:8081")
        result = client.fetch_taxonomic_memories(
            query="test query",
            org_id="org1",
            project_id="proj1",
            domain="insurance",
        )

        mock_httpx_client.post.assert_called_once()
        call_args = mock_httpx_client.post.call_args
        # This is the critical assertion - should be taxonomic, not procedural
        assert (
            call_args[0][0] == "http://localhost:8081/api/v1/memory/retrieval/taxonomic"
        )
        assert call_args[1]["json"]["query"] == "test query"
        assert call_args[1]["json"]["domain"] == "insurance"
        assert isinstance(result, list)

    def test_fetch_taxonomic_memories_forwards_user_id(self, mock_httpx_client):
        """Without user_id the server matches every user's taxonomic entries."""
        mock_response = Mock()
        mock_response.json.return_value = {"memories": []}
        mock_httpx_client.post.return_value = mock_response

        client = MemoryClient("http://localhost:8081")
        client.fetch_taxonomic_memories(
            query="test query",
            org_id="org1",
            project_id="proj1",
            user_id="user-b",
        )

        assert mock_httpx_client.post.call_args[1]["json"]["user_id"] == "user-b"

    def test_get_taxonomic_by_term(self, mock_httpx_client):
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "entries": [
                {"term": "premium", "definition": "Amount paid"},
                {"term": "deductible", "definition": "Out of pocket"},
            ]
        }
        mock_httpx_client.get.return_value = mock_response

        client = MemoryClient("http://localhost:8081")
        result = client.get_taxonomic(
            org_id="org1",
            project_id="proj1",
            domain="insurance",
            term="premium",
        )

        mock_httpx_client.get.assert_called_once()
        call_args = mock_httpx_client.get.call_args
        assert call_args[0][0] == "http://localhost:8081/api/v1/memory/taxonomic"
        assert result["term"] == "premium"

    def test_get_distinct_domains(self, mock_httpx_client):
        mock_response = Mock()
        mock_response.json.return_value = {"domains": ["insurance", "banking"]}
        mock_httpx_client.get.return_value = mock_response

        client = MemoryClient("http://localhost:8081")
        result = client.get_distinct_domains(org_id="org1", project_id="proj1")

        mock_httpx_client.get.assert_called_once()
        call_args = mock_httpx_client.get.call_args
        assert (
            call_args[0][0] == "http://localhost:8081/api/v1/memory/taxonomic/domains"
        )
        assert result == ["insurance", "banking"]


class TestContextBuilding:
    def test_build_context_success(self, mock_httpx_client):
        mock_response = Mock()
        mock_response.json.return_value = {
            "formatted_context": "Context text",
            "metadata": {"total_chunks": 5},
        }
        mock_httpx_client.post.return_value = mock_response

        client = MemoryClient("http://localhost:8081")
        result = client.build_context(
            query="test query",
            session_id="sess1",
            org_id="org1",
            user_id="user1",
            project_id="proj1",
        )

        mock_httpx_client.post.assert_called_once()
        call_args = mock_httpx_client.post.call_args
        assert (
            call_args[0][0] == "http://localhost:8081/api/v1/memory/retrieval/context"
        )
        assert isinstance(result, ContextResponse)

    def test_build_context_requires_session_id(self, mock_httpx_client):
        client = MemoryClient("http://localhost:8081")

        with pytest.raises(ValueError, match="session_id is required"):
            client.build_context(
                query="test query",
                session_id=None,
                org_id="org1",
                user_id="user1",
                project_id="proj1",
            )

        mock_httpx_client.post.assert_not_called()

    def test_build_context_serializes_max_tokens_when_explicit(self, mock_httpx_client):
        mock_response = Mock()
        mock_response.json.return_value = {
            "formatted_context": "Context text",
            "metadata": {},
        }
        mock_httpx_client.post.return_value = mock_response

        client = MemoryClient("http://localhost:8081")
        client.build_context(
            query="test query",
            session_id="sess1",
            org_id="org1",
            user_id="user1",
            project_id="proj1",
            max_tokens=2048,
        )

        body = mock_httpx_client.post.call_args[1]["json"]
        assert body["max_tokens"] == 2048

    def test_build_context_omits_max_tokens_when_absent(self, mock_httpx_client):
        mock_response = Mock()
        mock_response.json.return_value = {
            "formatted_context": "Context text",
            "metadata": {},
        }
        mock_httpx_client.post.return_value = mock_response

        client = MemoryClient("http://localhost:8081")
        client.build_context(
            query="test query",
            session_id="sess1",
            org_id="org1",
            user_id="user1",
            project_id="proj1",
        )

        body = mock_httpx_client.post.call_args[1]["json"]
        assert "max_tokens" not in body

    def test_build_context_serializes_format_style_and_include_memories(
        self, mock_httpx_client
    ):
        mock_response = Mock()
        mock_response.json.return_value = {
            "formatted_context": "Context text",
            "metadata": {},
        }
        mock_httpx_client.post.return_value = mock_response

        client = MemoryClient("http://localhost:8081")
        client.build_context(
            query="test query",
            session_id="sess1",
            org_id="org1",
            user_id="user1",
            project_id="proj1",
            format_style="openai",
            include_memories=True,
        )

        body = mock_httpx_client.post.call_args[1]["json"]
        assert body["format_style"] == "openai"
        assert body["include_memories"] is True

    def test_build_context_defaults_include_memories_false(self, mock_httpx_client):
        mock_response = Mock()
        mock_response.json.return_value = {
            "formatted_context": "Context text",
            "metadata": {},
        }
        mock_httpx_client.post.return_value = mock_response

        client = MemoryClient("http://localhost:8081")
        client.build_context(
            query="test query",
            session_id="sess1",
            org_id="org1",
            user_id="user1",
            project_id="proj1",
        )

        body = mock_httpx_client.post.call_args[1]["json"]
        assert body["include_memories"] is False

    @pytest.mark.parametrize("format_style", ["jinj2", "", "markdown"])
    def test_build_context_rejects_invalid_format_style(
        self, mock_httpx_client, format_style
    ):
        client = MemoryClient("http://localhost:8081")

        with pytest.raises(ValueError, match="^format_style must be one of:"):
            client.build_context(
                query="test query",
                session_id="sess1",
                org_id="org1",
                user_id="user1",
                project_id="proj1",
                format_style=format_style,
            )

        mock_httpx_client.post.assert_not_called()

    @pytest.mark.parametrize(
        "max_tokens",
        [0, -1, True, False, 1.5, float("nan"), float("inf"), float("-inf")],
    )
    def test_build_context_rejects_invalid_max_tokens(
        self, mock_httpx_client, max_tokens
    ):
        client = MemoryClient("http://localhost:8081")

        with pytest.raises(ValueError, match="^max_tokens must be a positive integer$"):
            client.build_context(
                query="test query",
                session_id="sess1",
                org_id="org1",
                user_id="user1",
                project_id="proj1",
                max_tokens=max_tokens,
            )

        mock_httpx_client.post.assert_not_called()


class TestContext2Building:
    def _ok_response(self):
        mock_response = Mock()
        mock_response.json.return_value = {
            "formatted_context": "Context text",
            "metadata": {},
        }
        return mock_response

    def test_build_context2_success_posts_to_context2_route(self, mock_httpx_client):
        mock_httpx_client.post.return_value = self._ok_response()

        client = MemoryClient("http://localhost:8081")
        result = client.build_context2(
            query="test query",
            sources=[SourceSpec(source="semantic", mode="hybrid", top_k=20)],
            org_id="org1",
            user_id="user1",
            project_id="proj1",
        )

        call_args = mock_httpx_client.post.call_args
        assert (
            call_args[0][0]
            == "http://localhost:8081/api/v1/memory/retrieval/context-from-sources"
        )
        assert isinstance(result, ContextResponse)

    def test_build_context2_serializes_sources_and_rerank(self, mock_httpx_client):
        mock_httpx_client.post.return_value = self._ok_response()

        client = MemoryClient("http://localhost:8081")
        client.build_context2(
            query="q",
            sources=[
                SourceSpec(source="semantic", mode="hybrid", top_k=15),
                SourceSpec(source="episodic", metadata_filter={"topic": "x"}),
            ],
            org_id="org1",
            user_id="user1",
            project_id="proj1",
            rerank=True,
        )

        body = mock_httpx_client.post.call_args[1]["json"]
        assert body["rerank"] is True
        assert body["sources"] == [
            {"source": "semantic", "mode": "hybrid", "top_k": 15},
            {
                "source": "episodic",
                "mode": "semantic",
                "metadata_filter": {"topic": "x"},
                "top_k": 20,
            },
        ]

    def test_build_context2_omits_session_id_when_absent(self, mock_httpx_client):
        mock_httpx_client.post.return_value = self._ok_response()

        client = MemoryClient("http://localhost:8081")
        client.build_context2(
            query="q",
            sources=[SourceSpec(source="semantic")],
            org_id="org1",
            user_id="user1",
            project_id="proj1",
        )

        body = mock_httpx_client.post.call_args[1]["json"]
        assert "session_id" not in body

    def test_build_context2_includes_session_id_when_given(self, mock_httpx_client):
        mock_httpx_client.post.return_value = self._ok_response()

        client = MemoryClient("http://localhost:8081")
        client.build_context2(
            query="q",
            sources=[SourceSpec(source="stm")],
            org_id="org1",
            user_id="user1",
            project_id="proj1",
            session_id="sess1",
        )

        body = mock_httpx_client.post.call_args[1]["json"]
        assert body["session_id"] == "sess1"

    def test_build_context2_serializes_max_tokens_when_explicit(
        self, mock_httpx_client
    ):
        mock_httpx_client.post.return_value = self._ok_response()

        client = MemoryClient("http://localhost:8081")
        client.build_context2(
            query="q",
            sources=[SourceSpec(source="semantic")],
            org_id="org1",
            user_id="user1",
            project_id="proj1",
            max_tokens=2048,
        )

        body = mock_httpx_client.post.call_args[1]["json"]
        assert body["max_tokens"] == 2048

    def test_build_context2_omits_max_tokens_when_absent(self, mock_httpx_client):
        mock_httpx_client.post.return_value = self._ok_response()

        client = MemoryClient("http://localhost:8081")
        client.build_context2(
            query="q",
            sources=[SourceSpec(source="semantic")],
            org_id="org1",
            user_id="user1",
            project_id="proj1",
        )

        body = mock_httpx_client.post.call_args[1]["json"]
        assert "max_tokens" not in body

    def test_build_context2_serializes_format_style_and_include_memories(
        self, mock_httpx_client
    ):
        mock_httpx_client.post.return_value = self._ok_response()

        client = MemoryClient("http://localhost:8081")
        client.build_context2(
            query="q",
            sources=[SourceSpec(source="semantic")],
            org_id="org1",
            user_id="user1",
            project_id="proj1",
            format_style="jinja2",
            include_memories=True,
        )

        body = mock_httpx_client.post.call_args[1]["json"]
        assert body["format_style"] == "jinja2"
        assert body["include_memories"] is True

    def test_build_context2_omits_format_style_when_absent(self, mock_httpx_client):
        mock_httpx_client.post.return_value = self._ok_response()

        client = MemoryClient("http://localhost:8081")
        client.build_context2(
            query="q",
            sources=[SourceSpec(source="semantic")],
            org_id="org1",
            user_id="user1",
            project_id="proj1",
        )

        body = mock_httpx_client.post.call_args[1]["json"]
        assert "format_style" not in body
        assert body["include_memories"] is False

    @pytest.mark.parametrize("format_style", ["jinj2", "", "markdown"])
    def test_build_context2_rejects_invalid_format_style(
        self, mock_httpx_client, format_style
    ):
        client = MemoryClient("http://localhost:8081")

        with pytest.raises(ValueError, match="^format_style must be one of:"):
            client.build_context2(
                query="q",
                sources=[SourceSpec(source="semantic")],
                org_id="org1",
                user_id="user1",
                project_id="proj1",
                format_style=format_style,
            )

        mock_httpx_client.post.assert_not_called()

    @pytest.mark.parametrize(
        "max_tokens",
        [0, -1, True, False, 1.5, float("nan"), float("inf"), float("-inf")],
    )
    def test_build_context2_rejects_invalid_max_tokens(
        self, mock_httpx_client, max_tokens
    ):
        client = MemoryClient("http://localhost:8081")

        with pytest.raises(ValueError, match="^max_tokens must be a positive integer$"):
            client.build_context2(
                query="q",
                sources=[SourceSpec(source="semantic")],
                org_id="org1",
                user_id="user1",
                project_id="proj1",
                max_tokens=max_tokens,
            )

        mock_httpx_client.post.assert_not_called()

    def test_build_context2_rejects_empty_sources(self, mock_httpx_client):
        client = MemoryClient("http://localhost:8081")

        with pytest.raises(ValueError, match="at least one SourceSpec"):
            client.build_context2(
                query="q",
                sources=[],
                org_id="org1",
                user_id="user1",
                project_id="proj1",
            )

        mock_httpx_client.post.assert_not_called()

    def test_build_context2_rejects_duplicate_source(self, mock_httpx_client):
        client = MemoryClient("http://localhost:8081")

        with pytest.raises(ValueError, match="at most once"):
            client.build_context2(
                query="q",
                sources=[
                    SourceSpec(source="semantic", mode="text"),
                    SourceSpec(source="semantic", mode="hybrid"),
                ],
                org_id="org1",
                user_id="user1",
                project_id="proj1",
            )

        mock_httpx_client.post.assert_not_called()

    @pytest.mark.parametrize("session_id", [None, "", "   "])
    def test_build_context2_rejects_stm_without_session(
        self, mock_httpx_client, session_id
    ):
        client = MemoryClient("http://localhost:8081")

        with pytest.raises(MemoryIdentityError, match="stm"):
            client.build_context2(
                query="q",
                sources=[SourceSpec(source="stm")],
                org_id="org1",
                user_id="user1",
                project_id="proj1",
                session_id=session_id,
            )

        mock_httpx_client.post.assert_not_called()


class TestContextManager:
    def test_context_manager_closes_client(self, mock_httpx_client):
        with MemoryClient("http://localhost:8081") as client:
            assert client._base_url == "http://localhost:8081"

        mock_httpx_client.close.assert_called_once()


class TestRequestBodyFields:
    """Verify that project_id, user_id, and visibility are sent correctly in request
    bodies."""

    def _ok_response(self, mock_httpx_client, data):
        resp = Mock()
        resp.json.return_value = data
        mock_httpx_client.post.return_value = resp
        mock_httpx_client.get.return_value = resp
        return resp

    def test_write_turn_includes_project_id_and_user_id(self, mock_httpx_client):
        self._ok_response(
            mock_httpx_client,
            {"id": "t1", "session_id": "s1", "turn_seq": 1, "acknowledged": True},
        )
        client = MemoryClient("http://localhost:8081")
        client.write_turn(
            session_id="s1",
            role="user",
            org_id="org1",
            user_id="user1",
            project_id="proj1",
            content="hi",
        )
        body = mock_httpx_client.post.call_args[1]["json"]
        assert body["user_id"] == "user1"
        assert body["project_id"] == "proj1"
        assert body["org_id"] == "org1"

    def test_create_semantic_includes_project_id_user_id_visibility(
        self, mock_httpx_client
    ):
        self._ok_response(
            mock_httpx_client,
            {
                "id": "m1",
                "label": "l",
                "text": "t",
                "org_id": "o",
                "user_id": "u",
                "visibility": "private",
                "has_embedding": False,
            },
        )
        client = MemoryClient("http://localhost:8081")
        client.create_semantic(
            label="l",
            text="t",
            org_id="org1",
            user_id="user1",
            project_id="proj1",
            visibility="private",
        )
        body = mock_httpx_client.post.call_args[1]["json"]
        assert body["user_id"] == "user1"
        assert body["project_id"] == "proj1"
        assert body["visibility"] == "private"
        assert body["org_id"] == "org1"

    def test_create_episodic_includes_project_id_user_id_visibility(
        self, mock_httpx_client
    ):
        self._ok_response(
            mock_httpx_client,
            {"id": "e1", "title": "t", "has_embedding": False},
        )
        client = MemoryClient("http://localhost:8081")
        client.create_episodic(
            title="t",
            content="c",
            summary_text="s",
            org_id="org1",
            user_id="user1",
            session_id="sess1",
            project_id="proj1",
            visibility="private",
        )
        body = mock_httpx_client.post.call_args[1]["json"]
        assert body["user_id"] == "user1"
        assert body["project_id"] == "proj1"
        assert body["visibility"] == "private"

    def test_create_taxonomic_includes_project_id_user_id(self, mock_httpx_client):
        self._ok_response(
            mock_httpx_client,
            {"id": "x1", "domain": "d", "term": "t", "has_embedding": False},
        )
        client = MemoryClient("http://localhost:8081")
        client.create_taxonomic(
            domain="d",
            term="t",
            definition="def",
            org_id="org1",
            user_id="user1",
            project_id="proj1",
        )
        body = mock_httpx_client.post.call_args[1]["json"]
        assert body["user_id"] == "user1"
        assert body["project_id"] == "proj1"

    def test_write_turn_forwards_metadata(self, mock_httpx_client):
        self._ok_response(
            mock_httpx_client,
            {"id": "t1", "session_id": "s1", "turn_seq": 1, "acknowledged": True},
        )
        client = MemoryClient("http://localhost:8081")
        client.write_turn(
            session_id="s1",
            role="user",
            org_id="org1",
            user_id="user1",
            project_id="proj1",
            content="hi",
            metadata={"channel": "slack"},
        )
        body = mock_httpx_client.post.call_args[1]["json"]
        assert body["metadata"] == {"channel": "slack"}

    def test_write_turn_omits_metadata_when_absent(self, mock_httpx_client):
        self._ok_response(
            mock_httpx_client,
            {"id": "t1", "session_id": "s1", "turn_seq": 1, "acknowledged": True},
        )
        client = MemoryClient("http://localhost:8081")
        client.write_turn(
            session_id="s1",
            role="user",
            org_id="org1",
            user_id="user1",
            project_id="proj1",
            content="hi",
        )
        body = mock_httpx_client.post.call_args[1]["json"]
        assert "metadata" not in body

    def test_write_turn_forwards_occurred_at(self, mock_httpx_client):
        self._ok_response(
            mock_httpx_client,
            {"id": "t1", "session_id": "s1", "turn_seq": 1, "acknowledged": True},
        )
        client = MemoryClient("http://localhost:8081")
        client.write_turn(
            session_id="s1",
            role="user",
            org_id="org1",
            user_id="user1",
            project_id="proj1",
            content="hi",
            occurred_at=datetime(
                2024, 3, 1, 15, 0, tzinfo=timezone(timedelta(hours=5, minutes=30))
            ),
        )
        body = mock_httpx_client.post.call_args[1]["json"]
        assert body["occurred_at"] == "2024-03-01T09:30:00Z"

    def test_write_turn_takes_naive_occurred_at_as_utc(self, mock_httpx_client):
        self._ok_response(
            mock_httpx_client,
            {"id": "t1", "session_id": "s1", "turn_seq": 1, "acknowledged": True},
        )
        client = MemoryClient("http://localhost:8081")
        client.write_turn(
            session_id="s1",
            role="user",
            org_id="org1",
            user_id="user1",
            project_id="proj1",
            content="hi",
            occurred_at=datetime(2024, 3, 1, 9, 30),
        )
        body = mock_httpx_client.post.call_args[1]["json"]
        assert body["occurred_at"] == "2024-03-01T09:30:00Z"

    def test_write_turn_omits_occurred_at_when_absent(self, mock_httpx_client):
        self._ok_response(
            mock_httpx_client,
            {"id": "t1", "session_id": "s1", "turn_seq": 1, "acknowledged": True},
        )
        client = MemoryClient("http://localhost:8081")
        client.write_turn(
            session_id="s1",
            role="user",
            org_id="org1",
            user_id="user1",
            project_id="proj1",
            content="hi",
        )
        body = mock_httpx_client.post.call_args[1]["json"]
        assert "occurred_at" not in body

    def test_create_taxonomic_forwards_metadata(self, mock_httpx_client):
        self._ok_response(
            mock_httpx_client,
            {"id": "x1", "domain": "d", "term": "t", "has_embedding": False},
        )
        client = MemoryClient("http://localhost:8081")
        client.create_taxonomic(
            domain="d",
            term="t",
            definition="def",
            org_id="org1",
            user_id="user1",
            project_id="proj1",
            metadata={"k": "v"},
        )
        body = mock_httpx_client.post.call_args[1]["json"]
        assert body["metadata"] == {"k": "v"}

    def test_create_procedural_forwards_metadata(self, mock_httpx_client):
        self._ok_response(
            mock_httpx_client,
            {"id": "p1", "procedure": "p", "has_embedding": False},
        )
        client = MemoryClient("http://localhost:8081")
        client.create_procedural(
            procedure="p",
            description="d",
            content="c",
            org_id="org1",
            user_id="user1",
            project_id="proj1",
            metadata={"k": "v"},
        )
        body = mock_httpx_client.post.call_args[1]["json"]
        assert body["metadata"] == {"k": "v"}

    def test_fetch_semantic_includes_project_id_user_id_visibility(
        self, mock_httpx_client
    ):
        self._ok_response(mock_httpx_client, {"memories": []})
        client = MemoryClient("http://localhost:8081")
        client.fetch_semantic_memories(
            query="q",
            org_id="org1",
            project_id="proj1",
            user_id="user1",
            visibility="private",
        )
        body = mock_httpx_client.post.call_args[1]["json"]
        assert body["user_id"] == "user1"
        assert body["project_id"] == "proj1"
        assert body["visibility"] == "private"

    def test_fetch_episodic_includes_project_id_user_id_visibility(
        self, mock_httpx_client
    ):
        self._ok_response(mock_httpx_client, {"memories": []})
        client = MemoryClient("http://localhost:8081")
        client.fetch_episodic_memories(
            query="q",
            org_id="org1",
            project_id="proj1",
            user_id="user1",
            visibility="org",
        )
        body = mock_httpx_client.post.call_args[1]["json"]
        assert body["user_id"] == "user1"
        assert body["project_id"] == "proj1"
        assert body["visibility"] == "org"

    def test_build_context_includes_project_id_user_id(self, mock_httpx_client):
        self._ok_response(mock_httpx_client, {"formatted_context": "", "metadata": {}})
        client = MemoryClient("http://localhost:8081")
        client.build_context(
            query="q",
            session_id="s1",
            org_id="org1",
            user_id="user1",
            project_id="proj1",
        )
        body = mock_httpx_client.post.call_args[1]["json"]
        assert body["user_id"] == "user1"
        assert body["project_id"] == "proj1"


class TestProceduralLookupByName:
    """Regression tests for update/delete by procedure name forwarding project_id."""

    def _ok_response(self, mock_httpx_client, data, status=200):
        mock_response = Mock()
        mock_response.status_code = status
        mock_response.json.return_value = data
        return mock_response

    def test_update_procedural_by_name_passes_project_id(self, mock_httpx_client):
        """update_procedural by name must forward project_id to get_procedural."""
        existing = {"id": "mem-1", "procedure": "my-proc"}
        updated = {"id": "mem-1", "procedure": "my-proc", "content": "new"}

        # First call: GET for get_procedural; second call: PATCH for update
        mock_httpx_client.get.return_value = self._ok_response(
            mock_httpx_client, {"entries": [existing]}
        )
        mock_httpx_client.patch.return_value = self._ok_response(
            mock_httpx_client, updated
        )

        client = MemoryClient("http://localhost:8081")
        client.update_procedural(
            "org-1",
            "proj-1",
            procedure="my-proc",
            content="new",
            user_id="user-1",
        )

        get_params = mock_httpx_client.get.call_args[1]["params"]
        assert get_params["project_id"] == "proj-1"
        assert get_params["org_id"] == "org-1"

    def test_delete_procedural_by_name_passes_project_id(self, mock_httpx_client):
        """delete_procedural by name must forward project_id to get_procedural."""
        existing = {"id": "mem-1", "procedure": "my-proc"}
        delete_result = {"deleted_count": 1, "acknowledged": True}

        mock_httpx_client.get.return_value = self._ok_response(
            mock_httpx_client, {"entries": [existing]}
        )
        mock_httpx_client.delete.return_value = self._ok_response(
            mock_httpx_client, delete_result
        )

        client = MemoryClient("http://localhost:8081")
        client.delete_procedural(
            "org-1", "proj-1", procedure="my-proc", user_id="user-1"
        )

        get_params = mock_httpx_client.get.call_args[1]["params"]
        assert get_params["project_id"] == "proj-1"
        assert get_params["org_id"] == "org-1"

        delete_params = mock_httpx_client.delete.call_args[1]["params"]
        assert delete_params["project_id"] == "proj-1"

    def test_update_procedural_by_name_forwards_identity(self, mock_httpx_client):
        """The by-name lookup must carry user_id so OE does not reject it, but
        must not filter by visibility so an update can change visibility."""
        existing = {"id": "mem-1", "procedure": "my-proc", "visibility": "private"}
        updated = {
            "id": "mem-1",
            "procedure": "my-proc",
            "content": "new",
            "visibility": "org",
        }

        mock_httpx_client.get.return_value = self._ok_response(
            mock_httpx_client, {"entries": [existing]}
        )
        mock_httpx_client.patch.return_value = self._ok_response(
            mock_httpx_client, updated
        )

        client = MemoryClient("http://localhost:8081")
        client.update_procedural(
            "org-1",
            "proj-1",
            procedure="my-proc",
            content="new",
            user_id="user-1",
            visibility="org",
        )

        get_params = mock_httpx_client.get.call_args[1]["params"]
        assert get_params["user_id"] == "user-1"
        assert "visibility" not in get_params

        patch_body = mock_httpx_client.patch.call_args[1]["json"]
        assert patch_body["user_id"] == "user-1"
        assert patch_body["visibility"] == "org"

    def test_update_procedural_with_id_skips_lookup(self, mock_httpx_client):
        """When id is supplied, no identity-less by-name GET is issued."""
        updated = {"id": "mem-1", "procedure": "my-proc", "content": "new"}
        mock_httpx_client.patch.return_value = self._ok_response(
            mock_httpx_client, updated
        )

        client = MemoryClient("http://localhost:8081")
        client.update_procedural(
            "org-1",
            "proj-1",
            id="mem-1",
            content="new",
            user_id="user-1",
            visibility="org",
        )

        mock_httpx_client.get.assert_not_called()
        patch_body = mock_httpx_client.patch.call_args[1]["json"]
        assert patch_body["user_id"] == "user-1"

    def test_update_procedural_forwards_metadata(self, mock_httpx_client):
        updated = {"id": "mem-1", "procedure": "my-proc"}
        mock_httpx_client.patch.return_value = self._ok_response(
            mock_httpx_client, updated
        )

        client = MemoryClient("http://localhost:8081")
        client.update_procedural(
            "org-1",
            "proj-1",
            id="mem-1",
            user_id="user-1",
            metadata={"k": "v"},
            idempotency_key="edit-one",
        )

        patch_body = mock_httpx_client.patch.call_args[1]["json"]
        assert patch_body["metadata"] == {"k": "v"}
        assert patch_body["idempotency_key"] == "edit-one"

    def test_update_procedural_omits_metadata_when_absent(self, mock_httpx_client):
        updated = {"id": "mem-1", "procedure": "my-proc"}
        mock_httpx_client.patch.return_value = self._ok_response(
            mock_httpx_client, updated
        )

        client = MemoryClient("http://localhost:8081")
        client.update_procedural(
            "org-1",
            "proj-1",
            id="mem-1",
            user_id="user-1",
            content="new",
        )

        patch_body = mock_httpx_client.patch.call_args[1]["json"]
        assert "metadata" not in patch_body

    def test_update_procedural_forwards_atomic_preconditions(self, mock_httpx_client):
        mock_httpx_client.patch.return_value = self._ok_response(
            mock_httpx_client, {"id": "mem-1", "procedure": "my-proc"}
        )
        client = MemoryClient("http://localhost:8081")
        client.update_procedural(
            "org-1",
            "proj-1",
            id="mem-1",
            user_id="user-1",
            visibility="org",
            if_user_id="user-1",
            if_visibility="private",
        )
        kwargs = mock_httpx_client.patch.call_args.kwargs
        assert kwargs["params"] == {"if_user_id": "user-1", "if_visibility": "private"}
        assert kwargs["json"]["user_id"] == "user-1"
        assert kwargs["json"]["visibility"] == "org"

    def test_delete_procedural_forwards_identity(self, mock_httpx_client):
        """user_id/visibility must reach both the by-name lookup GET and the
        DELETE query (the OE identity rule applies to GET and DELETE)."""
        existing = {"id": "mem-1", "procedure": "my-proc"}
        delete_result = {"deleted_count": 1, "acknowledged": True}

        mock_httpx_client.get.return_value = self._ok_response(
            mock_httpx_client, {"entries": [existing]}
        )
        mock_httpx_client.delete.return_value = self._ok_response(
            mock_httpx_client, delete_result
        )

        client = MemoryClient("http://localhost:8081")
        client.delete_procedural(
            "org-1",
            "proj-1",
            procedure="my-proc",
            user_id="user-1",
            visibility="org",
        )

        get_params = mock_httpx_client.get.call_args[1]["params"]
        assert get_params["user_id"] == "user-1"
        assert get_params["visibility"] == "org"

        delete_params = mock_httpx_client.delete.call_args[1]["params"]
        assert delete_params["user_id"] == "user-1"
        assert delete_params["visibility"] == "org"

    def test_update_procedural_requires_user_id(self, mock_httpx_client):
        """Writes without user_id are rejected client-side: they would reach
        memory-server with no identity for the OE write policy to check."""
        client = MemoryClient("http://localhost:8081")
        with pytest.raises(ValueError, match="user_id"):
            client.update_procedural("org-1", "proj-1", id="mem-1", content="new")

        mock_httpx_client.get.assert_not_called()
        mock_httpx_client.patch.assert_not_called()

    def test_delete_procedural_requires_user_id(self, mock_httpx_client):
        client = MemoryClient("http://localhost:8081")
        with pytest.raises(ValueError, match="user_id"):
            client.delete_procedural("org-1", "proj-1", id="mem-1")

        mock_httpx_client.get.assert_not_called()
        mock_httpx_client.delete.assert_not_called()

    def test_update_procedural_by_name_not_found_raises(self, mock_httpx_client):
        """A name that resolves to nothing must raise, never PATCH."""
        mock_httpx_client.get.return_value = self._ok_response(
            mock_httpx_client, {"entries": []}
        )

        client = MemoryClient("http://localhost:8081")
        with pytest.raises(ValueError, match="not found"):
            client.update_procedural(
                "org-1", "proj-1", procedure="ghost", content="new", user_id="user-1"
            )

        mock_httpx_client.patch.assert_not_called()

    def test_delete_procedural_by_name_not_found_raises(self, mock_httpx_client):
        """A name that resolves to nothing must raise, never DELETE."""
        mock_httpx_client.get.return_value = self._ok_response(
            mock_httpx_client, {"entries": []}
        )

        client = MemoryClient("http://localhost:8081")
        with pytest.raises(ValueError, match="not found"):
            client.delete_procedural(
                "org-1", "proj-1", procedure="ghost", user_id="user-1"
            )

        mock_httpx_client.delete.assert_not_called()


class TestMemoryIdUrlEncoding:
    """Memory ids must be URL-encoded in path segments so '?', '#', and '../'
    cannot forge requests to other endpoints."""

    def _ok_response(self, data, status=200):
        mock_response = Mock()
        mock_response.status_code = status
        mock_response.json.return_value = data
        return mock_response

    def test_get_semantic_encodes_query_and_fragment_in_id(self, mock_httpx_client):
        mock_httpx_client.get.return_value = self._ok_response({"id": "mem-1"})

        client = MemoryClient("http://localhost:8081")
        client.get_semantic("org-1", "proj-1", id="fake-id?org_id=evil#frag")

        url = mock_httpx_client.get.call_args[0][0]
        assert url == (
            "http://localhost:8081/api/v1/memory/semantic/"
            "fake-id%3Forg_id%3Devil%23frag"
        )
        # Tenant scoping stays in the query dict, not swallowed by the id.
        params = mock_httpx_client.get.call_args[1]["params"]
        assert params["org_id"] == "org-1"
        assert params["project_id"] == "proj-1"

    def test_get_procedural_encodes_query_and_fragment_in_id(self, mock_httpx_client):
        mock_httpx_client.get.return_value = self._ok_response({"id": "mem-1"})

        client = MemoryClient("http://localhost:8081")
        client.get_procedural("org-1", "proj-1", id="fake-id?org_id=evil#frag")

        url = mock_httpx_client.get.call_args[0][0]
        assert url == (
            "http://localhost:8081/api/v1/memory/procedural/"
            "fake-id%3Forg_id%3Devil%23frag"
        )

    def test_update_semantic_encodes_server_derived_id(self, mock_httpx_client):
        mock_httpx_client.get.return_value = self._ok_response(
            {"entries": [{"id": "../../evil", "label": "api-docs"}]}
        )
        mock_httpx_client.patch.return_value = self._ok_response({"id": "x"})

        client = MemoryClient("http://localhost:8081")
        client.update_semantic("org-1", "proj-1", label="api-docs", text="new")

        url = mock_httpx_client.patch.call_args[0][0]
        assert url == "http://localhost:8081/api/v1/memory/semantic/..%2F..%2Fevil"

    def test_update_procedural_encodes_traversal_id(self, mock_httpx_client):
        mock_httpx_client.patch.return_value = self._ok_response({"id": "x"})

        client = MemoryClient("http://localhost:8081")
        client.update_procedural(
            "org-1", "proj-1", id="../../admin/endpoint", user_id="user-1"
        )

        url = mock_httpx_client.patch.call_args[0][0]
        assert url == (
            "http://localhost:8081/api/v1/memory/procedural/..%2F..%2Fadmin%2Fendpoint"
        )

    def test_delete_procedural_encodes_traversal_id(self, mock_httpx_client):
        mock_httpx_client.delete.return_value = self._ok_response(
            {"deleted_count": 1, "acknowledged": True}
        )

        client = MemoryClient("http://localhost:8081")
        client.delete_procedural(
            "org-1", "proj-1", id="../../admin/endpoint", user_id="user-1"
        )

        url = mock_httpx_client.delete.call_args[0][0]
        assert url == (
            "http://localhost:8081/api/v1/memory/procedural/..%2F..%2Fadmin%2Fendpoint"
        )

    @pytest.mark.parametrize("bad_id", [".", ".."])
    def test_bare_dot_segment_ids_rejected_before_any_request(
        self, mock_httpx_client, bad_id
    ):
        """quote() leaves dots untouched, so '.'/'..' would survive encoding
        and collapse into a parent-path rewrite — refuse them."""
        client = MemoryClient("http://localhost:8081")

        with pytest.raises(ValueError, match="bare dot segment"):
            client.get_semantic("org-1", "proj-1", id=bad_id)
        with pytest.raises(ValueError, match="bare dot segment"):
            client.get_procedural("org-1", "proj-1", id=bad_id)
        with pytest.raises(ValueError, match="bare dot segment"):
            client.delete_procedural("org-1", "proj-1", id=bad_id, user_id="user-1")

        mock_httpx_client.get.assert_not_called()
        mock_httpx_client.delete.assert_not_called()


@pytest.mark.parametrize("include_history", [False, True])
def test_procedural_client_forwards_history(mock_httpx_client, include_history):
    response = Mock(status_code=200)
    response.json.return_value = {"memories": []}
    mock_httpx_client.post.return_value = response
    client = MemoryClient("http://localhost:8081")
    client.fetch_procedural_memories(
        "q", "o", "p", user_id="u", include_history=include_history
    )
    body = mock_httpx_client.post.call_args.kwargs["json"]
    assert body["include_history"] is include_history
    assert (body["org_id"], body["project_id"], body["user_id"]) == ("o", "p", "u")


@pytest.mark.parametrize("include_history", [False, True])
def test_discover_procedures_client_forwards_history_opt_in(
    mock_httpx_client, include_history
):
    response = Mock(status_code=200)
    response.json.return_value = {
        "memories": [
            {
                "id": "proc-1",
                "content": "step body",
                "similarity_score": 0.88,
                "timestamp": "2026-06-11T00:00:00Z",
                "metadata": {
                    "procedure": "deploy-app",
                    "version": 2,
                    "is_latest": False,
                    "memory_lineage_id": "lineage-1",
                },
            }
        ]
    }
    mock_httpx_client.post.return_value = response
    client = MemoryClient("http://localhost:8081")
    rows = client.discover_procedures(
        "q", "o", "p", user_id="u", include_history=include_history
    )
    body = mock_httpx_client.post.call_args.kwargs["json"]
    assert ("include_history" in body) is include_history
    if include_history:
        assert body["include_history"] is True
    assert rows[0]["id"] == "proc-1"
    assert rows[0]["version"] == 2
    assert rows[0]["is_latest"] is False
    assert rows[0]["memory_lineage_id"] == "lineage-1"


_CLIENT_FILTERED_READS = {
    "semantic": lambda c, **kw: c.fetch_semantic_memories("q", "o", "p", **kw),
    "episodic": lambda c, **kw: c.fetch_episodic_memories("q", "o", "p", **kw),
    "procedural": lambda c, **kw: c.discover_procedures("q", "o", "p", **kw),
    "context": lambda c, **kw: c.build_context(
        query="q", session_id="s", org_id="o", user_id="u", project_id="p", **kw
    ),
}


@pytest.mark.parametrize(
    "read", _CLIENT_FILTERED_READS.values(), ids=_CLIENT_FILTERED_READS.keys()
)
def test_client_read_sends_filter_keys_only_when_given(mock_httpx_client, read):
    response = Mock(status_code=200)
    response.json.return_value = {
        "memories": [],
        "formatted_context": "c",
        "metadata": {},
    }
    mock_httpx_client.post.return_value = response
    client = MemoryClient("http://localhost:8081")

    read(client)
    unfiltered = mock_httpx_client.post.call_args.kwargs["json"]
    read(client, metadata_filter={"metadata.product": "apple"}, include_unset=True)
    filtered = mock_httpx_client.post.call_args.kwargs["json"]

    assert "metadata_filter" not in unfiltered
    assert "include_unset" not in unfiltered
    assert filtered["metadata_filter"] == {"metadata.product": "apple"}
    assert filtered["include_unset"] is True


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(201, text="<html>proxy page</html>"),
        httpx.Response(201, json=None),
        httpx.Response(201, json={"unexpected": True}),
    ],
    ids=["non-JSON", "null", "missing fields"],
)
def test_malformed_success_body_raises_server_error(response):
    client = MemoryClient(
        "http://memory", transport=httpx.MockTransport(lambda _: response)
    )

    with pytest.raises(MemoryServerError, match="malformed write_turn response"):
        client.write_turn(
            session_id="s",
            role="user",
            content="hi",
            org_id="o",
            user_id="u",
            project_id="p",
        )


def _client_answering(body):
    return MemoryClient(
        "http://memory",
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json=body)),
    )


# (client call that reads a collection, the collection's key, its valid item,
#  the result for an empty collection)
COLLECTION_CALLS = [
    (
        lambda c: c.fetch_semantic_memories(query="q", org_id="o", project_id="p"),
        "memories",
        {},
        [],
    ),
    (
        lambda c: c.fetch_episodic_memories(query="q", org_id="o", project_id="p"),
        "memories",
        {},
        [],
    ),
    (
        lambda c: c.fetch_taxonomic_memories(query="q", org_id="o", project_id="p"),
        "memories",
        {},
        [],
    ),
    (
        lambda c: c.fetch_procedural_memories(query="q", org_id="o", project_id="p"),
        "memories",
        {},
        [],
    ),
    (
        lambda c: c.discover_procedures(query="q", org_id="o", project_id="p"),
        "memories",
        {},
        [],
    ),
    (lambda c: c.list_episodic(org_id="o", project_id="p"), "entries", {}, []),
    (lambda c: c.get_distinct_domains(org_id="o", project_id="p"), "domains", "d", []),
    (
        lambda c: c.get_semantic(org_id="o", project_id="p", label="l"),
        "entries",
        {},
        None,
    ),
    (
        lambda c: c.get_taxonomic(org_id="o", project_id="p", domain="d"),
        "entries",
        {},
        None,
    ),
    (
        lambda c: c.get_procedural(org_id="o", project_id="p", procedure="x"),
        "entries",
        {},
        None,
    ),
]
COLLECTION_IDS = [
    "search semantic",
    "search episodic",
    "search taxonomic",
    "search procedural",
    "discover procedures",
    "list episodic",
    "list domains",
    "lookup semantic by label",
    "lookup taxonomic",
    "lookup procedure by name",
]


@pytest.mark.parametrize(
    ("call", "key", "item", "empty"), COLLECTION_CALLS, ids=COLLECTION_IDS
)
@pytest.mark.parametrize(
    "malformed", ["not an object", "missing", "null", "not a list", "bad item"]
)
def test_malformed_collection_raises_server_error(call, key, item, empty, malformed):
    # A malformed success body must not read as "no results" or "not found".
    body = {
        "not an object": ["unexpected"],
        "missing": {"count": 0},
        "null": {key: None},
        "not a list": {key: {}},
        "bad item": {key: [1]},
    }[malformed]

    with pytest.raises(MemoryServerError):
        call(_client_answering(body))


@pytest.mark.parametrize(
    ("call", "key", "item", "empty"), COLLECTION_CALLS, ids=COLLECTION_IDS
)
def test_empty_collection_is_a_normal_result(call, key, item, empty):
    assert call(_client_answering({key: []})) == empty


@pytest.mark.parametrize(
    "call",
    [
        lambda c: c.get_semantic(org_id="o", project_id="p", id="1"),
        lambda c: c.get_procedural(org_id="o", project_id="p", id="1"),
    ],
    ids=["semantic by id", "procedure by id"],
)
def test_lookup_by_id_rejects_a_body_that_is_not_a_record(call):
    with pytest.raises(MemoryServerError):
        call(_client_answering(["unexpected"]))
    assert call(_client_answering({"id": "1"})) == {"id": "1"}


@pytest.mark.parametrize("kind", ["semantic", "procedural"])
@pytest.mark.parametrize("status", [200, 403, 404, 409, 422])
def test_withdraw_memory_preserves_scope_result_and_failures(kind, status):
    import httpx

    result = {
        "_id": "retired",
        "memory_lineage_id": "lineage",
        "version": 3,
        "is_latest": False,
        "lineage_status": "withdrawn",
        "withdrawn_at": "2026-01-01T00:00:00Z",
        "previous_version_id": "prior",
    }
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(status, json=result)

    with MemoryClient(
        "https://memory.test", transport=httpx.MockTransport(handler)
    ) as client:
        method = getattr(client, "withdraw_" + kind)
        if status == 200:
            assert (
                method(
                    "org",
                    "project",
                    "latest?foreign",
                    if_user_id="owner",
                    if_visibility="shared",
                )
                == result
            )
        else:
            from agent_engine_sdk_memory.errors import (
                MemoryAPIError,
                MemoryAuthError,
                MemoryBadRequestError,
            )

            expected = MemoryAuthError if status == 403 else MemoryBadRequestError
            with pytest.raises(MemoryAPIError) as exc:
                method(
                    "org",
                    "project",
                    "latest?foreign",
                    if_user_id="owner",
                    if_visibility="shared",
                )
            assert isinstance(exc.value, expected)
            assert exc.value.status == status
    request = requests[0]
    assert request.method == "POST"
    assert json.loads(request.content)["user_id"] == "owner"
    assert json.loads(request.content)["visibility"] == "shared"
    assert (
        request.url.raw_path.split(b"?")[0]
        == f"/api/v1/memory/{kind}/latest%3Fforeign/withdraw".encode()
    )
    assert dict(request.url.params) == {
        "org_id": "org",
        "project_id": "project",
        "if_user_id": "owner",
        "user_id": "owner",
        "if_visibility": "shared",
    }


@pytest.mark.parametrize("kind", ["semantic", "procedural"])
@pytest.mark.parametrize("memory_id", [".", ".."])
def test_withdraw_memory_rejects_dot_segments(kind, memory_id, mock_httpx_client):
    client = MemoryClient("https://memory.test")
    with pytest.raises(ValueError):
        getattr(client, "withdraw_" + kind)("org", "project", memory_id)
    mock_httpx_client.post.assert_not_called()


@pytest.mark.parametrize("kind", ["semantic", "procedural"])
def test_withdraw_memory_maps_transport_and_malformed_body_errors(kind):
    import httpx
    from agent_engine_sdk_memory.errors import MemoryConnectionError, MemoryServerError

    def fail_transport(_request):
        raise httpx.ConnectError("connection refused")

    with MemoryClient(
        "https://memory.test", transport=httpx.MockTransport(fail_transport)
    ) as client:
        with pytest.raises(MemoryConnectionError):
            getattr(client, "withdraw_" + kind)("org", "project", "mem-1")

    def malformed_body(_request):
        return httpx.Response(200, content=b"not-json")

    with MemoryClient(
        "https://memory.test", transport=httpx.MockTransport(malformed_body)
    ) as client:
        with pytest.raises(MemoryServerError):
            getattr(client, "withdraw_" + kind)("org", "project", "mem-1")

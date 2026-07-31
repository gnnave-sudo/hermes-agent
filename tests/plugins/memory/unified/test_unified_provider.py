"""Tests for the Unified Memory Tree provider plugin."""

import json
import os
from unittest.mock import MagicMock, patch

import pytest


class TestUnifiedProvider:
    def test_provider_is_discovered(self):
        from plugins.memory import discover_memory_providers

        names = {name for name, _, _ in discover_memory_providers()}
        assert "unified" in names

    def test_is_available_requires_api_key(self):
        from plugins.memory.unified import UnifiedMemoryProvider

        provider = UnifiedMemoryProvider()
        with patch.dict(os.environ, {"UNIFIED_API_KEY": "test-key"}, clear=False):
            assert provider.is_available() is True

    def test_is_available_false_without_key(self):
        from plugins.memory.unified import UnifiedMemoryProvider

        provider = UnifiedMemoryProvider()
        with patch.dict(os.environ, {}, clear=True):
            assert provider.is_available() is False

    def test_tool_schemas(self):
        from plugins.memory.unified import UnifiedMemoryProvider

        provider = UnifiedMemoryProvider()
        schemas = provider.get_tool_schemas()
        names = {s["name"] for s in schemas}
        assert names == {"unified_search", "unified_add", "unified_list"}

    def test_handle_tool_call_add(self):
        from plugins.memory.unified import UnifiedMemoryProvider

        provider = UnifiedMemoryProvider()
        provider._client = MagicMock()
        provider._client.post.return_value = MagicMock(
            raise_for_status=MagicMock(),
            json=MagicMock(return_value={"chunk_count": 1}),
        )
        result = provider.handle_tool_call(
            "unified_add", {"content": "test fact", "title": "Test"}
        )
        data = json.loads(result)
        assert data["result"] == "Stored."

    def test_handle_tool_call_search(self):
        from plugins.memory.unified import UnifiedMemoryProvider

        provider = UnifiedMemoryProvider()
        provider._client = MagicMock()
        provider._client.post.return_value = MagicMock(
            raise_for_status=MagicMock(),
            json=MagicMock(
                return_value={
                    "results": [
                        {
                            "chunk_id": "abc123",
                            "title": "Result",
                            "snippet": "snippet text",
                            "score": 0.9,
                        }
                    ]
                }
            ),
        )
        result = provider.handle_tool_call("unified_search", {"query": "test"})
        data = json.loads(result)
        assert data["count"] == 1
        assert data["results"][0]["chunk_id"] == "abc123"

    def test_handle_tool_call_list(self):
        from plugins.memory.unified import UnifiedMemoryProvider

        provider = UnifiedMemoryProvider()
        provider._client = MagicMock()
        provider._client.get.return_value = MagicMock(
            raise_for_status=MagicMock(),
            json=MagicMock(return_value={"items": [{"id": "abc", "title": "T", "body": "body"}]}),
        )
        result = provider.handle_tool_call("unified_list", {"limit": 5})
        data = json.loads(result)
        assert data["count"] == 1
        assert data["results"][0]["chunk_id"] == "abc"

"""Tests for ClaudeCodeAgent construction and configuration."""

import asyncio
from unittest.mock import AsyncMock

from agent_server.agent import ClaudeCodeAgent


def _make_dummy_registry():
    """Create a minimal tool registry for testing without Databricks deps."""
    async def noop(**kwargs):
        return '{"ok": true}'

    return {
        "bash": noop,
        "read_file": noop,
    }


def _make_agent(**overrides):
    """Construct a ClaudeCodeAgent with test defaults."""
    defaults = {
        "tool_registry": _make_dummy_registry(),
        "tool_schemas": [],
        "system_prompt": "You are a test agent.",
        "llm_endpoint": "test-endpoint",
    }
    defaults.update(overrides)
    return ClaudeCodeAgent(**defaults)


class TestAgentConstruction:
    def test_basic_construction(self):
        agent = _make_agent()
        assert agent.system_prompt == "You are a test agent."
        assert agent.llm_endpoint == "test-endpoint"
        assert agent.tool_registry is not None
        assert agent.skill_loader is not None
        assert agent.context_manager is not None

    def test_default_max_iterations(self):
        agent = _make_agent()
        assert agent.max_iterations == 20

    def test_custom_max_iterations(self):
        agent = _make_agent(max_iterations=5)
        assert agent.max_iterations == 5

    def test_context_manager_config(self):
        agent = _make_agent(context_config={
            "max_tokens": 100_000,
            "summarize_threshold": 80_000,
        })
        assert agent.context_manager.max_tokens == 100_000
        assert agent.context_manager.summarize_threshold == 80_000

    def test_tool_registry_has_expected_tools(self):
        agent = _make_agent()
        assert "bash" in agent.tool_registry
        assert "read_file" in agent.tool_registry

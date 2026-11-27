"""Tests for the tool registry and schema generation."""

import asyncio
import inspect

from agent_server.tools import TOOL_REGISTRY, _TOOL_METADATA, get_tool_schemas
from agent_server.tools.bash_tool import bash
from agent_server.tools.file_tools import list_files, read_file, write_file
from agent_server.tools.memory_tools import memory_read, memory_search, memory_write

# The 7 local tools that are always available without Databricks config
LOCAL_TOOL_NAMES = {
    "bash",
    "read_file",
    "write_file",
    "list_files",
    "memory_read",
    "memory_write",
    "memory_search",
}

ALL_TOOL_NAMES = LOCAL_TOOL_NAMES | {
    "company_info",
    "sec_search",
    "financial_query",
    "web_search",
}


class TestToolRegistry:
    def test_local_tools_present(self):
        """All 7 local tools should be in the registry without Databricks deps."""
        for name in LOCAL_TOOL_NAMES:
            assert name in TOOL_REGISTRY, f"Missing local tool: {name}"

    def test_metadata_covers_all_tools(self):
        """Metadata should have entries for all 11 tools."""
        assert set(_TOOL_METADATA.keys()) == ALL_TOOL_NAMES

    def test_all_local_tools_are_async(self):
        """Every local tool function must be an async function."""
        for name in LOCAL_TOOL_NAMES:
            fn = TOOL_REGISTRY[name]
            assert inspect.iscoroutinefunction(fn), f"{name} is not async"


class TestToolSchemas:
    def test_schemas_valid_openai_format(self):
        """Each schema should follow the OpenAI function-calling structure."""
        schemas = get_tool_schemas()
        assert len(schemas) == 11

        for schema in schemas:
            assert schema["type"] == "function"
            func = schema["function"]
            assert "name" in func
            assert "description" in func
            assert "parameters" in func
            params = func["parameters"]
            assert params["type"] == "object"
            assert "properties" in params

    def test_schema_names_match_metadata(self):
        """Schema names should match the metadata keys."""
        schemas = get_tool_schemas()
        schema_names = {s["function"]["name"] for s in schemas}
        assert schema_names == ALL_TOOL_NAMES

    def test_bash_schema_has_command_required(self):
        """The bash tool should require a 'command' parameter."""
        schemas = get_tool_schemas()
        bash_schema = next(s for s in schemas if s["function"]["name"] == "bash")
        assert "command" in bash_schema["function"]["parameters"]["properties"]
        assert "command" in bash_schema["function"]["parameters"]["required"]

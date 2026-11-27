"""Unit tests for tools module — no Databricks connectivity required."""

from agent_server.tools import TOOL_REGISTRY, get_tool_schemas, get_claude_tool_definitions


EXPECTED_TOOL_NAMES = {"company_info", "sec_search", "financial_query", "web_search"}


def test_tool_registry_has_all_tools():
    """Verify all 4 tools are registered in TOOL_REGISTRY."""
    assert set(TOOL_REGISTRY.keys()) == EXPECTED_TOOL_NAMES
    assert len(TOOL_REGISTRY) == 4


def test_get_tool_schemas_returns_openai_format():
    """Verify schemas follow OpenAI function-calling format."""
    schemas = get_tool_schemas()
    assert len(schemas) == 4

    for schema in schemas:
        assert "type" in schema
        assert schema["type"] == "function"
        assert "function" in schema

        func = schema["function"]
        assert "name" in func
        assert "description" in func
        assert "parameters" in func
        assert func["parameters"]["type"] == "object"
        assert "properties" in func["parameters"]


def test_get_claude_tool_definitions_returns_native_format():
    """Verify Claude native tool definitions use input_schema (not parameters)."""
    definitions = get_claude_tool_definitions()
    assert len(definitions) == 4

    for defn in definitions:
        assert "name" in defn
        assert "description" in defn
        assert "input_schema" in defn
        assert "type" not in defn  # No "type": "function" wrapper
        assert defn["input_schema"]["type"] == "object"
        assert "properties" in defn["input_schema"]


def test_openai_and_claude_schemas_match():
    """Verify that OpenAI and Claude formats define the same tools with same properties."""
    openai_schemas = get_tool_schemas()
    claude_defs = get_claude_tool_definitions()

    openai_names = {s["function"]["name"] for s in openai_schemas}
    claude_names = {d["name"] for d in claude_defs}
    assert openai_names == claude_names

    # Properties should be identical between formats
    for oai in openai_schemas:
        name = oai["function"]["name"]
        claude = next(d for d in claude_defs if d["name"] == name)
        assert oai["function"]["parameters"]["properties"] == claude["input_schema"]["properties"]
        assert oai["function"]["parameters"]["required"] == claude["input_schema"]["required"]


def test_company_info_schema_has_required_ticker():
    """Verify that 'ticker' is a required parameter for company_info."""
    schemas = get_tool_schemas()
    company_info_schema = next(
        s for s in schemas if s["function"]["name"] == "company_info"
    )
    params = company_info_schema["function"]["parameters"]

    assert "ticker" in params["properties"]
    assert "ticker" in params["required"]


def test_sec_search_schema_has_optional_filters():
    """Verify that ticker and year are optional (not required) for sec_search."""
    schemas = get_tool_schemas()
    sec_search_schema = next(
        s for s in schemas if s["function"]["name"] == "sec_search"
    )
    params = sec_search_schema["function"]["parameters"]

    assert "query" in params["required"]
    assert "ticker" in params["properties"]
    assert "year" in params["properties"]
    assert "ticker" not in params["required"]
    assert "year" not in params["required"]


def test_tool_names_match_registry_and_schemas():
    """Verify that tool names are consistent between TOOL_REGISTRY and schemas."""
    registry_names = set(TOOL_REGISTRY.keys())
    schema_names = {s["function"]["name"] for s in get_tool_schemas()}

    assert registry_names == schema_names

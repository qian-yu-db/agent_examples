"""Unit tests for tools module — no Databricks connectivity required."""

from agent_server.tools import TOOL_REGISTRY, get_tool_schemas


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

    # query should be required
    assert "query" in params["required"]

    # ticker and year should be present but NOT required
    assert "ticker" in params["properties"]
    assert "year" in params["properties"]
    assert "ticker" not in params["required"]
    assert "year" not in params["required"]


def test_tool_names_match_registry_and_schemas():
    """Verify that tool names are consistent between TOOL_REGISTRY and schemas."""
    registry_names = set(TOOL_REGISTRY.keys())
    schema_names = {s["function"]["name"] for s in get_tool_schemas()}

    assert registry_names == schema_names

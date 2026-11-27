"""Unit tests for PlainPythonAgent.

These tests do NOT require Databricks connectivity.  They inject mock tools
and a mock system prompt so we can verify agent construction, configuration
defaults, and the core loop contract without any external dependencies.
"""

import json
import pytest

# ---------------------------------------------------------------------------
# Mock tools — simple functions that return canned JSON
# ---------------------------------------------------------------------------


async def mock_company_info(ticker: str, search_type: str = "ticker") -> str:
    return json.dumps({"ticker": ticker, "search_type": search_type, "name": "Mock Corp"})


async def mock_sec_search(query: str, ticker: str = None, year: str = None) -> str:
    return json.dumps({"query": query, "ticker": ticker, "year": year, "results": []})


async def mock_financial_query(query: str) -> str:
    return json.dumps({"query": query, "revenue": 1_000_000})


async def mock_web_search(query: str) -> str:
    return json.dumps({"query": query, "articles": []})


MOCK_REGISTRY = {
    "company_info": mock_company_info,
    "sec_search": mock_sec_search,
    "financial_query": mock_financial_query,
    "web_search": mock_web_search,
}

MOCK_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "company_info",
            "description": "Look up S&P 500 company information by ticker or sector.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ticker": {"type": "string", "description": "Stock ticker symbol."},
                    "search_type": {
                        "type": "string",
                        "description": "Search type: 'ticker' or 'sector'.",
                        "default": "ticker",
                    },
                },
                "required": ["ticker"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "sec_search",
            "description": "Search SEC 10-K filings.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query."},
                    "ticker": {"type": "string", "description": "Ticker filter (lowercase)."},
                    "year": {"type": "string", "description": "Year filter."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "financial_query",
            "description": "Query structured financial statement data.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Financial question."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web for recent company news.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Web search query."},
                },
                "required": ["query"],
            },
        },
    },
]

MOCK_SYSTEM_PROMPT = (
    "You are an expert equity research assistant. "
    "Use the available tools to answer questions about S&P 500 companies."
)


def _make_agent(**overrides):
    """Helper: create a PlainPythonAgent with mock dependencies."""
    from agent_server.agent import PlainPythonAgent

    defaults = {
        "tool_registry": MOCK_REGISTRY,
        "tool_schemas": MOCK_SCHEMAS,
        "system_prompt": MOCK_SYSTEM_PROMPT,
        "llm_endpoint": "mock-endpoint",
    }
    defaults.update(overrides)
    return PlainPythonAgent(**defaults)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestAgentConstruction:
    """Tests that verify agent initialization and configuration."""

    def test_agent_has_system_prompt(self):
        """System prompt should mention equity research (case-insensitive)."""
        agent = _make_agent()
        assert "equity research" in agent.system_prompt.lower()

    def test_agent_has_tools(self):
        """Agent should have exactly 4 tool schemas."""
        agent = _make_agent()
        assert len(agent.tool_schemas) == 4

    def test_agent_max_iterations_default(self):
        """Default max_iterations should be 10."""
        agent = _make_agent()
        assert agent.max_iterations == 10

    def test_agent_custom_max_iterations(self):
        """Agent should accept a custom max_iterations value."""
        agent = _make_agent(max_iterations=5)
        assert agent.max_iterations == 5

    def test_agent_accepts_mock_tools(self):
        """Agent should instantiate with injected mock registry and schemas."""
        agent = _make_agent()
        assert set(agent.tool_registry.keys()) == {
            "company_info",
            "sec_search",
            "financial_query",
            "web_search",
        }
        assert agent.llm_endpoint == "mock-endpoint"


class TestAgentToolRegistry:
    """Tests that verify the tool registry contract."""

    def test_all_tools_are_callable(self):
        """Every function in the registry should be callable."""
        agent = _make_agent()
        for name, fn in agent.tool_registry.items():
            assert callable(fn), f"Tool '{name}' is not callable"

    def test_tool_schemas_match_registry(self):
        """Every schema name should have a matching registry entry."""
        agent = _make_agent()
        schema_names = {s["function"]["name"] for s in agent.tool_schemas}
        registry_names = set(agent.tool_registry.keys())
        assert schema_names == registry_names

    def test_tool_schemas_have_required_fields(self):
        """Each tool schema must have type, function.name, function.description, function.parameters."""
        agent = _make_agent()
        for schema in agent.tool_schemas:
            assert schema["type"] == "function"
            fn = schema["function"]
            assert "name" in fn
            assert "description" in fn
            assert "parameters" in fn
            assert fn["parameters"]["type"] == "object"


class TestAgentLoop:
    """Tests that verify the core loop logic (with mocked LLM client)."""

    @pytest.mark.asyncio
    async def test_direct_response_no_tool_calls(self):
        """When the LLM returns no tool_calls, the agent returns the content directly."""
        agent = _make_agent()

        # Mock the LLM client to return a simple response with no tool_calls
        class MockMessage:
            content = "Apple Inc. is a technology company."
            tool_calls = None

        class MockChoice:
            message = MockMessage()

        class MockResponse:
            choices = [MockChoice()]

        class MockClient:
            class chat:
                class completions:
                    @staticmethod
                    def create(**kwargs):
                        return MockResponse()

        agent._client = MockClient()

        result = await agent.run([{"role": "user", "content": "Tell me about AAPL"}])
        assert result == "Apple Inc. is a technology company."

    @pytest.mark.asyncio
    async def test_tool_call_then_response(self):
        """When the LLM makes a tool_call, the agent executes it and feeds results back."""
        agent = _make_agent()

        call_count = 0

        class MockToolCall:
            id = "call_001"

            class function:
                name = "company_info"
                arguments = '{"ticker": "AAPL"}'

        class MockAssistantWithTools:
            content = None
            tool_calls = [MockToolCall()]

        class MockAssistantFinal:
            content = "Based on the data, Apple is in the technology sector."
            tool_calls = None

        class MockClient:
            class chat:
                class completions:
                    @staticmethod
                    def create(**kwargs):
                        nonlocal call_count
                        call_count += 1

                        class MockChoice:
                            pass

                        choice = MockChoice()
                        if call_count == 1:
                            choice.message = MockAssistantWithTools()
                        else:
                            choice.message = MockAssistantFinal()

                        class MockResponse:
                            choices = [choice]

                        return MockResponse()

        agent._client = MockClient()

        result = await agent.run([{"role": "user", "content": "What sector is AAPL in?"}])
        assert "Apple" in result
        assert call_count == 2  # One for tool_calls, one for final response

    @pytest.mark.asyncio
    async def test_unknown_tool_returns_error(self):
        """If the LLM calls a tool not in the registry, it gets an error result."""
        agent = _make_agent()

        call_count = 0

        class MockToolCall:
            id = "call_999"

            class function:
                name = "nonexistent_tool"
                arguments = "{}"

        class MockAssistantWithTools:
            content = None
            tool_calls = [MockToolCall()]

        class MockAssistantFinal:
            content = "I could not find that tool."
            tool_calls = None

        class MockClient:
            class chat:
                class completions:
                    @staticmethod
                    def create(**kwargs):
                        nonlocal call_count
                        call_count += 1

                        class MockChoice:
                            pass

                        choice = MockChoice()
                        if call_count == 1:
                            choice.message = MockAssistantWithTools()
                        else:
                            choice.message = MockAssistantFinal()

                        class MockResponse:
                            choices = [choice]

                        return MockResponse()

        agent._client = MockClient()

        result = await agent.run([{"role": "user", "content": "Do something impossible"}])
        assert result == "I could not find that tool."

    @pytest.mark.asyncio
    async def test_max_iterations_reached(self):
        """When the LLM always returns tool_calls, we hit max_iterations and get fallback text."""
        agent = _make_agent(max_iterations=2)

        class MockToolCall:
            id = "call_loop"

            class function:
                name = "web_search"
                arguments = '{"query": "loop forever"}'

        class MockAssistantAlwaysTools:
            content = None
            tool_calls = [MockToolCall()]

        class MockClient:
            class chat:
                class completions:
                    @staticmethod
                    def create(**kwargs):
                        class MockChoice:
                            message = MockAssistantAlwaysTools()

                        class MockResponse:
                            choices = [MockChoice()]

                        return MockResponse()

        agent._client = MockClient()

        result = await agent.run([{"role": "user", "content": "Keep searching"}])
        assert "maximum" in result.lower()

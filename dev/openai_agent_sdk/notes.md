# OpenAI Agent SDK with Unity Catalog Functions

## Overview

This directory contains implementations for using Unity Catalog (UC) functions as tools with OpenAI's Agent SDK, providing intelligent query capabilities for SP500 company data.


## Recommended Approach: OpenAI Function Calling

### Why Use OpenAI SDK Instead of RunContextWrapper?

**✅ Use OpenAI SDK Function Calling for:**
- Stateless SQL queries (like UC functions)
- Simple parameter passing
- Built-in retry logic
- Native OpenAI integration
- Clean error handling

**❌ When to Use RunContextWrapper (NOT needed here):**
- Functions requiring runtime context (auth tokens, sessions)
- Stateful operations needing cleanup
- Resource management scenarios
- Complex initialization/teardown requirements

UC functions are stateless SQL queries, so RunContextWrapper adds unnecessary complexity.

## Implementation Pattern

### 1. Define UC Functions in SQL
```python
spark.sql(f"""
CREATE OR REPLACE FUNCTION {catalog}.{schema}.search_by_ticker (
    ticker_symbol STRING
)
RETURNS TABLE(...)
RETURN
SELECT * FROM sp500_company_entities
WHERE symbol = ticker_symbol
""")
```

### 2. Create OpenAI Function Definitions
```python
tools = [
    {
        "type": "function",
        "function": {
            "name": "search_company_by_ticker",
            "description": "Search by ticker symbol",
            "parameters": {
                "type": "object",
                "properties": {
                    "ticker": {"type": "string"}
                },
                "required": ["ticker"]
            }
        }
    }
]
```

### 3. Execute Functions
```python
def execute_function(name: str, arguments: dict):
    if name == "search_company_by_ticker":
        ticker = arguments["ticker"]
        result = spark.sql(f"SELECT * FROM search_by_ticker('{ticker}')")
        return result.toPandas().to_dict()
```

### 4. Use with OpenAI Client
```python
response = openai_client.chat.completions.create(
    model="gpt-4-turbo-preview",
    messages=messages,
    tools=tools,
    tool_choice="auto"
)

# Handle function calls
if response.message.tool_calls:
    for tool_call in response.message.tool_calls:
        result = execute_function(
            tool_call.function.name,
            json.loads(tool_call.function.arguments)
        )
```

## Usage Examples

### Basic Query
```python
agent = SP500OpenAIAgent(spark, config)
response = agent.query("Tell me about Apple (AAPL)")
```

### Using Assistant API
```python
assistant_id = agent.create_assistant()
response = agent.run_assistant("Show me Technology companies")
```

### Direct UC Function Usage
```python
uc_tools = UCFunctionTools(spark, catalog, schema)
result = uc_tools.search_company_by_ticker("MSFT")
```

## Best Practices

1. **Parameter Naming**: Use different names for parameters and columns to avoid confusion
2. **Error Handling**: Always check for empty results and handle gracefully
3. **JSON Serialization**: Convert dates and other non-JSON types to strings
4. **Function Descriptions**: Provide clear, detailed descriptions for LLM understanding
5. **Schema Validation**: Use Pydantic models or JSON schemas for input validation

## Comparison with Other Approaches

| Approach | When to Use | Pros | Cons |
|----------|------------|------|------|
| OpenAI SDK | UC functions, API calls | Native integration, built-in retries | Requires API key |
| LangChain Tools | Complex workflows | Framework agnostic | Additional dependency |
| Direct SQL | Simple queries | Simple, direct | No automatic discovery |
| RunContextWrapper | Stateful operations | Resource management | Unnecessary for UC functions |

## Conclusion

For UC functions as OpenAI agent tools:
- ✅ **DO**: Use OpenAI's native function calling API
- ❌ **DON'T**: Use RunContextWrapper (adds unnecessary complexity)
- ✅ **DO**: Fix SQL parameter references
- ✅ **DO**: Handle JSON serialization properly

The OpenAI SDK with function calling provides the cleanest, most maintainable solution for integrating Unity Catalog functions as agent tools.

## Observation

1. Mlflow run does not show request and response even though I can see the trace
2. Self-query does not fully working, retriever return nothing
 - Need to debug

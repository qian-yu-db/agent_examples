# Learning Guide: Plain Python Agent (No Framework)

## What You'll Learn

- **How the LLM tool-calling loop actually works** — the fundamental pattern behind every agent framework (LangGraph, OpenAI Agents SDK, CrewAI, etc.)
- **How to convert Python functions into OpenAI-compatible tool schemas** using Pydantic models
- **How to wire an agent to Databricks** — serving endpoints, Unity Catalog functions, Vector Search, and Genie
- **How MLflow AgentServer works** — the `@invoke`/`@stream` decorator pattern for production deployment
- **Why frameworks exist** — by building without one, you'll understand exactly what they abstract away

## Prerequisites

- Python 3.12+
- `uv` package manager
- A Databricks workspace with:
  - A serving endpoint (e.g., `databricks-claude-sonnet-4`)
  - Unity Catalog functions for company search and web search
  - A Vector Search index with SEC 10-K filings
  - A Genie space for financial statement queries

## Architecture Overview

```
                         ┌─────────────────────────────────┐
                         │        PlainPythonAgent          │
                         │         agent.py:run()           │
                         └───────────────┬─────────────────┘
                                         │
    ┌────────────────────────────────────┐│┌────────────────────────────────────┐
    │                                    │││                                    │
    ▼                                    ▼▼▼                                    ▼
┌───────┐                          ┌───────────┐                          ┌───────┐
│ User  │ ──"Tell me about AAPL"──▶│    LLM    │──tool_calls──▶          │ Tools │
│       │                          │ (Claude)  │               ┌─────────┤       │
│       │                          │           │◀──results─────┘         │       │
│       │ ◀──final response────────│           │                         │       │
└───────┘                          └───────────┘                         └───────┘
                                                                    company_info
                                                                    sec_search
                                                                    financial_query
                                                                    web_search
```

**The loop in detail:**

```
1. User sends message
2. Agent builds conversation: [system_prompt] + [user messages]
3. LOOP (up to max_iterations):
   a. Send conversation to LLM
   b. LLM responds with either:
      - Final text → RETURN it to the user
      - tool_calls → continue to step (c)
   c. Append assistant message (with tool_calls) to conversation
   d. For each tool_call:
      - Look up function name in TOOL_REGISTRY
      - Parse arguments with json.loads()
      - Execute the function
      - Append {"role": "tool", "tool_call_id": ..., "content": result}
   e. Go back to step (a) — LLM now sees the tool results
4. If loop exhausts → return fallback message
```

The key insight: **the LLM decides when to call tools and when to stop**. Your code just executes whatever the LLM asks for and feeds results back. The LLM's training on function-calling data teaches it the protocol.

---

## Code Walkthrough

### 1. The Tool-Calling Loop (`agent_server/agent.py`)

This is the heart of the agent. Let's walk through `PlainPythonAgent.run()` line by line.

#### Constructor: Dependency Injection

```python
class PlainPythonAgent:
    def __init__(
        self,
        tool_registry: dict | None = None,
        tool_schemas: list[dict] | None = None,
        system_prompt: str | None = None,
        llm_endpoint: str | None = None,
        max_iterations: int = 10,
    ):
```

**Why dependency injection?** In production, the agent imports `TOOL_REGISTRY` and `get_tool_schemas()` from `tools.py`, which need Databricks connectivity. For unit tests, you inject mock functions and schemas — no Databricks needed. See `tests/test_agent.py` for examples.

The constructor defaults to importing from `tools.py` only when no registry is provided:

```python
if tool_registry is None:
    from agent_server.tools import TOOL_REGISTRY, get_tool_schemas
    tool_registry = TOOL_REGISTRY
    tool_schemas = get_tool_schemas()
```

This deferred import means the module loads cleanly even when Databricks isn't available.

#### The LLM Client: Lazy Initialization

```python
@property
def client(self):
    if self._client is None:
        from agent_server.utils import get_workspace_client
        w = get_workspace_client()
        self._client = w.serving_endpoints.get_open_ai_client()
    return self._client
```

`WorkspaceClient.serving_endpoints.get_open_ai_client()` returns an OpenAI-compatible client that targets Databricks model serving endpoints. This means you use the standard OpenAI `chat.completions.create()` API, but the requests go to Databricks instead of OpenAI's servers.

**Why lazy?** The client needs auth tokens that may not be available at import time (e.g., during testing or when the module is imported for registration purposes).

#### Step 1: Build the Conversation

```python
conversation: list[dict] = [
    {"role": "system", "content": self.system_prompt},
] + messages
```

The conversation is a plain Python list of dicts. This is the same format as the OpenAI Chat Completions API. The system prompt goes first, then the user's messages. Every framework wraps this list somehow — LangGraph uses `TypedDict` state, OpenAI Agents SDK uses `RunContext` — but underneath, it's always this list.

#### Step 2a: Call the LLM

```python
response = self.client.chat.completions.create(
    model=self.llm_endpoint,
    messages=conversation,
    tools=self.tool_schemas if self.tool_schemas else None,
)
```

The `tools` parameter tells the LLM what functions it can call. The LLM doesn't execute anything — it returns a structured `tool_calls` array saying "I'd like to call function X with arguments Y." Your code does the actual execution.

#### Step 2b: Check for Final Response

```python
choice = response.choices[0]
assistant_msg = choice.message

if not assistant_msg.tool_calls:
    return assistant_msg.content or ""
```

When `tool_calls` is empty/None, the LLM has decided it has enough information to answer. This is the exit condition of the loop.

#### Step 2c: Append the Assistant Message

```python
conversation.append(
    {
        "role": "assistant",
        "content": assistant_msg.content,
        "tool_calls": [
            {
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.function.name,
                    "arguments": tc.function.arguments,
                },
            }
            for tc in assistant_msg.tool_calls
        ],
    }
)
```

**Why do we append the assistant message with tool_calls?** The LLM needs to see its own previous tool_calls in the conversation to understand the context when tool results come back. Without this, the next API call wouldn't know which tool results correspond to which requests.

**Why serialize manually?** The response object from the SDK is a Pydantic model, not a plain dict. We extract the fields we need into a dict that the API accepts.

#### Step 2d: Execute Tools and Append Results

```python
for tool_call in assistant_msg.tool_calls:
    fn_name = tool_call.function.name
    fn_args_raw = tool_call.function.arguments

    fn = self.tool_registry.get(fn_name)
    if fn is None:
        result = json.dumps({"error": f"Unknown tool: {fn_name}"})
    else:
        try:
            fn_args = json.loads(fn_args_raw)
            result = await fn(**fn_args)
        except Exception as exc:
            result = json.dumps({"error": f"Tool {fn_name} failed: {str(exc)}"})

    conversation.append(
        {
            "role": "tool",
            "tool_call_id": tool_call.id,
            "content": result,
        }
    )
```

Key details:

- **`tool_call.id`** — Each tool call has a unique ID (e.g., `call_abc123`). The tool result message must reference this ID so the LLM can match results to requests. If you get this wrong, the API returns an error.
- **`json.loads(fn_args_raw)`** — The LLM returns arguments as a JSON string, not a parsed dict. We parse it, then splat it as keyword arguments (`**fn_args`).
- **Error handling** — If a tool fails, we send the error *back to the LLM as a tool result*. The LLM can then decide to retry, try a different approach, or explain the failure to the user. This is much better than crashing the entire agent.
- **`role: "tool"`** — This is a special message role that only appears after tool_calls. It tells the LLM "here's the result of the function you asked to call."

#### Step 3: Max Iterations Safety Net

```python
return (
    "I've reached the maximum number of tool-calling iterations. "
    "Here's what I've gathered so far..."
)
```

Without this, a confused LLM could loop forever. The default of 10 iterations is generous — most queries resolve in 2-3 iterations (one tool call round + final response).

#### Example: Conversation State Over Time

Here's what the conversation list looks like for a query "What are AAPL's risk factors?":

**Iteration 1 — before LLM call:**
```python
[
    {"role": "system", "content": "You are an expert equity research..."},
    {"role": "user", "content": "What are AAPL's risk factors?"},
]
```

**Iteration 1 — after LLM responds with tool_calls:**
```python
[
    {"role": "system", "content": "You are an expert equity research..."},
    {"role": "user", "content": "What are AAPL's risk factors?"},
    {"role": "assistant", "content": None, "tool_calls": [
        {"id": "call_001", "type": "function",
         "function": {"name": "sec_search",
                      "arguments": '{"query": "risk factors", "ticker": "aapl"}'}}
    ]},
    {"role": "tool", "tool_call_id": "call_001",
     "content": '{"results": [{"page_content": "Risk factors include..."}]}'},
]
```

**Iteration 2 — LLM sees the tool results and returns final text:**
```python
# LLM returns: "Based on Apple's 2023 10-K filing, the key risk factors are..."
# No tool_calls → loop exits → return the text
```

---

### 2. Tool Definitions (`agent_server/tools.py`)

#### How Pydantic Models Become OpenAI Tool Schemas

The bridge from Python to the LLM's function-calling protocol has three layers:

1. **Pydantic model** — defines the parameters in Python with types and descriptions
2. **JSON Schema** — Pydantic's `.model_json_schema()` generates the schema automatically
3. **OpenAI tool format** — wraps the JSON Schema in the `{"type": "function", "function": {...}}` envelope

```python
class SecSearchParams(BaseModel):
    query: str = Field(..., description="Natural language search query for SEC filings.")
    ticker: Optional[str] = Field(
        default=None,
        description="Optional stock ticker to filter results. Will be lowercased automatically.",
    )
    year: Optional[str] = Field(
        default=None,
        description="Optional filing year to filter results (as a string, e.g. '2023').",
    )
```

The `get_tool_schemas()` function in `tools.py` converts this to:

```json
{
    "type": "function",
    "function": {
        "name": "sec_search",
        "description": "Search SEC 10-K filings...",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Natural language search query..."},
                "ticker": {"type": "string", "description": "Optional stock ticker..."},
                "year": {"type": "string", "description": "Optional filing year..."}
            },
            "required": ["query"]
        }
    }
}
```

The LLM reads this schema and knows exactly what arguments to generate. Better descriptions lead to better tool usage.

#### Tool-by-Tool Breakdown

**`company_info`** — Calls Unity Catalog functions to look up S&P 500 company data. Routes to either `search_company_information_by_stock_ticker` or `search_company_information_by_sector_group` based on `search_type`. Uses the `unitycatalog-ai` SDK's `DatabricksFunctionClient`.

**`sec_search`** — Queries a Databricks Vector Search index containing chunked SEC 10-K filings. Uses hybrid search (semantic + keyword). **Key gotcha:** ticker symbols must be lowercase (`'aapl'`, not `'AAPL'`) because that's how they're stored in the index. The tool lowercases automatically: `filters["ticker"] = ticker.lower()`.

**`financial_query`** — Sends natural language questions to a Databricks Genie space via the REST API. Genie translates the question into SQL against structured financial tables. The REST call is async via `httpx`.

**`web_search`** — Searches the web using Tavily via a Unity Catalog function. Good for recent news (last 30 days) that wouldn't be in SEC filings.

#### The Registry Pattern

```python
TOOL_REGISTRY: dict[str, Callable[..., Awaitable[str]]] = {
    "company_info": company_info,
    "sec_search": sec_search,
    "financial_query": financial_query,
    "web_search": web_search,
}
```

The registry is a simple dict mapping tool names (strings) to async functions. When the LLM says `"name": "sec_search"`, the agent does `TOOL_REGISTRY["sec_search"]` to find the function. This is exactly what frameworks do internally — they just add more layers of abstraction on top.

---

### 3. The Server Layer (`agent_server/start_server.py` + decorators in `agent.py`)

#### What MLflow AgentServer Does

MLflow's `AgentServer` provides a production-ready HTTP server that:
- Exposes your agent as a REST API (compatible with the OpenAI Responses API format)
- Handles request/response serialization
- Provides a chat proxy UI for testing
- Integrates with MLflow tracing for observability

#### `@invoke` vs `@stream` Decorators

```python
from mlflow.genai.agent_server import invoke, stream

@invoke()
async def non_streaming(request: ResponsesAgentRequest) -> ResponsesAgentResponse:
    ...

@stream()
async def streaming(request: ResponsesAgentRequest) -> AsyncGenerator[ResponsesAgentStreamEvent, None]:
    ...
```

- **`@invoke()`** — Registers a function for non-streaming requests. The function receives the full request and returns the full response. Used when clients want the complete answer at once.
- **`@stream()`** — Registers a function for streaming requests. The function is an async generator that yields events incrementally. Used when clients want to see partial results as they arrive.

Both decorators register handlers at module import time — that's why `start_server.py` imports `agent_server.agent` before creating the `AgentServer`.

#### Request/Response Format

```python
# Input: ResponsesAgentRequest
request.input  # List of message objects with .role and .content

# Output: ResponsesAgentResponse
ResponsesAgentResponse(
    output=[{
        "type": "message",
        "role": "assistant",
        "content": [{"type": "output_text", "text": result}],
    }]
)
```

This follows the OpenAI Responses API format. The content is a list of content blocks (text, images, etc.), not a plain string.

#### How `start_server.py` Ties It Together

```python
load_dotenv(dotenv_path=".env", override=True)       # 1. Load env vars
import agent_server.agent                              # 2. Register @invoke/@stream
agent_server = AgentServer("ResponsesAgent", ...)     # 3. Create server
app = agent_server.app                                 # 4. Expose ASGI app
```

The `enable_chat_proxy=True` flag adds a simple web UI at the server root for interactive testing.

#### Testing Locally with curl

After starting the server with `uv run start-server`:

```bash
# Non-streaming
curl -X POST http://localhost:5002/responses \
  -H "Content-Type: application/json" \
  -d '{
    "input": [{"role": "user", "content": "Tell me about AAPL risk factors"}],
    "model": "plain-python-agent"
  }'

# Or open http://localhost:5002 in a browser for the chat proxy UI
```

---

### 4. Configuration (`agent_config.yaml`)

#### How ModelConfig Loads YAML

```python
from mlflow.models import ModelConfig
import os

config_path = os.path.join(os.path.dirname(__file__), "agent_config.yaml")
cfg = ModelConfig(development_config=config_path)
agent_cfg = cfg.get("agent_config")
```

`ModelConfig` is MLflow's way of loading configuration. In development, it reads from a local YAML file. In production (deployed via Databricks), the config is passed through the deployment system. Using `ModelConfig` means the same code works in both environments without changes.

#### Config Hierarchy

```yaml
databricks_config:          # Workspace-level settings
  catalog: fins_genai
  schema: agents

tools_config:               # Per-tool configuration
  company_info:
    uc_functions: ...
  sec_search:
    vector_search: ...
  financial_query:
    genie: ...
  web_search:
    uc_function: ...

agent_config:               # Agent behavior
  llm_config:
    llm_endpoint_name: databricks-claude-sonnet-4
    llm_parameters:
      max_tokens: 4096
      temperature: 0.0
  system_prompt: |
    You are an expert equity research assistant...
```

Each tool reads its own section from `tools_config`. The agent reads `agent_config` for the LLM endpoint and system prompt. This separation means you can change a tool's configuration (e.g., switch Vector Search indexes) without touching the agent code.

---

## How This Compares to Frameworks

| Aspect | Plain Python | LangGraph | OpenAI Agents SDK |
|---|---|---|---|
| **Loop control** | You write the `while` loop | Graph edges define flow | `Runner.run()` handles it |
| **Tool binding** | Manual schema + registry dict | `create_react_agent(tools=)` | `Agent(tools=)` |
| **State management** | `list[dict]` you manage | `TypedDict` with graph state | Built-in context |
| **Streaming** | Manual async generator | `stream_mode="updates"` | `stream_events()` |
| **Error handling** | `try/except` per tool call | Node-level error handling | Built-in retry policies |
| **Multi-agent** | Manual routing logic | Supervisor/handoff patterns | `Handoff` objects |
| **Testability** | Full control — inject mocks | Mock individual nodes | Mock Runner |
| **Lines of code** | ~80 (loop) + ~60 (server) | ~20 (agent setup) | ~15 (agent setup) |
| **Debugging** | `print(conversation)` | LangSmith / trace UI | Built-in trace |
| **Learning curve** | Lowest (just Python) | Medium (graph concepts) | Medium (SDK concepts) |

**When to use plain Python:**
- Learning how agents work
- When you need maximum control over the loop (custom retry, routing, logging)
- When framework overhead isn't justified (simple single-agent setups)
- When you want zero framework lock-in

**When to use a framework:**
- Multi-agent orchestration (supervisor, handoffs)
- Complex state management (memory, branching conversations)
- Built-in streaming, retries, and observability
- Team projects where conventions matter more than flexibility

---

## Exercises — Architecture & Vibe Coding for Agentic Systems

These exercises are designed for **vibe coding** — you describe the intent, Claude Code writes the implementation. Focus on architectural thinking: what to build, why, and how to prompt effectively. The goal is to sharpen your ability to **specify systems**, not type code.

### 1. Prompt Design: When Does the Agent Break?

The system prompt in `agent_config.yaml` shapes how the LLM uses tools. Without changing any code, test the agent with these queries and observe which tool it picks (or doesn't):

- "Compare AAPL and MSFT revenue growth over 3 years" — Does it call multiple tools? In what order?
- "Is NVDA overvalued?" — Does it know to combine SEC filings + financial data + web news?
- "What's the weather in Tokyo?" — Does it hallucinate an answer or correctly say it can't help?

**Reflection questions:**
- What system prompt changes would improve multi-tool orchestration?
- How would you instruct the LLM to plan before executing (think → tool → tool → synthesize)?
- At what point does a better system prompt hit its limits and you need a multi-agent architecture instead?

### 2. Architecture Decision: Single Agent vs Multi-Agent

This plain Python agent uses one LLM with 4 tools. The LangGraph version in this repo uses a supervisor with specialized sub-agents. Consider this scenario:

> "Build an agent that monitors a portfolio of 20 stocks, alerts on earnings surprises, and generates weekly research summaries."

**Design exercise (write your answers in a markdown file or discuss with Claude Code):**
- Draw the architecture — how many agents, what are their roles?
- Which components stay as tools on a single agent vs become their own agents?
- Where does state live? (conversation memory, portfolio state, alert history)
- What are the failure modes? (tool timeout, LLM hallucination, stale data)
- How would you describe this system to Claude Code so it builds it correctly?

### 3. Tool Design: What Makes a Good Tool?

Look at the 4 tools in `tools.py`. Each one has different characteristics:

| Tool | Latency | Reliability | Output size |
|------|---------|-------------|-------------|
| `company_info` | Fast | High | Small |
| `sec_search` | Medium | High | Large |
| `financial_query` | Slow (Genie) | Medium | Variable |
| `web_search` | Medium | Low | Variable |

**Design exercise:**
- You want to add a "portfolio tracker" tool that returns positions + P&L. Should it be a Unity Catalog function, a Vector Search query, or a REST API call? Why?
- The LLM sometimes calls `sec_search` when `financial_query` would be better. How would you fix this through tool descriptions alone (no code changes)?
- If a tool returns 50KB of text, the LLM's context fills up fast. What strategies would you use? (Summarization tool? Truncation? Chunked retrieval?)

### 4. Failure Mode Analysis: Design for Recovery

The current error handling sends tool errors back to the LLM. Think about these scenarios:

- **Databricks serving endpoint is down** — The entire agent fails. How would you design a fallback? (cached responses? different endpoint? graceful degradation?)
- **The LLM enters an infinite tool-calling loop** — `max_iterations` is the safety net. But what if iteration 8 keeps calling the same tool with the same args? How would you detect and break this?
- **A tool returns garbage data** — The LLM trusts tool results. What guardrails would you add?

For each scenario, describe the solution in plain English. Then try prompting Claude Code to implement one — observe how clearly you need to specify the behavior to get a correct implementation.

### 5. Vibe Coding Challenge: Extend This Agent via Prompts Only

Use Claude Code to make these changes. Your job is to **describe what you want**, not how to implement it. After each, reflect on what made the prompt effective or ineffective.

**Round 1 (easy):** "Add token usage logging — after each query, log how many prompt and completion tokens were used."
- Was one prompt enough, or did you need to clarify?

**Round 2 (medium):** "Add conversation memory so the agent remembers previous messages within a session. Use a thread_id to separate conversations."
- How did you specify the storage mechanism? Did Claude Code pick something reasonable?

**Round 3 (hard):** "Add a streaming mode where the user sees status updates as each tool executes, not just the final answer."
- This requires architectural changes (async generator, event yielding). How much architecture did you need to specify vs let Claude Code decide?

**Reflection:** What's the minimum viable prompt for each complexity level? When does "just do it" work, and when do you need to be an architect?

---

## Chat Completions API vs Responses API — Choosing by LLM Provider

This agent uses the **OpenAI Chat Completions API** (`client.chat.completions.create()`) for its inner tool-calling loop. This is not the only option — OpenAI now offers a newer **Responses API** (`client.responses.create()`). Which one you use depends on your LLM provider.

### Why This Agent Uses Chat Completions

On Databricks, Claude models (e.g., `databricks-claude-sonnet-4`) are served via endpoints that expose the **OpenAI-compatible Chat Completions API**. The Databricks SDK's `get_open_ai_client()` returns a client wired to this format. This is the correct and current approach for calling Claude through Databricks model serving.

### When to Use the Responses API

If you switch to an OpenAI model (e.g., GPT-4.1 or later) served directly through OpenAI's API, you can use the newer Responses API. OpenAI is positioning this as the successor to Chat Completions for agentic workloads.

Additionally, Databricks recommends the Responses API (via the `DatabricksOpenAI` client) for **querying deployed agents** on Databricks Apps — but that is a client-side concern, separate from the inner LLM loop. See the [Databricks docs](https://docs.databricks.com/aws/en/generative-ai/agent-framework/query-agent) for details.

### Format Differences at a Glance

| Aspect | Chat Completions | Responses API |
|--------|-----------------|---------------|
| **Endpoint** | `/v1/chat/completions` | `/v1/responses` |
| **Input parameter** | `messages=` (list of role/content dicts) | `input=` (list of items) |
| **System prompt** | `{"role": "system", "content": "..."}` in messages | `instructions=` parameter |
| **Response object** | `response.choices[0].message` | `response.output` (list of typed items) |
| **Tool call location** | `message.tool_calls[0].function.name` | Output item with `type: "function_call"` |
| **Tool result format** | `{"role": "tool", "tool_call_id": "...", "content": "..."}` | `{"type": "function_call_output", "call_id": "...", "output": "..."}` |

### Code Comparison: The Tool-Calling Loop

**Chat Completions (current — for Claude on Databricks):**

```python
# Build conversation as a list of message dicts
conversation = [{"role": "system", "content": system_prompt}] + messages

response = client.chat.completions.create(
    model="databricks-claude-sonnet-4",
    messages=conversation,
    tools=tool_schemas,
)

# Check for tool calls
assistant_msg = response.choices[0].message
if not assistant_msg.tool_calls:
    return assistant_msg.content  # Final answer

# Execute tools and append results
for tc in assistant_msg.tool_calls:
    result = await tool_registry[tc.function.name](**json.loads(tc.function.arguments))
    conversation.append({"role": "tool", "tool_call_id": tc.id, "content": result})
```

**Responses API (for OpenAI models like GPT-4.1):**

```python
# Input is a list of items, system prompt is a separate parameter
input_items = messages  # No need to prepend system message

response = client.responses.create(
    model="gpt-4.1",
    input=input_items,
    instructions=system_prompt,
    tools=tool_schemas,
)

# Check for function calls in output items
function_calls = [item for item in response.output if item.type == "function_call"]
if not function_calls:
    # Extract text from output
    text_items = [item for item in response.output if item.type == "message"]
    return text_items[0].content[0].text

# Execute tools and append results to input for next iteration
for fc in function_calls:
    result = await tool_registry[fc.name](**json.loads(fc.arguments))
    input_items.append({"type": "function_call_output", "call_id": fc.id, "output": result})
```

### What Changes When You Switch LLMs

If you moved from Claude on Databricks to GPT on OpenAI:

| Component | Changes? | Details |
|-----------|----------|---------|
| **LLM client** | Yes | `OpenAI(api_key=...)` instead of `w.serving_endpoints.get_open_ai_client()` |
| **API call** | Yes | `responses.create()` instead of `chat.completions.create()` |
| **Response parsing** | Yes | `response.output` items instead of `response.choices[0].message` |
| **Tool result format** | Yes | `function_call_output` instead of `role: "tool"` |
| **Tool schemas (Pydantic)** | No | Same `BaseModel` classes, same JSON Schema output |
| **Tool implementations** | No | Same async functions in `TOOL_REGISTRY` |
| **System prompt** | No | Same content, just passed differently |
| **Config (YAML)** | Minimal | Change `llm_endpoint_name`, possibly add API key config |

### Why Plain Python Makes This Easy

This is one of the strongest arguments for building without a framework:

1. **The swap is visible.** You can see exactly which 20 lines of code change when switching APIs. In a framework, this logic is buried inside `create_react_agent()` or `Runner.run()` — you'd need to understand the framework's internals to know if it supports your target API.

2. **No framework lock-in.** Frameworks often commit to one API format. If LangGraph uses Chat Completions internally, switching to the Responses API means waiting for a framework update or forking. With plain Python, you just rewrite the loop.

3. **Your business logic is untouched.** The tool definitions, tool implementations, system prompt, and configuration are completely decoupled from the API format. Switching LLMs is a plumbing change, not a rewrite.

---

## Key Takeaways

1. **The tool-calling loop is ~30 lines of Python.** The core logic in `run()` is: call LLM, check for tool_calls, execute tools, append results, repeat. That's it. Every agent framework wraps this same loop.

2. **Understanding the loop helps you debug frameworks.** When LangGraph or OpenAI Agents SDK behave unexpectedly, knowing the underlying protocol (tool_calls, tool_call_id, role: tool) lets you diagnose the issue at the API level.

3. **The pattern is universal.** OpenAI, Anthropic, Google, and open-source models all use the same tool_calls/tool_result cycle. The JSON schema format for tool definitions is a de facto standard. Code you write here transfers to any provider.

4. **Configuration separates concerns.** The YAML config (`agent_config.yaml`) means you can change endpoints, prompts, and tool parameters without modifying Python code. `ModelConfig` makes this work identically in local dev and Databricks production.

5. **Dependency injection enables testing.** By accepting `tool_registry` and `tool_schemas` as constructor parameters, the agent can be tested with mock tools that need no external services. The tests in `tests/test_agent.py` run in milliseconds with no network calls.

6. **Error handling is a design choice.** Sending tool errors back to the LLM (instead of crashing) lets the LLM recover gracefully. This is a pattern you'll see in every production agent — and one you get for free with frameworks but must implement yourself in plain Python.

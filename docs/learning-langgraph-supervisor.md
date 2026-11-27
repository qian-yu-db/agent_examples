# Learning Guide: LangGraph Multi-Agent Supervisor

## What You'll Learn

- **The Supervisor pattern** — a central coordinator LLM that delegates to specialized sub-agents
- **How LangGraph compiles agents into executable graphs** — nodes, edges, and state
- **MCP (Model Context Protocol)** — how Databricks tools are exposed as MCP servers and consumed as LangChain tools
- **Self-query retrieval** — converting natural language to structured metadata filters for vector search
- **Stream processing** — converting LangGraph's internal stream events to the Responses API format
- **Production patterns** — MLflow autologging, OBO authentication, MCP content sanitization

## Prerequisites

- Familiarity with the [plain Python agent](learning-plain-python-agent.md) — the tool-calling loop this framework abstracts away
- Python 3.12+, `uv`, Databricks workspace with all resources set up (see `docs/workspace_setup_guide.md`)

## Architecture Overview

```
                        User Query
                            │
                            ▼
                    ┌───────────────┐
                    │  Supervisor   │  ← LLM that plans + delegates
                    │  (Claude)     │
                    └───┬───┬───┬───┘
                        │   │   │
           ┌────────────┘   │   └────────────┐
           ▼                ▼                ▼
    ┌─────────────┐  ┌────────────┐  ┌─────────────┐  ┌─────────────┐
    │ Company Info │  │ SEC Doc    │  │ Financial   │  │ Web Search  │
    │ Agent       │  │ Retriever  │  │ Metrics     │  │ Agent       │
    │ (UC Funcs)  │  │ (Vector)   │  │ (Genie SQL) │  │ (Tavily)    │
    └─────────────┘  └────────────┘  └─────────────┘  └─────────────┘
           │                │                │                │
           ▼                ▼                ▼                ▼
    ┌─────────────┐  ┌────────────┐  ┌─────────────┐  ┌─────────────┐
    │ UC Function │  │ Vector     │  │ Genie Space │  │ Tavily API  │
    │ MCP Server  │  │ Search +   │  │ MCP Server  │  │ UC Function │
    │             │  │ Self-Query │  │             │  │ MCP Server  │
    └─────────────┘  └────────────┘  └─────────────┘  └─────────────┘
```

**Key difference from the plain Python agent:** Instead of one LLM calling tools directly, a **supervisor LLM** decides which **sub-agent** to delegate to. Each sub-agent is itself a tool-calling agent with its own LLM, tools, and system prompt. The supervisor sees sub-agent outputs and decides whether to delegate more or synthesize a final answer.

```
Plain Python:  LLM ──▶ tools ──▶ LLM ──▶ response
Supervisor:    Supervisor LLM ──▶ Sub-agent LLM ──▶ tools ──▶ back to Supervisor ──▶ response
```

---

## Code Walkthrough

### 1. The Supervisor Pattern (`agent_server/agent.py:117-201`)

#### What `create_supervisor` Does

```python
from langgraph_supervisor import create_supervisor

supervisor = create_supervisor(
    agents=agents,           # List of sub-agents
    model=supervisor_llm,    # LLM that makes delegation decisions
    prompt=SUPERVISOR_PROMPT, # Instructions for how to delegate
    output_mode="last_message"
)
return supervisor.compile()
```

`create_supervisor` builds a LangGraph `StateGraph` where:
- The **supervisor node** is an LLM that sees the conversation and decides which agent to call next (via `handoff` tool calls)
- Each **sub-agent node** is a full `create_agent()` react agent
- **Edges** connect the supervisor to each sub-agent and back

When compiled with `.compile()`, this becomes an executable graph. The flow is:

```
START → supervisor → (picks agent) → company_info_agent → supervisor
                                   → sec_document_retriever → supervisor
                                   → financial_metrics_agent → supervisor
                                   → web_search_agent → supervisor
                                   → (no more agents needed) → END
```

The supervisor sees all sub-agent outputs in the conversation and decides when it has enough data to respond.

#### How Sub-Agents Are Created

```python
agents.append(create_agent(
    model=uc_function_llm,
    tools=company_tools,
    system_prompt=COMPANY_INFO_PROMPT,
    name="company_info_agent"       # MUST be snake_case!
))
```

`create_agent()` (from `langchain.agents`) creates a ReAct-style agent — an LLM that can call tools in a loop until it has an answer. This is exactly the loop you built manually in the plain Python agent, but wrapped in a LangGraph node.

**Critical rule:** Agent names must match `^[a-zA-Z0-9_-]{1,128}$`. No spaces, no special characters. `"company_info_agent"` works, `"Company Info Agent"` fails at runtime.

#### The Supervisor Prompt

The supervisor's system prompt (in `agent_config.yaml` under `supervisor_agent_config.prompt`) is the key to good delegation. It describes:

1. **Available agents** — what each one can do, what tools they have
2. **Research workflow** — plan → delegate → synthesize
3. **Agent selection guidelines** — a table mapping question types to primary/supporting agents
4. **Scope handling** — how to handle non-S&P 500 companies
5. **Quality guidelines** — accuracy, attribution, completeness

The supervisor doesn't call tools directly — it calls agents. Each agent then calls its own tools internally.

### 2. MCP Tool Integration (`agent_server/agent.py:78-114`)

#### What MCP Servers Are

MCP (Model Context Protocol) is Databricks' standard for exposing resources as tool-callable endpoints. Instead of writing custom tool wrappers for each Databricks resource (like the plain Python agent does), MCP provides a uniform interface.

```python
async def init_mcp_client() -> DatabricksMultiServerMCPClient:
    host = get_databricks_host_from_env()
    servers = []

    # UC Functions → MCP server
    for func_name in UC_FUNCTIONS:
        servers.append(
            DatabricksMCPServer.from_uc_function(
                catalog=CATALOG, schema=SCHEMA,
                function_name=func_name,
                name=f"company-{func_name.replace('search_company_information_by_', '')}",
            )
        )

    # Genie Space → MCP server
    servers.append(DatabricksMCPServer(
        name="financial-analysis-genie",
        url=f"{host}/api/2.0/mcp/genie/{GENIE_SPACE_ID}",
    ))

    return DatabricksMultiServerMCPClient(servers)
```

Each `DatabricksMCPServer` wraps a Databricks resource (UC function, Genie space, Vector Search index) as an MCP endpoint. `DatabricksMultiServerMCPClient` aggregates multiple servers into one client.

When you call `await mcp_client.get_tools()`, it:
1. Connects to each MCP server
2. Discovers available tools (names, descriptions, parameter schemas)
3. Returns LangChain-compatible `Tool` objects

**Compare to plain Python:** In the plain Python agent, you wrote 4 tool functions manually (~100 lines each). Here, MCP auto-generates equivalent tools from the Databricks resource metadata. The trade-off: less control over tool descriptions, but zero boilerplate.

#### Tool Grouping by Agent

```python
all_tools = await mcp_client.get_tools()

company_tools = [t for t in all_tools if "company" in t.name.lower() or "ticker" in t.name.lower()]
genie_tools = [t for t in all_tools if "genie" in t.name.lower() or "financial" in t.name.lower()]
web_tools = [t for t in all_tools if "web" in t.name.lower() or "tavily" in t.name.lower()]
```

MCP returns all tools in a flat list. The code groups them by name patterns so each sub-agent gets only relevant tools. This is important — giving an agent too many tools confuses the LLM about which to use.

### 3. Self-Query Retriever (`agent_server/self_query_retriever.py`)

The SEC document retriever doesn't use MCP — it uses a **self-querying retriever** that converts natural language into structured metadata filters.

```python
self_query_retriever = load_self_querying_retriever(
    model=retriever_llm,
    vs_index_name=f"{CATALOG}.{SCHEMA}.{VS_INDEX_NAME}",
    vs_schema=VS_SCHEMA,
    vs_endpoint_name=VS_ENDPOINT_NAME,
    workspace_url=workspace_url,
    token=user_token    # On-Behalf-Of token
)
```

**How it works:**

1. User asks: "What are Apple's risk factors from 2023?"
2. The `query_constructor` LLM extracts: `query="risk factors"`, `filter=and(eq("ticker", "aapl"), eq("year", "2023"))`
3. The filter is translated to Databricks Vector Search filter syntax via `DatabricksVectorSearchTranslator`
4. Vector search runs with both semantic similarity AND metadata filtering

**Key gotchas documented in the code:**
- Tickers stored **lowercase** in the index (`'aapl'`, not `'AAPL'`)
- Years stored as **strings** (`'2023'`, not `2023`)
- Few-shot examples in the query constructor must use lowercase tickers
- The workspace URL needs `https://` prefix (Databricks Apps strips it)

**Compare to plain Python:** The plain Python agent's `sec_search` tool accepts `ticker` and `year` as explicit parameters — the user/LLM must know to provide them. The self-query retriever extracts them automatically from natural language, which is more powerful but adds an LLM call per search.

### 4. MCP Content Sanitization (`agent_server/utils.py:16-75`)

A production issue you wouldn't encounter in the plain Python agent:

```python
class MCPChatDatabricks(ChatDatabricks):
    """ChatDatabricks wrapper that handles MCP tool result schema compatibility."""

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        sanitized_messages = _sanitize_messages(messages)
        return super()._generate(sanitized_messages, stop=stop, ...)
```

**The problem:** MCP tool results include an extra `id` field in their content that the Databricks API rejects with `'tool_result.content.0.text.id: Extra inputs are not permitted'`.

**The solution:** A `ChatDatabricks` subclass that intercepts every LLM call and strips the `id` field from tool message content before sending. This is a real-world production fix — the kind of issue that only surfaces when you connect MCP servers to Databricks-hosted LLMs.

### 5. Stream Processing (`agent_server/utils.py:93-126`)

LangGraph produces stream events in its own internal format. The MLflow Responses API expects a different format. The `process_agent_astream_events` function bridges the two:

```python
async def process_agent_astream_events(async_stream):
    async for event in async_stream:
        if event[0] == "updates":
            # Full message updates from graph nodes
            for node_data in event[1].values():
                for msg in node_data["messages"]:
                    if isinstance(msg, ToolMessage) and not isinstance(msg.content, str):
                        msg.content = json.dumps(msg.content)
                for item in output_to_responses_items_stream(node_data["messages"]):
                    yield item
        elif event[0] == "messages":
            # Streaming text chunks
            chunk = event[1][0]
            if isinstance(chunk, AIMessageChunk) and (content := chunk.content):
                yield ResponsesAgentStreamEvent(
                    **create_text_delta(delta=content, item_id=chunk.id)
                )
```

Two event types from `agent.astream(stream_mode=["updates", "messages"])`:

- **`"updates"`** — Complete messages when a graph node finishes. These carry full tool call results and agent responses. Converted via `output_to_responses_items_stream()`.
- **`"messages"`** — Partial text chunks during LLM generation. These are the streaming tokens the user sees. Converted via `create_text_delta()`.

**Compare to plain Python:** The plain Python agent's `@stream()` handler just yields the final response as a single event. This handler yields tokens as they arrive, giving the user real-time streaming.

### 6. The `@invoke` / `@stream` Decorators (`agent_server/agent.py:204-226`)

```python
@invoke()
async def non_streaming(request: ResponsesAgentRequest) -> ResponsesAgentResponse:
    outputs = [
        event.item
        async for event in streaming(request)
        if event.type == "response.output_item.done"
    ]
    return ResponsesAgentResponse(output=outputs)

@stream()
async def streaming(request: ResponsesAgentRequest) -> AsyncGenerator[...]:
    agent = await init_agent()
    messages = {"messages": to_chat_completions_input([i.model_dump() for i in request.input])}
    async for event in process_agent_astream_events(
        agent.astream(input=messages, stream_mode=["updates", "messages"])
    ):
        yield event
```

The `@invoke()` handler delegates to `@stream()` and collects all events — this ensures both endpoints produce identical results. The `@stream()` handler is the primary entry point:

1. `init_agent()` — creates the supervisor + sub-agents + MCP tools (async because MCP connection is async)
2. `to_chat_completions_input()` — converts Responses API messages to LangChain format
3. `agent.astream()` — runs the compiled LangGraph with streaming
4. `process_agent_astream_events()` — translates stream events to Responses API format

### 7. On-Behalf-Of (OBO) Authentication (`agent_server/agent.py:135-140`)

```python
headers = get_request_headers()
user_token = headers.get("x-forwarded-access-token") if headers else None
```

When deployed as a Databricks App, the agent runs as a service principal. But Vector Search queries should use the **requesting user's** permissions, not the app's. The `x-forwarded-access-token` header contains the user's OAuth token, which is passed to the self-query retriever for authentication.

This is invisible in local development (where your CLI profile handles auth) but critical in production.

---

## How This Compares

| Aspect | Plain Python Agent | LangGraph Supervisor |
|---|---|---|
| **Architecture** | Single agent, 4 tools | Supervisor + 4 sub-agents, each with tools |
| **Tool binding** | Manual registry dict | MCP auto-discovery + `create_agent(tools=)` |
| **Delegation** | LLM calls tools directly | Supervisor LLM delegates to sub-agent LLMs |
| **State** | `list[dict]` you manage | LangGraph `StateGraph` with message history |
| **Streaming** | Yield final response | Real-time token streaming via `astream()` |
| **Vector search** | Direct API + manual filters | Self-query retriever (LLM extracts filters) |
| **Tool interop** | Databricks SDK directly | MCP servers → LangChain tools |
| **Code volume** | ~80 lines (loop) | ~200 lines (setup + config + graph) |
| **Observability** | Manual logging | MLflow autolog traces every LLM call |
| **Auth** | Workspace profile | OBO token forwarding for user-level permissions |

**When to use the supervisor pattern:**
- Multi-domain queries ("compare AAPL financials AND risk factors AND recent news")
- When different tools need different LLM configurations (temperature, model, max_tokens)
- When you want each agent to have focused expertise (better prompt engineering per domain)
- When you need production features (streaming, autologging, OBO auth)

**When plain Python is enough:**
- Single-domain queries
- Learning/prototyping
- Maximum control over the execution flow
- When framework overhead isn't justified

---

## Key Files Reference

| File | Lines | Purpose |
|------|-------|---------|
| `agent_server/agent.py` | 227 | Supervisor setup, MCP init, sub-agent creation, `@invoke`/`@stream` |
| `agent_server/utils.py` | 126 | MCP sanitization, stream event processing, auth helpers |
| `agent_server/self_query_retriever.py` | ~120 | Natural language → structured metadata filters for Vector Search |
| `agent_server/agent_config.yaml` | ~550 | All agent prompts, LLM endpoints, tool configurations |
| `agent_server/start_server.py` | ~25 | MLflow AgentServer entry point |

---

## Exercises

### 1. Add a New Sub-Agent

Add a "peer comparison" agent that compares two companies side by side:
- Create a new MCP server or tool for the comparison logic
- Add the agent to `init_agent()` with its own prompt
- Update the supervisor prompt to know when to delegate to it
- Test: "Compare AAPL and MSFT profitability"

### 2. Implement Agent-Level Routing

Replace the supervisor pattern with conditional edges:
- Instead of the supervisor LLM choosing agents, write a Python function that routes based on query keywords
- Compare latency (one fewer LLM call) vs accuracy (LLM is better at nuanced routing)

### 3. Add Conversation Memory

Add a `checkpointer` to the compiled graph:
```python
from langgraph.checkpoint.memory import MemorySaver
supervisor.compile(checkpointer=MemorySaver())
```
- Pass `thread_id` via `config={"configurable": {"thread_id": "session-1"}}`
- Test multi-turn: "Tell me about AAPL" → "Now compare that to NVDA"

### 4. Visualize the Graph

Add a debug endpoint that returns the graph visualization:
```python
from IPython.display import Image
Image(agent.get_graph().draw_mermaid_png())
```
- Save the Mermaid diagram to a file after `compile()`
- Compare the graph structure to the plain Python agent's linear flow

### 5. Swap the Supervisor for a Swarm

Replace `create_supervisor` with peer-to-peer handoffs:
- Each agent gets `handoff` tools to other agents
- No central coordinator — agents pass control directly
- Compare: which queries work better with supervisor vs swarm?

---

## Key Takeaways

1. **The supervisor pattern adds a planning layer.** Instead of one LLM deciding which tools to call, a supervisor LLM decides which *agent* to delegate to. Each agent then handles its own tool calls. This separation of concerns improves quality for complex, multi-domain queries.

2. **MCP eliminates tool boilerplate.** Compare the ~400 lines of manual tool code in the plain Python agent to `await mcp_client.get_tools()` — one line that auto-discovers all available tools from Databricks resources.

3. **Self-query retrieval is powerful but adds latency.** Each search requires an extra LLM call to extract metadata filters. For simple queries where the user specifies the ticker and year, the plain Python agent's explicit parameters are faster.

4. **Production agents need sanitization layers.** The `MCPChatDatabricks` wrapper and `process_agent_astream_events` function handle real-world API compatibility issues that don't appear in tutorials.

5. **LangGraph's value is in the graph abstraction.** The compiled graph manages message routing, state, streaming, and node execution order. You get checkpointing (memory), visualization, and streaming for free. The trade-off is less visibility into what's happening at each step.

6. **Configuration drives behavior.** The supervisor prompt in `agent_config.yaml` is the most impactful thing to tune. Better delegation instructions → better agent selection → better responses. The code rarely needs changing; the prompts always do.

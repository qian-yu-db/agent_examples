# Learning Guide: OpenAI Agents SDK Supervisor (Handoffs)

## What You'll Learn

- **How the OpenAI Agents SDK structures multi-agent systems** — the `Agent` class, `@function_tool`, and the `Runner` execution engine
- **How handoffs work** — the SDK's built-in mechanism for delegating work between specialized agents
- **How a supervisor pattern differs from direct tool calling** — why you'd split tools across agents instead of giving one agent everything
- **How `RECOMMENDED_PROMPT_PREFIX` enables handoff-aware behavior** — the SDK's prompt engineering for multi-agent coordination
- **How this compares to plain Python and LangGraph** — same tools, different orchestration patterns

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
                    ┌──────────────────────────┐
                    │       Supervisor          │
                    │   (plans & synthesizes)   │
                    │                           │
                    │  handoffs=[4 sub-agents]  │
                    └─────────┬────────────────┘
                              │
              ┌───────────────┼───────────────┐───────────────┐
              │               │               │               │
              ▼               ▼               ▼               ▼
    ┌─────────────┐  ┌──────────────┐ ┌──────────────┐ ┌──────────────┐
    │ company_info│  │ sec_retriever│ │  financial   │ │  web_search  │
    │   _agent    │  │    _agent    │ │   _analyst   │ │    _agent    │
    │             │  │              │ │    _agent     │ │              │
    │ [company_   │  │ [sec_search] │ │ [financial_  │ │ [web_search] │
    │   info]     │  │              │ │   query]     │ │              │
    └─────────────┘  └──────────────┘ └──────────────┘ └──────────────┘
         │                  │               │               │
         ▼                  ▼               ▼               ▼
    UC Functions      Vector Search      Genie API     Tavily (UC)
```

**The handoff flow:**

```
1. User sends message to supervisor
2. Runner.run(supervisor, messages) starts the execution loop
3. Supervisor reads the question, decides which sub-agent to consult
4. SDK transfers control to the sub-agent (handoff)
5. Sub-agent uses its tools, produces a response
6. Control returns to supervisor with sub-agent's output
7. Supervisor may hand off to another agent or synthesize final answer
8. Runner returns when supervisor produces final output (no more handoffs)
```

The key difference from plain Python: **the supervisor never calls tools directly**. It only decides *which agent* should work on each part of the question. Each sub-agent has its own focused tool set and instructions.

---

## Code Walkthrough

### 1. Tools with `@function_tool` (`agent_server/tools.py`)

The OpenAI Agents SDK uses the `@function_tool` decorator to automatically generate tool schemas from Python function signatures and docstrings.

#### Plain Python vs `@function_tool`

**Plain Python (from the plain-python-agent-app):**
```python
# You manually define a Pydantic model for the schema
class SecSearchParams(BaseModel):
    query: str = Field(..., description="Natural language search query...")
    ticker: Optional[str] = Field(default=None, description="Optional ticker...")

# You write a plain async function
async def sec_search(query: str, ticker: str = None, year: str = None) -> str:
    ...

# You manually build the OpenAI tool schema
TOOL_REGISTRY = {"sec_search": sec_search}
def get_tool_schemas() -> list[dict]:
    # 20+ lines of schema generation code
    ...
```

**OpenAI Agents SDK:**
```python
from agents import function_tool

@function_tool
def sec_search(query: str, ticker: str = "", year: str = "") -> str:
    """Search SEC 10-K filings for S&P 500 companies. Supports optional filtering
    by ticker symbol (always use lowercase) and filing year (as string)."""
    ...
```

The decorator does three things automatically:
1. **Reads the function signature** — parameter names, types, and defaults become the schema
2. **Reads the docstring** — becomes the tool's description (what the LLM sees)
3. **Wraps execution** — handles argument parsing and error formatting

**No Pydantic models, no manual schema generation, no registry dict.** The trade-off: less control over schema details (e.g., you can't add per-parameter descriptions as easily as with Pydantic `Field(description=...)`). The docstring carries more weight.

#### Important: Default Values for Optional Parameters

Notice the signature difference:

```python
# Plain Python — uses None for optional params
async def sec_search(query: str, ticker: str = None, year: str = None) -> str:

# OpenAI Agents SDK — uses empty string instead of None
@function_tool
def sec_search(query: str, ticker: str = "", year: str = "") -> str:
```

The SDK's schema generator works best with concrete default values. Using `None` with `Optional[str]` can produce schemas that some LLMs handle inconsistently. Empty strings are a pragmatic choice — the tool code checks `if ticker:` which is falsy for both `None` and `""`.

---

### 2. Sub-Agents (`agent_server/sub_agents.py`)

Each sub-agent is an `Agent` object with focused instructions and tools:

```python
from agents import Agent

company_info_agent = Agent(
    name="company_info_agent",
    instructions="You are an S&P 500 company information specialist...",
    tools=[company_info],       # Only the tools this agent needs
    model="databricks-claude-sonnet-4",
)
```

**Why separate agents instead of one agent with all tools?**

1. **Focused instructions** — Each sub-agent's system prompt is short and specific. A single agent with 4 tools needs a long prompt explaining when to use each one. Sub-agents eliminate tool-selection confusion.

2. **Specialization** — The SEC retriever agent knows to use lowercase tickers. The financial analyst knows to ask quantitative questions. Each agent's prompt is tailored to its tool.

3. **Isolation** — If the web search tool returns garbage, only the web_search_agent is affected. The supervisor can still synthesize from the other agents' results.

4. **Composability** — You can add a new sub-agent without changing any existing agent's code or prompt. Just add it to the supervisor's handoffs list.

#### Agent Name Requirements

Same rule as everywhere in Databricks: names must match `^[a-zA-Z0-9_-]{1,128}$`.

```python
# Good
name="company_info_agent"
name="sec_retriever_agent"

# Bad — will fail
name="Company Info Agent"     # spaces
name="S&P 500 Agent"          # special characters
```

---

### 3. The Supervisor (`agent_server/agent.py`)

The supervisor ties everything together:

```python
from agents import Agent
from agents.extensions.handoff_prompt import RECOMMENDED_PROMPT_PREFIX

supervisor = Agent(
    name="supervisor",
    instructions=RECOMMENDED_PROMPT_PREFIX + "\n\n" + supervisor_prompt,
    handoffs=[company_info_agent, sec_retriever_agent, financial_analyst_agent, web_search_agent],
    model="databricks-claude-sonnet-4",
)
```

#### What `RECOMMENDED_PROMPT_PREFIX` Does

The SDK provides a prompt prefix that teaches the LLM how to use handoffs:

```
You are a helpful assistant. You can delegate tasks to specialized agents
using the transfer functions available to you. When you transfer to an agent,
they will handle the task and return the result to you...
```

Without this prefix, the LLM wouldn't know that `transfer_to_company_info_agent` is a function it can call, or what happens when it calls it. The prefix is the SDK's answer to a universal multi-agent problem: **how does the orchestrator know the protocol?**

#### How Handoffs Work Under the Hood

When you specify `handoffs=[company_info_agent, ...]`, the SDK:

1. **Creates transfer functions** — For each sub-agent, a tool called `transfer_to_<agent_name>` is registered (e.g., `transfer_to_company_info_agent`)
2. **Adds them to the supervisor's tools** — The LLM sees these as callable functions alongside any direct tools
3. **Handles the transfer** — When the LLM calls `transfer_to_sec_retriever_agent`, the SDK:
   - Switches the active agent to `sec_retriever_agent`
   - Passes the conversation context
   - Lets the sub-agent run (with its own tools)
   - Returns control to the supervisor when the sub-agent finishes

This is **not** the same as the supervisor calling a sub-agent's tool directly. The sub-agent gets its own system prompt and runs its own tool-calling loop. It's a true delegation of control.

---

### 4. `Runner.run()` — The Execution Engine

```python
from agents import Runner

result = await Runner.run(supervisor, messages)
final_text = result.final_output
```

`Runner.run()` is the equivalent of the `while` loop in the plain Python agent, but it handles:

- **Multi-agent state** — Tracks which agent is currently active
- **Handoff transitions** — Switches agents when transfer functions are called
- **Tool execution** — Calls `@function_tool` functions and feeds results back
- **Termination** — Stops when the active agent produces a final text response with no pending tool calls or handoffs

The `result` object contains:
- `result.final_output` — The last agent's text response (usually the supervisor's synthesis)
- `result.new_items` — All intermediate steps (tool calls, handoffs, sub-agent responses)
- `result.last_agent` — Which agent produced the final output

#### Comparison: Three Ways to Run the Same Tools

| Aspect | Plain Python | LangGraph | OpenAI Agents SDK |
|--------|-------------|-----------|-------------------|
| **Entry point** | `agent.run(messages)` | `graph.invoke(state)` | `Runner.run(agent, messages)` |
| **Loop** | Your `while` loop | Graph edge traversal | SDK's internal runner |
| **Tool dispatch** | `TOOL_REGISTRY[name](**args)` | Node functions | `@function_tool` auto-dispatch |
| **Multi-agent** | Manual routing | `create_supervisor()` | `Agent(handoffs=[...])` |
| **State** | `list[dict]` you manage | `TypedDict` graph state | SDK-managed context |
| **Tool schema** | Pydantic + manual generation | Auto from LangChain tools | Auto from `@function_tool` |

---

### 5. Server Integration (`agent_server/agent.py` — @invoke/@stream)

The MLflow AgentServer integration is identical to the plain Python app:

```python
from mlflow.genai.agent_server import invoke, stream

@invoke()
async def handle_invoke(request: ResponsesAgentRequest) -> ResponsesAgentResponse:
    messages = [{"role": m.role, "content": m.content} for m in request.input if hasattr(m, "role")]
    result = await Runner.run(supervisor, messages)
    final_text = result.final_output
    # ... wrap in ResponsesAgentResponse
```

The `@invoke`/`@stream` decorators don't care what agent framework produces the response. They just need a function that takes a `ResponsesAgentRequest` and returns text. This means:

- Switching from plain Python to OpenAI Agents SDK only changes the *inside* of the handler
- The server, frontend, deployment config, and client code all stay the same
- You could even A/B test different frameworks behind the same endpoint

---

## How This Compares

| Aspect | Plain Python | LangGraph Supervisor | OpenAI SDK Supervisor |
|---|---|---|---|
| **Agent definition** | Class with `__init__` | `create_react_agent()` | `Agent(name=, tools=)` |
| **Tool definition** | Pydantic + async function | LangChain tools | `@function_tool` decorator |
| **Multi-agent** | Manual `if/else` routing | `create_supervisor()` graph | `handoffs=[]` parameter |
| **Delegation** | Function calls | Graph edges + state | Transfer functions |
| **State management** | `list[dict]` | `TypedDict` graph state | SDK-internal |
| **Prompt engineering** | 100% manual | Partially handled by `create_supervisor` | `RECOMMENDED_PROMPT_PREFIX` |
| **Lines of code** | ~140 (loop + schema) | ~50 (graph setup) | ~30 (agent + runner) |
| **Debugging** | `print(conversation)` | LangSmith traces | `result.new_items` |
| **Streaming** | Manual async generator | `stream_mode="updates"` | `Runner.run_streamed()` |
| **Learning curve** | Lowest (just Python) | Medium (graph model) | Medium (SDK concepts) |
| **Vendor lock-in** | None | LangChain ecosystem | OpenAI SDK (works with any OpenAI-compatible endpoint) |

**When to use the OpenAI Agents SDK:**
- You want multi-agent orchestration with minimal code
- Your team is already familiar with OpenAI's API conventions
- You want handoffs without implementing the routing logic yourself
- You're using Databricks endpoints (the SDK works with any OpenAI-compatible API)

**When to use LangGraph instead:**
- You need complex graph topologies (cycles, conditional branching, parallel execution)
- You want built-in state persistence (checkpointing, memory)
- You need fine-grained control over agent communication patterns
- You're already in the LangChain ecosystem

**When to use plain Python instead:**
- You want to understand exactly what's happening at every step
- You need maximum control over the LLM interaction
- Your use case is simple enough that a framework adds unnecessary complexity
- You want zero dependency on any agent framework

---

## Key Takeaways

1. **The OpenAI Agents SDK reduces multi-agent boilerplate to declarations.** Instead of writing routing logic, you declare `handoffs=[agent1, agent2]` and the SDK generates transfer functions, manages state transitions, and handles the execution loop.

2. **`@function_tool` eliminates schema generation code.** Compare the ~60 lines of Pydantic models + manual schema building in the plain Python version to a single decorator. The trade-off is less control over schema details.

3. **Handoffs are "transfer functions" under the hood.** The SDK creates tools like `transfer_to_company_info_agent` that the LLM calls to delegate work. This means the LLM's existing function-calling capability drives multi-agent coordination — no new protocol needed.

4. **The supervisor never touches tools directly.** It only decides which agent to hand off to. This separation of concerns (planning vs execution) is the architectural insight behind the supervisor pattern.

5. **Same tools, same server, different orchestration.** The tool implementations (`company_info`, `sec_search`, etc.) are nearly identical across all three apps. The `@invoke`/`@stream` server integration is identical. Only the orchestration layer changes — which is exactly what a framework should abstract.

6. **`RECOMMENDED_PROMPT_PREFIX` solves a real problem.** Without it, the LLM doesn't know the handoff protocol exists. This is analogous to including `{"role": "system", "content": "..."}` in the plain Python agent — someone has to tell the LLM what tools are available and how to use them.

---

## Exercises — Architecture & Vibe Coding

### 1. Trace the Handoff Path

Run the supervisor with the query "What are NVIDIA's key risk factors and how has their revenue grown?" Use `result.new_items` to trace the execution:

- Which agent did the supervisor hand off to first?
- Did it use multiple agents or just one?
- How many total LLM calls were made (supervisor + sub-agents)?
- What would happen if you removed the SEC retriever from the handoffs list?

**Reflection:** Does the supervisor make good delegation decisions? How would you improve its planning prompt to ensure it consults multiple agents for complex questions?

### 2. Handoff vs Direct Tools — Design Trade-off

Imagine you add a fifth tool: `portfolio_tracker` that returns a user's stock positions. Should it:

**(a)** Become a new sub-agent with its own handoff?
**(b)** Be added as a direct tool on the supervisor?
**(c)** Be added to the `financial_analyst_agent`?

For each option, consider:
- Does the tool need specialized instructions?
- Does it make sense for the supervisor to delegate this?
- What happens to the supervisor's prompt as you add more handoffs?

### 3. Compare Supervisor Behavior Across Frameworks

Ask the same question to all three apps (plain Python, LangGraph, OpenAI SDK):

> "Compare Apple and Microsoft's risk factors from their latest 10-K filings and their recent stock performance."

For each:
- How many tool calls were made?
- Did it search for both companies, or just one?
- How was the final response structured?
- Which version produced the best research output?

**Reflection:** The same tools and the same LLM produce different results depending on orchestration. Why? What does this tell you about the value of architectural decisions vs prompt engineering?

### 4. Vibe Coding: Add a New Sub-Agent

Use Claude Code to add a `competitive_analysis_agent` that:
- Has access to both `company_info` and `sec_search` tools
- Is instructed to compare companies within the same sector
- Gets added to the supervisor's handoffs

Describe the intent to Claude Code in one sentence and see what happens. Then refine. Questions to consider:
- Did Claude Code update all the right files (sub_agents.py, agent.py)?
- Did it add the new agent to the handoffs list?
- Did it write appropriate instructions for the new agent?
- How would you test that the supervisor actually uses the new agent?

### 5. Failure Mode: What Happens When a Sub-Agent Fails?

The current implementation has no explicit error handling for sub-agent failures. Think through:
- What happens if `VectorSearchClient` throws an exception inside `sec_search`?
- Does the SDK propagate the error to the supervisor?
- Does the supervisor try a different agent, or does the whole run fail?
- How would you add graceful degradation? (Hint: look at `Runner.run()` error handling options)

Design your error handling strategy in plain English first. Then ask Claude Code to implement it.

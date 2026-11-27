# Learning Guide: OpenAI Agents SDK — Swarm (Peer-to-Peer Handoffs)

## What You'll Learn

- **How swarm/peer-to-peer handoffs work** — agents route directly to each other without a central coordinator
- **Triage agent pattern** — a tool-less entry point that classifies and routes user queries
- **Circular agent references** — how to wire up bidirectional handoffs between peers
- **When swarm beats supervisor** — architectural trade-offs, failure modes, and design decisions
- **How the OpenAI Agents SDK `Runner` resolves handoff chains** — from triage through specialists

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
                    User Question
                         │
                         ▼
                  ┌──────────────┐
                  │ triage_agent │   (no tools — only handoffs)
                  └──────┬───────┘
                         │ routes to best specialist
           ┌─────────────┼─────────────┬─────────────┐
           ▼             ▼             ▼             ▼
    ┌─────────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐
    │ company_info│ │   sec    │ │financial │ │   web    │
    │   _agent    │ │retriever │ │ analyst  │ │ search   │
    │             │ │  _agent  │ │  _agent  │ │  _agent  │
    └──────┬──────┘ └────┬─────┘ └────┬─────┘ └────┬─────┘
           │◄────────────┼────────────┼────────────►│
           │─────────────┼────────────►│            │
           │             │◄───────────┼────────────►│
           │◄────────────┼────────────►│            │
           └─────────────┴────────────┴────────────┘
                    Peer-to-peer handoffs
                  (each can reach any other)
```

**Key difference from supervisor:** In the supervisor pattern, all agents report back to a central coordinator. In the swarm pattern, specialists talk directly to each other. The triage agent is just the entry point — once it hands off, it's out of the picture.

---

## Code Walkthrough

### 1. Tool Definitions (`agent_server/tools.py`)

The tools are identical to the supervisor app. The swarm pattern changes **how agents are wired**, not what tools they use.

```python
from agents import function_tool

@function_tool
def company_info(ticker: str, search_type: str = "ticker") -> str:
    """Look up S&P 500 company information."""
    # ... calls UC function

@function_tool
def sec_search(query: str, ticker: str = "", year: str = "") -> str:
    """Search SEC 10-K filings."""
    # ... calls Vector Search

@function_tool
async def financial_query(query: str) -> str:
    """Query financial statements via Genie."""
    # ... calls Genie API

@function_tool
def web_search(query: str) -> str:
    """Search web for recent news."""
    # ... calls Tavily via UC function
```

Each `@function_tool` auto-generates an OpenAI-compatible JSON schema from the function signature and docstring.

### 2. The Swarm Agents (`agent_server/swarm_agents.py`)

This is where the swarm pattern shines. Three key steps:

#### Step 1: Create Specialist Agents with Empty Handoffs

```python
company_info_agent = Agent(
    name="company_info_agent",
    instructions=RECOMMENDED_PROMPT_PREFIX + "\n\n" + _company_prompt,
    tools=[company_info],
    handoffs=[],  # placeholder — wired up in step 2
    model=_llm_endpoint,
)

sec_retriever_agent = Agent(
    name="sec_retriever_agent",
    instructions=RECOMMENDED_PROMPT_PREFIX + "\n\n" + _sec_prompt,
    tools=[sec_search],
    handoffs=[],
    model=_llm_endpoint,
)
# ... same for financial_analyst_agent, web_search_agent
```

You can't pass circular references at construction time (Agent A needs Agent B, but Agent B needs Agent A). So we create all agents first with `handoffs=[]`.

#### Step 2: Wire Up Peer-to-Peer Handoffs

```python
company_info_agent.handoffs = [sec_retriever_agent, financial_analyst_agent, web_search_agent]
sec_retriever_agent.handoffs = [company_info_agent, financial_analyst_agent, web_search_agent]
financial_analyst_agent.handoffs = [company_info_agent, sec_retriever_agent, web_search_agent]
web_search_agent.handoffs = [company_info_agent, sec_retriever_agent, financial_analyst_agent]
```

Now every specialist can hand off to any other specialist. This is a fully connected graph (minus self-loops).

#### Step 3: Create the Triage Agent

```python
triage_agent = Agent(
    name="triage_agent",
    instructions=RECOMMENDED_PROMPT_PREFIX + "\n\n" + _triage_prompt,
    handoffs=[company_info_agent, sec_retriever_agent, financial_analyst_agent, web_search_agent],
    model=_llm_endpoint,
)
```

The triage agent has **no tools** — it can only analyze the user's question and hand off. This prevents it from trying to answer questions itself.

### 3. The Agent Entrypoint (`agent_server/agent.py`)

The entrypoint is simpler than the supervisor's because the `Runner` handles all the handoff routing:

```python
from agents import Runner
from agent_server.swarm_agents import triage_agent

@invoke()
async def handle_invoke(request: ResponsesAgentRequest) -> ResponsesAgentResponse:
    messages = [{"role": m.role, "content": m.content} for m in request.input
                if hasattr(m, "role") and hasattr(m, "content")]

    # Runner handles: triage → specialist → (optional peer handoff) → final output
    result = await Runner.run(triage_agent, messages)
    final_text = result.final_output if isinstance(result.final_output, str) else str(result.final_output)
    # ... return ResponsesAgentResponse
```

`Runner.run()` follows the full handoff chain:
1. Triage agent receives the user question
2. Triage hands off to (say) `sec_retriever_agent`
3. SEC retriever does its work, maybe hands off to `financial_analyst_agent`
4. Financial analyst produces the final answer
5. `result.final_output` contains that answer

The caller doesn't need to know which agents were involved.

### 4. Handoff Prompting (`RECOMMENDED_PROMPT_PREFIX`)

```python
from agents.extensions.handoff_prompt import RECOMMENDED_PROMPT_PREFIX
```

This prefix tells each agent about the handoff mechanism. Without it, the LLM wouldn't know it can transfer control to other agents. The SDK provides this as a convenience — it describes the handoff protocol in the system prompt so the LLM knows how to use `transfer_to_<agent_name>` tool calls.

---

## How This Compares

| Aspect | Supervisor Pattern | Swarm Pattern |
|--------|-------------------|---------------|
| **Routing** | Central supervisor plans & delegates | Triage routes once, then agents self-organize |
| **Communication** | Hub-and-spoke (all through supervisor) | Peer-to-peer (direct agent-to-agent) |
| **Synthesis** | Supervisor combines results from all agents | Final specialist produces the response directly |
| **Latency** | Higher for multi-agent (supervisor overhead) | Lower for single-agent queries (no round-trips) |
| **Complexity** | Simpler agent definitions (no peer awareness) | Each agent needs handoff awareness in its prompt |
| **Control** | Tight — supervisor decides everything | Loose — agents decide when to escalate |
| **Best for** | Complex multi-source research | Queries that naturally route to one specialist |

### Example: "What sector is Tesla in?"

**Supervisor path:** User → Supervisor (plans) → company_info_agent → Supervisor (synthesizes) → User
- 4 LLM calls minimum

**Swarm path:** User → triage_agent → company_info_agent → User
- 2 LLM calls minimum

### Example: "Analyze NVIDIA's risk factors and recent financials"

**Supervisor path:** User → Supervisor → sec_retriever → Supervisor → financial_analyst → Supervisor (synthesizes) → User
- 6 LLM calls, supervisor synthesizes

**Swarm path:** User → triage → sec_retriever → financial_analyst → User
- 4 LLM calls, financial_analyst produces final answer (no central synthesis)

---

## Key Takeaways

### When Swarm Beats Supervisor

1. **Simple routing queries** — "What sector is Tesla in?" goes straight to one agent, no supervisor overhead
2. **Latency-sensitive apps** — Fewer round-trips through a coordinator
3. **Clear domain boundaries** — When each question naturally belongs to one specialist
4. **Organic multi-step flows** — Agent A naturally leads to Agent B (e.g., company lookup → financial analysis)

### When Supervisor Beats Swarm

1. **Complex multi-source synthesis** — Supervisor can gather from 3+ agents and combine
2. **Research planning** — Supervisor can strategize which agents to consult
3. **Quality control** — Supervisor reviews and validates agent outputs before responding
4. **Deterministic execution** — Supervisor controls the exact order of operations

### Failure Modes to Watch For

1. **Infinite handoff loops** — Agent A hands to Agent B, which hands back to Agent A. Mitigate with clear "respond directly if your answer is complete" instructions.
2. **Lost context** — Each handoff carries the full conversation, but agents may not know what previous agents already found. Mitigate with agents summarizing their findings before handing off.
3. **No synthesis** — In a swarm, the last agent to run produces the response. If a query needs data from multiple agents, the final agent only sees what was gathered along the handoff chain — it can't "pull" from an agent it hasn't been handed off to.

---

## Exercises

### Architecture Exercise
1. Draw the handoff graph for a query like "Compare AAPL and MSFT: sector info, 10-K risks, and recent news." Which agent chain would the swarm follow? Would you miss any data compared to the supervisor pattern?
2. Design a 5th specialist agent (e.g., a "report writer") that all other agents hand off to as a final step. How would this change the swarm's behavior?

### Vibe-Coding Exercise
1. Add a `max_turns` parameter to `Runner.run()` to prevent infinite handoff loops. What's a reasonable limit?
2. Modify the triage agent to handle multi-part questions by handing off to the FIRST specialist, then letting the chain continue naturally.
3. Add a new specialist that combines data from multiple sources (a mini-synthesizer). Wire it into the handoff graph and test with a comparative analysis query.

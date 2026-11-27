# Learning Guide: LangGraph Agent with Memory

## What You'll Learn

- **Short-term memory (checkpointer)** — how `thread_id` maintains conversation state within a session so agents can handle follow-up questions
- **Long-term memory (store)** — how a key-value store persists user preferences and facts across separate sessions
- **Memory tools** — how to expose memory read/write/delete operations as tools that agents can invoke
- **Lakebase integration** — connecting LangGraph's Postgres-backed checkpointer and store to Databricks Lakebase
- **Graceful fallbacks** — designing agents that work locally (in-memory) and in production (Lakebase) with the same code

## Prerequisites

- Familiarity with the [LangGraph supervisor agent](learning-langgraph-supervisor.md) — this guide extends that pattern with memory
- Understanding of `create_supervisor`, `create_agent`, and the MCP tool integration from the previous guide
- Python 3.12+, `uv`, Databricks workspace with all resources set up (see `docs/workspace_setup_guide.md`)

## Architecture Overview

```
                        User Query + thread_id
                            │
                            ▼
                    ┌───────────────┐
                    │  Supervisor   │  ← Plans + delegates + uses memory context
                    │  (Claude)     │
                    └───┬───┬───┬───┘
                        │   │   │
           ┌────────────┘   │   └────────────┐
           ▼                ▼                ▼
    ┌─────────────┐  ┌────────────┐  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐
    │ Company Info │  │ SEC Doc    │  │ Financial   │  │ Web Search  │  │ Memory      │
    │ Agent       │  │ Retriever  │  │ Metrics     │  │ Agent       │  │ Agent       │
    └─────────────┘  └────────────┘  └─────────────┘  └─────────────┘  └──────┬──────┘
                                                                              │
                                                                    ┌────────┴────────┐
                                                                    ▼                 ▼
                                                            ┌─────────────┐   ┌─────────────┐
                                                            │ Short-term  │   │ Long-term   │
                                                            │ Checkpointer│   │ Key-Value   │
                                                            │ (thread_id) │   │ Store       │
                                                            │             │   │ (user prefs)│
                                                            └──────┬──────┘   └──────┬──────┘
                                                                   │                 │
                                                                   └────────┬────────┘
                                                                            ▼
                                                                    ┌─────────────┐
                                                                    │  Lakebase   │
                                                                    │  (Postgres) │
                                                                    └─────────────┘
```

**Key difference from the supervisor agent:** The supervisor agent is stateless — each request starts fresh. This agent adds two memory layers:
1. **Checkpointer** (automatic): Saves the full conversation graph state keyed by `thread_id`. Enables multi-turn conversations ("Tell me about AAPL" → "Now compare that to NVDA").
2. **Store** (explicit, via tools): A key-value store that the memory agent can read/write. Persists user preferences across sessions ("Remember I'm interested in AI stocks").

```
Stateless agent:   Request → Process → Response (no state retained)
Checkpointed:      Request → Process → Response → State saved for thread_id
                   Next request with same thread_id → sees previous conversation
Full memory:       Checkpointed + long-term store for cross-session preferences
```

---

## Code Walkthrough

### 1. Short-Term Memory: The Checkpointer (`agent_server/agent.py:119-134`)

#### What a Checkpointer Does

A checkpointer serializes the entire LangGraph state (all messages, tool calls, agent responses) after every node execution. When the same `thread_id` comes back, the graph resumes from where it left off.

```python
async def get_checkpointer():
    conn_string = _get_lakebase_connection_string()
    if conn_string:
        from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
        saver = AsyncPostgresSaver.from_conn_string(conn_string)
        await saver.setup()   # Creates checkpoint tables if they don't exist
        return saver
    return MemorySaver()      # In-memory fallback for local dev
```

**How it works:**
1. After each graph node runs, the checkpointer saves the state (messages, metadata) to Postgres
2. On the next request with the same `thread_id`, the checkpointer loads the previous state
3. The supervisor sees the full conversation history and can handle follow-ups naturally

**Using it:**
```python
# Compile the graph WITH a checkpointer
graph = supervisor.compile(checkpointer=checkpointer)

# Every request must include a thread_id in config
config = {"configurable": {"thread_id": "user-123-session-abc"}}
result = await graph.ainvoke({"messages": messages}, config=config)
```

**Compare to the stateless supervisor:** In the supervisor app, `supervisor.compile()` is called without a checkpointer. Each request is independent — the agent can't reference previous turns. Adding `checkpointer=checkpointer` is a one-line change that enables full conversation continuity.

#### Thread ID Extraction (`agent_server/agent.py:270-274`)

```python
thread_id = "default"
if hasattr(request, "custom_inputs") and request.custom_inputs:
    thread_id = request.custom_inputs.get("thread_id", "default")

config = {"configurable": {"thread_id": thread_id}}
```

The `thread_id` comes from the caller via `custom_inputs`. This allows:
- Same user, same browser tab → same `thread_id` → conversation continues
- Same user, new tab → new `thread_id` → fresh conversation
- Different user → different `thread_id` → isolated conversations

### 2. Long-Term Memory: The Store (`agent_server/agent.py:137-153`)

#### What a Store Does

The store is a key-value database keyed by `(namespace, key)` pairs. Unlike the checkpointer (which saves graph state automatically), the store is *explicitly* read/written by agents via tools.

```python
async def get_store():
    conn_string = _get_lakebase_connection_string()
    if conn_string:
        from langgraph.store.postgres.aio import AsyncPostgresStore
        store = AsyncPostgresStore.from_conn_string(conn_string)
        await store.setup()
        return store
    return InMemoryStore()
```

**Data model:**
```
Namespace: ("user_memory", "user-123")
  Key: "portfolio"     → {"content": "I track NVDA, AAPL, and MSFT"}
  Key: "preferences"   → {"content": "I prefer value investing with focus on dividends"}
  Key: "watchlist"     → {"content": "Watching AMD for potential entry point"}
```

**Compare to checkpointer:**

| Aspect | Checkpointer (Short-term) | Store (Long-term) |
|--------|--------------------------|-------------------|
| **What's stored** | Full graph state (messages, tool calls) | User-defined key-value pairs |
| **Scope** | One conversation thread | Across all threads/sessions |
| **How it's accessed** | Automatic (transparent to agents) | Via explicit tools (get/save/delete) |
| **Key** | `thread_id` | `(namespace, topic)` |
| **When it's written** | After every graph node | When an agent decides to save |
| **Typical data** | "User asked about AAPL, then asked to compare with NVDA" | "User prefers tech stocks, follows AI sector" |

### 3. Memory Tools (`agent_server/memory_tools.py`)

The memory tools give agents explicit access to the long-term store. They're standard LangChain `@tool` functions.

```python
@tool
def get_user_memory(user_id: str, topic: Optional[str] = None) -> str:
    """Retrieve stored memories about a user. Optionally filter by topic."""
    if _store is None:
        return json.dumps({"status": "unavailable", ...})
    namespace = ("user_memory", user_id)
    if topic:
        item = _store.get(namespace, topic)
        ...
    else:
        items = _store.search(namespace)
        ...

@tool
def save_user_memory(user_id: str, topic: str, content: str) -> str:
    """Save a memory about the user for future reference."""
    _store.put(namespace, topic, {"content": content})
    ...

@tool
def delete_user_memory(user_id: str, topic: str) -> str:
    """Delete a specific memory about the user."""
    _store.delete(namespace, topic)
    ...
```

**Key design decisions:**

1. **Module-level store reference**: `set_store()` is called once during `init_agent()` to inject the store. This avoids passing the store through every function signature.

2. **JSON return format**: Tools return JSON strings with a `status` field (`"found"`, `"saved"`, `"unavailable"`). This gives the LLM structured output it can reason about.

3. **Graceful degradation**: When `_store is None` (no Lakebase configured), tools return a helpful message instead of crashing. The agent still works — it just can't persist memories.

4. **Topic-based organization**: Memories are keyed by topic (`"portfolio"`, `"preferences"`, `"watchlist"`), making them easy to retrieve selectively.

### 4. The Memory Agent (`agent_server/agent.py:235-241`)

```python
agents.append(create_agent(
    model=ChatDatabricks(endpoint=SUPERVISOR_LLM_ENDPOINT),
    tools=memory_tools,
    system_prompt=MEMORY_AGENT_PROMPT,
    name="memory_agent"
))
```

The memory agent is a standard sub-agent with the three memory tools. The supervisor delegates to it when:
- Users reference past context ("the companies I follow", "like we discussed")
- Users express preferences ("I'm interested in tech stocks")
- The supervisor needs context to personalize a response

**The memory agent's prompt** instructs it to:
- Search broadly first (no topic filter), then narrow down
- Use consistent topic keys
- Summarize findings rather than returning raw JSON

### 5. Lakebase Connection (`agent_server/agent.py:105-117`)

```python
def _get_lakebase_connection_string() -> str | None:
    conn = os.environ.get("LAKEBASE_CONNECTION_STRING")
    if conn:
        return conn
    # Construct from PG* env vars (set by Databricks Apps database binding)
    pg_host = os.environ.get("PGHOST")
    pg_user = os.environ.get("PGUSER")
    pg_db = os.environ.get("PGDATABASE", "databricks_postgres")
    pg_port = os.environ.get("PGPORT", "5432")
    if pg_host and pg_user:
        return f"postgresql://{pg_user}@{pg_host}:{pg_port}/{pg_db}?sslmode=require"
    return None
```

**Two connection paths:**

1. **Explicit `LAKEBASE_CONNECTION_STRING`** — set manually for custom setups
2. **Individual `PG*` variables** — automatically set by Databricks Apps when a database resource is bound in `databricks.yml`

When deployed to Databricks with the Lakebase database resource uncommented in `databricks.yml`, the `PGHOST`, `PGUSER`, etc. variables are auto-injected. No manual configuration needed.

**Local development:** Neither path is available, so `get_checkpointer()` and `get_store()` fall back to in-memory implementations. Conversation continuity works within a session but doesn't survive server restarts.

### 6. The Supervisor's Memory-Aware Prompt

The supervisor prompt (in `agent_config.yaml`) includes memory-specific instructions:

```yaml
## Memory-Aware Behavior

When a user asks a question:
1. **Check memory first** — If the question references past context, delegate to memory_agent
2. **Save important preferences** — When users express preferences, delegate to memory_agent
3. **Personalize responses** — Use recalled memories to tailor research focus
```

This is the key to making memory *useful* — without these instructions, the supervisor would never think to consult the memory agent. The prompt teaches it *when* memory is relevant.

---

## How This Compares

| Aspect | Stateless Supervisor | Memory-Enabled Supervisor |
|---|---|---|
| **Conversation continuity** | None — each request is independent | Checkpointer maintains full thread state |
| **User preferences** | Lost after each request | Stored in key-value store across sessions |
| **Multi-turn queries** | Must repeat context each time | "Now compare that to NVDA" just works |
| **Personalization** | None | Recalls interests, watchlists, style |
| **Storage backend** | None | Lakebase (Postgres) or in-memory fallback |
| **Extra sub-agents** | 4 research agents | 4 research + 1 memory agent |
| **Extra dependencies** | None | `langgraph-checkpoint-postgres` |
| **Code overhead** | ~200 lines | ~280 lines (+memory tools, +init logic) |

**When you need memory:**
- Chat applications where users expect conversation continuity
- Research workflows where users build context over multiple sessions
- Personalized agents that learn user preferences over time
- Any scenario where "remember X" and "what did I say about Y" should work

**When stateless is enough:**
- Single-shot queries (API endpoints, batch processing)
- Anonymous or one-time users
- Cost-sensitive deployments (no database needed)
- Simple Q&A where context doesn't improve quality

---

## Key Files Reference

| File | Lines | Purpose |
|------|-------|---------|
| `agent_server/agent.py` | ~280 | Supervisor setup + memory init + checkpointer + store |
| `agent_server/memory_tools.py` | ~100 | get/save/delete memory tools for long-term store |
| `agent_server/utils.py` | ~126 | MCP sanitization, stream processing, auth helpers |
| `agent_server/self_query_retriever.py` | ~165 | Natural language → metadata filters for Vector Search |
| `agent_server/agent_config.yaml` | ~220 | Agent prompts, LLM endpoints, memory config |
| `agent_server/start_server.py` | ~25 | MLflow AgentServer entry point |

---

## Key Takeaways

1. **Short-term memory is a one-line addition.** Adding `checkpointer=checkpointer` to `supervisor.compile()` and passing `thread_id` in the config is all it takes to enable conversation continuity. The checkpointer handles serialization, storage, and recovery transparently.

2. **Long-term memory requires explicit tools.** Unlike the checkpointer (automatic), the key-value store is accessed via tools that agents invoke. This gives you control over *what* gets stored (not everything — just preferences, facts, and context that should survive across sessions).

3. **Graceful fallback is essential.** The same code runs locally (in-memory) and in production (Lakebase). The `get_checkpointer()` and `get_store()` functions try Postgres first, then fall back. This means developers don't need a database to work on the agent locally.

4. **The supervisor prompt drives memory usage.** Without explicit instructions about *when* to check/save memory, the supervisor won't use the memory agent. The prompt is the control mechanism — it teaches the supervisor to check memory for context-dependent queries and save preferences when users express them.

5. **Storage has cost and privacy implications.** Lakebase databases have compute costs (~$0.70/hour for CU_1). User memories persist until explicitly deleted. Consider: what should be stored? For how long? Who can access it? Build in `delete_user_memory` from day one.

6. **Thread IDs define memory boundaries.** Same `thread_id` = same conversation. Choose your ID strategy carefully: per-browser-tab (isolated sessions), per-user (shared context), or per-topic (grouped research). The ID scheme determines the user experience.

---

## Exercises

### Architecture Exercises

#### 1. Map the Memory Flow
Trace what happens when a user sends these three messages in sequence (same thread_id):
1. "Remember that I'm focused on AI chip companies"
2. "Analyze NVIDIA's latest 10-K risk factors"
3. "How does that compare to the other companies I follow?"

For each message, identify: which agent handles it, what's read from memory, what's saved to memory, and what state the checkpointer stores.

#### 2. Design Memory Namespaces
The current implementation uses `("user_memory", user_id)` as the namespace. Propose a richer namespace scheme that separates:
- Research context (temporary, tied to a research project)
- User preferences (permanent, applies to all sessions)
- Portfolio data (semi-permanent, updated periodically)

How would you modify `memory_tools.py` to support this?

### Vibe-Coding Exercises

#### 3. Add Memory Expiration
Modify `save_user_memory` to include a `created_at` timestamp in the stored value. Add a `cleanup_expired_memories` tool that deletes memories older than N days. When would the supervisor call this?

#### 4. Add Memory Search
The current `get_user_memory` retrieves by exact topic key. Add a `search_user_memories` tool that does a substring search across all memory values for a user. This would let the agent find relevant memories even when it doesn't know the exact topic key.

#### 5. Replace In-Memory Fallback with SQLite
The `InMemoryStore` fallback loses data on restart. Replace it with a SQLite-backed store for local development. This gives you persistence without needing Lakebase.
```python
# Hint: langgraph has SQLite checkpointer support
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
```

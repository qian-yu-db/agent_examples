# Learning Guide: Claude SDK Agentic Loop

## What You'll Learn

- **How Claude models work on Databricks vs through the native Anthropic API** — same model, two different tool-calling wire formats
- **The OpenAI-compatible path (production)**: Claude on Databricks uses `chat.completions.create()` with `tool_calls`/`role: "tool"` — identical to the plain Python agent
- **The native Anthropic path (learning)**: Claude's own API uses `tool_use`/`tool_result` content blocks — a fundamentally different message structure
- **When to use which**: Databricks proxy for production deployments, native API for direct Anthropic integration
- **How to define tools in both formats**: OpenAI's `parameters` vs Claude's `input_schema`

## Prerequisites

- Python 3.12+
- `uv` package manager
- A Databricks workspace with:
  - A serving endpoint (e.g., `databricks-claude-sonnet-4`)
  - Unity Catalog functions for company search and web search
  - A Vector Search index with SEC 10-K filings
  - A Genie space for financial statement queries
- (Optional) An Anthropic API key, if you want to try the native path

## Architecture Overview

```
                         ┌──────────────────────────────────────┐
                         │      ClaudeAgenticLoopAgent           │
                         │           agent.py:run()              │
                         └──────────────────┬───────────────────┘
                                            │
                            ┌───────────────┴───────────────┐
                            │                               │
                   PRODUCTION PATH                  LEARNING PATH
                  (what actually runs)              (commented out)
                            │                               │
                            ▼                               ▼
                 ┌────────────────────┐          ┌────────────────────┐
                 │    Databricks      │          │   Anthropic API    │
                 │  OpenAI-compatible │          │  (native format)   │
                 │    endpoint        │          │                    │
                 └────────┬───────────┘          └────────┬───────────┘
                          │                               │
                 tool_calls on message           tool_use content blocks
                 role: "tool" results            tool_result in user msg
                          │                               │
                          └───────────┬───────────────────┘
                                      │
                                      ▼
                             ┌─────────────────┐
                             │  Same 4 tools   │
                             │  Same registry  │
                             │  Same results   │
                             └─────────────────┘
                              company_info
                              sec_search
                              financial_query
                              web_search
```

**The loop is the same in both paths:**

```
1. User sends message
2. Agent builds conversation
3. LOOP (up to max_iterations):
   a. Send conversation to Claude
   b. Claude responds with either:
      - Final text → RETURN it
      - Tool requests → continue to step (c)
   c. Append Claude's response to conversation
   d. Execute each requested tool
   e. Append results in the format Claude expects
   f. Go back to step (a)
4. If loop exhausts → return fallback
```

The only difference is **how tool requests and results are formatted** on the wire.

---

## Code Walkthrough — Via Databricks (OpenAI-Compatible)

This is the production path. Claude on Databricks uses the exact same format as the plain Python agent.

### The Tool-Calling Loop

```python
# Call Claude through Databricks' OpenAI-compatible endpoint
response = self.client.chat.completions.create(
    model=self.llm_endpoint,        # "databricks-claude-sonnet-4"
    messages=conversation,
    tools=self.tool_schemas,         # OpenAI format: {"type": "function", ...}
)

choice = response.choices[0]
assistant_msg = choice.message

# Check for tool_calls — same as OpenAI
if not assistant_msg.tool_calls:
    return assistant_msg.content     # Final answer

# Execute tools and append results — same role: "tool" format
for tool_call in assistant_msg.tool_calls:
    fn_name = tool_call.function.name
    fn_args = json.loads(tool_call.function.arguments)
    result = await self.tool_registry[fn_name](**fn_args)

    conversation.append({
        "role": "tool",
        "tool_call_id": tool_call.id,
        "content": result,
    })
```

This is **identical** to `plain-python-agent-app/agent_server/agent.py`. The only difference is the model name on the endpoint.

### Tool Schema Format (OpenAI)

```json
{
    "type": "function",
    "function": {
        "name": "sec_search",
        "description": "Search SEC 10-K filings...",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "ticker": {"type": "string"}
            },
            "required": ["query"]
        }
    }
}
```

---

## Code Walkthrough — Via Anthropic SDK (Native)

This path is included as commented-out code in `agent.py` for learning. It shows how the same agent works with Claude's own API.

### The Native Tool-Calling Loop

```python
import anthropic

client = anthropic.Anthropic()    # Uses ANTHROPIC_API_KEY env var

response = client.messages.create(
    model="claude-sonnet-4-20250514",
    max_tokens=4096,
    system=self.system_prompt,    # System prompt is a PARAMETER, not a message
    messages=conversation,
    tools=claude_tools,           # Claude format: {"name": ..., "input_schema": ...}
)

# Check stop_reason — "tool_use" means Claude wants to call tools
if response.stop_reason != "tool_use":
    text_blocks = [b.text for b in response.content if b.type == "text"]
    return "\n".join(text_blocks)

# Append assistant response — content is a LIST of typed blocks
conversation.append({
    "role": "assistant",
    "content": response.content,  # [TextBlock(...), ToolUseBlock(...)]
})

# Execute tools — results go in a USER message as tool_result blocks
tool_results = []
for block in response.content:
    if block.type != "tool_use":
        continue

    fn_name = block.name
    fn_args = block.input          # Already a dict! (not a JSON string)
    result = await self.tool_registry[fn_name](**fn_args)

    tool_results.append({
        "type": "tool_result",
        "tool_use_id": block.id,
        "content": result,
    })

# Tool results are a USER message (not role: "tool")
conversation.append({
    "role": "user",
    "content": tool_results,
})
```

### Tool Definition Format (Claude Native)

```json
{
    "name": "sec_search",
    "description": "Search SEC 10-K filings...",
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "ticker": {"type": "string"}
        },
        "required": ["query"]
    }
}
```

Note: **no `"type": "function"` wrapper** — Claude's format is flatter.

---

## Format Comparison Table

| Aspect | OpenAI / Databricks Format | Claude Native Format |
|--------|---------------------------|---------------------|
| **API call** | `client.chat.completions.create()` | `client.messages.create()` |
| **System prompt** | `{"role": "system", "content": "..."}` in messages | `system=` parameter |
| **Tool definitions** | `{"type": "function", "function": {"parameters": ...}}` | `{"name": ..., "input_schema": ...}` |
| **Tool call signal** | `message.tool_calls` list is non-empty | `response.stop_reason == "tool_use"` |
| **Tool call location** | `message.tool_calls[i].function.name` | Content block with `type: "tool_use"`, `block.name` |
| **Tool arguments** | JSON string: `tool_call.function.arguments` | Parsed dict: `block.input` |
| **Tool result role** | `"role": "tool"` | `"role": "user"` with `tool_result` content blocks |
| **Tool result ID** | `"tool_call_id": "call_xxx"` | `"tool_use_id": "toolu_xxx"` |
| **Response text** | `response.choices[0].message.content` | `response.content` blocks with `type: "text"` |
| **Multiple tool calls** | Array of `tool_calls` on one message | Multiple `tool_use` blocks in `content` |

---

## How This Compares

| Aspect | Plain Python + OpenAI Format | Claude SDK Agentic Loop |
|--------|------------------------------|------------------------|
| **Model** | Any model on Databricks | Claude specifically |
| **Wire format** | OpenAI chat completions | Same (via Databricks) — Claude native shown for learning |
| **Tool schemas** | OpenAI format only | Both OpenAI and Claude native (`get_claude_tool_definitions()`) |
| **Loop logic** | While loop with tool_calls | Identical while loop |
| **Key addition** | — | Commented-out native Anthropic path for comparison |
| **Dependencies** | `databricks-sdk[openai]` | Same + `anthropic` (for learning path) |
| **Test approach** | Mock LLM client | Identical mock pattern |

---

## Key Takeaways

1. **Claude on Databricks uses OpenAI's format.** If you're deploying on Databricks, the tool-calling code is identical whether you use GPT, Claude, or any other model. The Databricks serving endpoint normalizes everything to OpenAI's chat completions format.

2. **Claude's native API has a different philosophy.** Instead of a flat `tool_calls` array on the message, Claude uses typed content blocks (`TextBlock`, `ToolUseBlock`) in the response. Tool results go in a `user` message (not a special `tool` role). This is more explicit but requires different parsing.

3. **The tool implementations don't change.** `TOOL_REGISTRY` and all 4 tool functions are identical regardless of which API you call through. The business logic (querying Vector Search, calling Genie, etc.) is completely decoupled from the wire format.

4. **`get_tool_schemas()` vs `get_claude_tool_definitions()`** — Both generate tool definitions from the same Pydantic models. The only difference is the wrapping: OpenAI uses `{"type": "function", "function": {"parameters": ...}}`, Claude uses `{"name": ..., "input_schema": ...}`. Same JSON Schema underneath.

5. **Arguments: JSON string vs parsed dict.** In the OpenAI format, `tool_call.function.arguments` is a JSON string you must `json.loads()`. In Claude's native format, `block.input` is already a parsed dict. This is a small but important difference that causes bugs if you mix them up.

6. **When to use Databricks proxy vs native API:**
   - **Databricks proxy**: Production deployments, when you want model-agnostic code, when using Databricks' auth/security/monitoring
   - **Native Anthropic API**: When you need Claude-specific features (extended thinking, prompt caching), when calling from outside Databricks, for direct API cost control

---

## Exercises — Architecture & Vibe Coding for Agentic Systems

### 1. Format Translation Challenge

The `tools.py` module includes `get_claude_tool_definitions()` which returns Claude's native format. Without running any code, manually translate this OpenAI tool_calls exchange into Claude's native format:

**OpenAI format (given):**
```python
# Assistant message
{"role": "assistant", "content": None, "tool_calls": [
    {"id": "call_001", "type": "function",
     "function": {"name": "sec_search", "arguments": '{"query": "revenue", "ticker": "aapl"}'}}
]}
# Tool result
{"role": "tool", "tool_call_id": "call_001", "content": '{"results": [...]}'}
```

**Questions:**
- What does the assistant message look like in Claude's format? (Hint: content blocks)
- What does the tool result look like? (Hint: different role, different structure)
- What would the stop_reason be on Claude's response?

### 2. Uncomment and Run the Native Path

If you have an Anthropic API key, try uncommenting `_run_native_anthropic()` in `agent.py` and calling it. Compare the conversation logs between the two paths.

**Observe:**
- How does error handling differ between `json.loads(arguments)` and direct `block.input`?
- When Claude calls multiple tools, how do the tool_result blocks get grouped?
- Does the native API give you any additional metadata (usage, model version)?

### 3. Streaming Comparison

The current agent returns the full response at once. Design a streaming version for both paths:

- **Databricks path**: `client.chat.completions.create(stream=True)` returns chunks
- **Native path**: `client.messages.create(stream=True)` returns `MessageStreamEvent` objects

**Design questions:**
- How would you yield tool execution status updates mid-stream?
- What should the client see while a tool is executing (spinner? progress message?)
- How does the streaming format differ between the two APIs?

### 4. Prompt Caching (Claude-Specific Feature)

Claude's native API supports prompt caching — you can mark parts of the conversation as cacheable so they're not re-processed on every request. This is a Claude-specific optimization not available through the OpenAI-compatible format.

**Design exercise:**
- Which parts of this agent's conversation would benefit from caching? (system prompt? tool definitions? previous tool results?)
- How would you modify `_run_native_anthropic()` to use cache control?
- What's the cost/performance tradeoff? When is caching worth it vs not?

### 5. Build a Format Adapter

Create a module that converts between the two formats bidirectionally:

```python
def openai_to_claude(messages: list[dict], tools: list[dict]) -> tuple[str, list[dict], list[dict]]:
    """Convert OpenAI messages + tools to Claude's format.
    Returns (system_prompt, claude_messages, claude_tools)."""
    ...

def claude_to_openai(system: str, messages: list[dict], tools: list[dict]) -> tuple[list[dict], list[dict]]:
    """Convert Claude messages + tools to OpenAI's format.
    Returns (openai_messages, openai_tools)."""
    ...
```

Use Claude Code to implement this. **Reflection:** How much of the conversion is straightforward renaming vs genuine structural transformation?

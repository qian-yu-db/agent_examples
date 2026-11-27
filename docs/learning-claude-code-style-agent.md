# Learning Guide: Mini Claude Code Agent

## What You'll Learn

- **Bash tool safety** — how to sandbox shell execution with command blocklists, timeouts, and output truncation
- **File persistence patterns** — reading and writing files to Databricks Volumes so user work survives across sessions
- **Markdown-based memory** — a lightweight, human-readable memory system with an index file and topic-based storage
- **Progressive skill loading** — loading domain-specific instruction files on demand to keep the context window focused
- **Context window management** — tracking token usage and summarizing old messages before hitting the LLM's limit
- **How all five components compose into a single agentic loop** — the same loop from the plain Python agent, but with a richer tool surface

## Prerequisites

- Python 3.12+
- `uv` package manager
- A Databricks workspace with:
  - A serving endpoint (e.g., `databricks-claude-sonnet-4`)
  - Unity Catalog functions for company search and web search
  - A Vector Search index with SEC 10-K filings
  - A Genie space for financial statement queries
  - Volumes for file and memory persistence

## Architecture Overview

```
                    ┌──────────────────────────────────────────┐
                    │          ClaudeCodeStyleAgent              │
                    │           agent.py : run()                 │
                    └──────────────────┬───────────────────────┘
                                       │
          ┌──────────────┬─────────────┼─────────────┬──────────────┐
          │              │             │             │              │
          ▼              ▼             ▼             ▼              ▼
   ┌────────────┐ ┌───────────┐ ┌──────────┐ ┌──────────┐ ┌────────────┐
   │  Context   │ │   Skill   │ │  Memory  │ │  System  │ │ Financial  │
   │  Manager   │ │  Loader   │ │  Tools   │ │  Tools   │ │   Tools    │
   │            │ │           │ │          │ │          │ │            │
   │ track_usage│ │ load()    │ │ read()   │ │ bash()   │ │ company()  │
   │ summarize()│ │ match()   │ │ write()  │ │ read_f() │ │ sec_srch() │
   │ should_    │ │ inject()  │ │ search() │ │ write_f()│ │ fin_qry()  │
   │  compress()│ │           │ │          │ │ list_f() │ │ web_srch() │
   └─────┬──────┘ └─────┬─────┘ └────┬─────┘ └────┬─────┘ └─────┬──────┘
         │              │            │            │              │
         └──────────────┴────────────┴────────────┴──────────────┘
                                     │
                              ┌──────┴──────┐
                              │  Tool       │
                              │  Registry   │
                              │             │
                              │ 12 tools    │
                              │ dispatched  │
                              │ by name     │
                              └──────┬──────┘
                                     │
                                     ▼
                              ┌─────────────┐
                              │     LLM     │
                              │   (Claude)  │
                              │             │
                              │ tool_calls  │
                              │ ◄─► results │
                              └─────────────┘
```

**The extended loop:**

```
1. Load memory index → inject into system prompt
2. Match and load relevant skills → append to system prompt
3. User sends message
4. LOOP (up to max_iterations):
   a. Context manager checks token budget
      - If over threshold → summarize older messages, keep recent N
   b. Send conversation to LLM (with all tool schemas)
   c. LLM responds with either:
      - Final text → RETURN
      - tool_calls → continue
   d. For each tool_call:
      - Dispatch via TOOL_REGISTRY
      - bash: validate command → subprocess → capture output → truncate if needed
      - file tools: resolve path against Volume/local fallback → read/write/list
      - memory tools: read/write/search markdown files in memory directory
      - financial tools: same as plain Python agent (company, sec, genie, web)
   e. Append results to conversation
   f. Update token tracking
   g. Go back to (a)
5. If loop exhausts → return fallback with partial results
```

---

## How This Maps to Real Claude Code

| This Project | Real Claude Code | What's Similar | What's Different |
|---|---|---|---|
| `bash_tool.py` | Bash tool | Command blocklist, timeout, output capture | Real CC has full sandbox, PTY, background processes |
| `file_tools.py` | Read / Write / Edit tools | Path-based file access with persistence | Real CC has diff-based Edit, glob search, grep |
| `memory_tools.py` | Auto Memory (`~/.claude/memory/`) | Markdown files with index, topic-based storage | Real CC uses frontmatter types (user, feedback, project, reference) |
| `skill_loader.py` | CLAUDE.md / Rules files | Load instructions from files, inject into context | Real CC loads hierarchically (global → project → directory) |
| `context_manager.py` | Context compression | Summarize old messages when approaching limit | Real CC has 1M tokens, automatic compression, prompt caching |
| `agent.py` loop | Claude's agentic behavior | While-loop dispatching tool calls by name | Real CC is trained specifically for agentic behavior |
| `agent_config.yaml` | Settings / config | YAML-based configuration | Real CC uses JSON settings + environment variables |
| `tool_registry` | Tool registration | Dict mapping names to functions | Real CC has MCP servers, built-in tools, plugin tools |

---

## Code Walkthrough

### 1. Bash Tool (`agent_server/tools/bash_tool.py`)

The bash tool is the most security-sensitive component. It wraps `subprocess` with three layers of protection:

#### Command Validation

```python
BLOCKED_COMMANDS = ["rm -rf /", "mkfs", "dd if=", ":(){ ", "shutdown", "reboot"]

def _validate_command(self, command: str) -> str | None:
    for blocked in self.blocked_commands:
        if blocked in command:
            return f"Command blocked for safety: contains '{blocked}'"
    return None
```

This is a blocklist approach — simple and transparent. Real Claude Code uses a more sophisticated allowlist system where the user can configure permission levels per tool. The blocklist here catches the most dangerous patterns while allowing everything else.

**Why a blocklist instead of an allowlist?** An allowlist is safer but much harder to get right for a general-purpose bash tool. You'd need to enumerate every safe command, which defeats the purpose. The blocklist catches catastrophic operations while letting the LLM run `ls`, `cat`, `grep`, `python`, etc. freely.

#### Timeout and Output Handling

```python
result = subprocess.run(
    ["bash", "-c", command],
    capture_output=True,
    text=True,
    timeout=timeout,
    cwd=self.working_dir,
)
```

Key details:
- **`bash -c`** — Runs the command in a bash subshell, so pipes, redirects, and shell features work
- **`timeout`** — Prevents runaway commands from blocking the agent forever
- **Output truncation** — Long outputs are trimmed to avoid flooding the LLM's context window. The tool keeps the first and last N lines with a `[... truncated ...]` marker

#### What Real Claude Code Does Differently

Real Claude Code runs commands in a sandboxed environment with:
- A full PTY (so interactive output like progress bars works)
- Background process support (`run_in_background` parameter)
- Working directory persistence between commands
- Environment variable inheritance from the user's shell

Our version is simpler: stateless subprocess calls with captured output. Good enough for data analysis and file manipulation, but not for interactive workflows.

---

### 2. File Tools (`agent_server/tools/file_tools.py`)

File tools provide persistent storage that survives across sessions. The key design decision is the **dual-path resolution**:

```python
def _resolve_path(self, relative_path: str) -> Path:
    if self.volume_path and self._volume_available():
        return Path(self.volume_path) / relative_path
    return Path(self.local_fallback) / relative_path
```

- **On Databricks** — Files go to a Unity Catalog Volume (`/Volumes/catalog/schema/volume_name/`), which is durable cloud storage accessible from any cluster or app
- **Locally** — Files go to `.agent_workspace/` in the project directory, so you can develop without a Databricks connection

This pattern appears throughout the codebase. The agent doesn't know (or care) which backend it's using — the path resolution is transparent.

#### Operations

| Tool | What It Does | Key Detail |
|---|---|---|
| `read_file` | Read a file by relative path | Returns content with line numbers (like `cat -n`) |
| `write_file` | Write/overwrite a file | Creates parent directories automatically |
| `list_files` | List files in a directory | Returns structured output with sizes and dates |

**Why line numbers on read?** When the LLM reads a file and then needs to edit it, line numbers help it reference specific locations. This mirrors how real Claude Code's Read tool works — it returns `cat -n` formatted output.

---

### 3. Memory Tools (`agent_server/tools/memory_tools.py`)

The memory system gives the agent persistent knowledge across sessions. It uses the same dual-path pattern as file tools (Volume or local fallback).

#### Storage Format

Each memory is a markdown file:

```markdown
# user_prefers_tables

Tags: preference, output-format
Created: 2025-01-15T10:30:00

User prefers tabular output for financial comparisons.
When comparing multiple companies, use markdown tables rather than prose.
```

The **memory index** (`MEMORY_INDEX.md`) is a lightweight manifest:

```markdown
# Memory Index

- user_prefers_tables — User prefers tabular output for comparisons
- aapl_risk_factors — Key risk factors from Apple's 2024 10-K
- research_workflow — User's preferred research workflow: overview → risks → financials → news
```

#### How Memory Gets Into Context

At the start of each session, the agent loop reads `MEMORY_INDEX.md` and injects it into the system prompt. This gives the LLM a table of contents — it can then call `memory_read` to load specific memories when they're relevant.

```
System prompt:
  "You are an AI research assistant..."
  + "\n\n## Your Memory Index\n" + memory_index_content
  + "\n\n## Loaded Skills\n" + skill_content
```

**Why not load all memories into context?** Token budget. A user might accumulate hundreds of memories over time. Loading the index (~1 line per memory) costs a few hundred tokens; loading every memory could cost tens of thousands. The LLM reads the index and decides what to load — the same pattern real Claude Code uses.

#### Comparison to Real Claude Code's Memory

Real Claude Code's memory system (in `~/.claude/memory/`) is more structured:
- **Typed memories** — `user`, `feedback`, `project`, `reference` types with YAML frontmatter
- **MEMORY.md index** — One-line pointers, max 200 lines
- **Automatic triggers** — Claude saves memories proactively when it learns user preferences

Our version is simpler (flat markdown, tag-based) but captures the core pattern: index for discovery, individual files for content, LLM-driven retrieval.

---

### 4. Skill Loader (`agent_server/tools/skill_loader.py`)

Skills are instruction files that teach the agent domain-specific behaviors. They live in the `skills/` directory as markdown files:

```
skills/
├── equity_analysis.md      — How to structure investment research
├── sec_filing_search.md    — Tips for effective 10-K queries
└── financial_comparison.md — Methodology for comparing companies
```

#### Progressive Loading

Not all skills are loaded at once. The skill loader:

1. **Scans** the skills directory for `.md` files
2. **Reads descriptions** from the first few lines of each file
3. **Matches** relevant skills based on the user's query (keyword overlap)
4. **Injects** the top N skills (configurable, default 3) into the system prompt

```python
def match_skills(self, query: str, max_skills: int = 3) -> list[str]:
    scores = []
    for skill in self.available_skills:
        overlap = len(set(query.lower().split()) & set(skill.keywords))
        scores.append((overlap, skill))
    scores.sort(reverse=True)
    return [s.content for _, s in scores[:max_skills] if _ > 0]
```

This is keyword-based matching — simple but effective for a small skill set. The exercises below ask you to design an embedding-based matcher.

#### Comparison to Real Claude Code

Real Claude Code's equivalent is:
- **CLAUDE.md** — Project-level instructions, always loaded
- **Rules files** — Directory-specific instructions loaded when working in that directory
- **Skill files** — Plugin-provided instructions loaded by slash commands

The key insight is the same: **don't put everything in the system prompt**. Load what's relevant to the current task.

---

### 5. Context Manager (`agent_server/tools/context_manager.py`)

The context manager prevents the conversation from exceeding the LLM's context window.

#### Token Tracking

```python
def estimate_tokens(self, messages: list[dict]) -> int:
    total_chars = sum(len(str(m.get("content", ""))) for m in messages)
    return total_chars // 4  # rough chars-to-tokens ratio
```

This uses a simple heuristic: ~4 characters per token. It's not precise (real tokenizers are more complex), but it's fast and good enough for budget tracking. The exact count doesn't matter — we just need to know when we're approaching the limit.

#### Summarization Strategy

When the estimated token count exceeds `summarize_threshold`:

1. **Keep** the system prompt (always)
2. **Keep** the most recent N messages (`keep_recent_messages`)
3. **Summarize** everything in between into a single "conversation summary" message
4. **Replace** the old messages with the summary

```
Before summarization:
  [system] [msg1] [msg2] [msg3] ... [msg47] [msg48] [msg49] [msg50]
                                              ↑ keep_recent = 5

After summarization:
  [system] [summary of msg1-msg45] [msg46] [msg47] [msg48] [msg49] [msg50]
```

The summary is generated by the LLM itself — we send the old messages with a "summarize this conversation" prompt and use the response as the replacement.

#### What Real Claude Code Does Differently

Real Claude Code has several advantages:
- **1M token context window** — Much more room before compression is needed
- **Prompt caching** — Anthropic's cache means repeated prefixes don't cost extra
- **Automatic compression** — The system compresses prior messages transparently
- **Exact tokenization** — Uses the actual tokenizer, not a heuristic

Our version demonstrates the pattern. In production, you'd want a real tokenizer (like `tiktoken`) and more sophisticated compression (e.g., keeping tool results that are still referenced).

---

### 6. The Enhanced Agent Loop (`agent_server/agent.py`)

The agent loop ties everything together. It's the same while-loop pattern from the plain Python agent, but with pre-loop setup and per-iteration context management.

#### Initialization

```python
class ClaudeCodeStyleAgent:
    def __init__(self):
        # Load config
        self.config = ModelConfig(development_config="agent_config.yaml")

        # Initialize components
        self.memory = MemoryTools(config.get("tools_config").get("memory"))
        self.skills = SkillLoader(config.get("tools_config").get("skills"))
        self.context_mgr = ContextManager(config.get("agent_config").get("context_config"))
        self.bash = BashTool(config.get("tools_config").get("bash"))
        self.files = FileTools(config.get("tools_config").get("file"))

        # Build tool registry (12 tools total)
        self.tool_registry = {
            "bash": self.bash.execute,
            "read_file": self.files.read,
            "write_file": self.files.write,
            "list_files": self.files.list,
            "memory_read": self.memory.read,
            "memory_write": self.memory.write,
            "memory_search": self.memory.search,
            "company_info": company_info,
            "sec_search": sec_search,
            "financial_query": financial_query,
            "web_search": web_search,
        }
```

Each component is initialized from its section of `agent_config.yaml`. The tool registry is a flat dict — same pattern as the plain Python agent, just with more entries.

#### The Run Method

```python
async def run(self, messages: list[dict]) -> str:
    # 1. Build system prompt with memory and skills
    memory_index = self.memory.read_index()
    user_query = messages[-1]["content"] if messages else ""
    skill_content = self.skills.match_and_load(user_query)

    system_prompt = self.config_system_prompt
    if memory_index:
        system_prompt += f"\n\n## Your Memory Index\n{memory_index}"
    if skill_content:
        system_prompt += f"\n\n## Loaded Skills\n{skill_content}"

    conversation = [{"role": "system", "content": system_prompt}] + messages

    # 2. Tool-calling loop with context management
    for iteration in range(self.max_iterations):
        # Check context budget
        if self.context_mgr.should_compress(conversation):
            conversation = await self.context_mgr.compress(conversation)

        # Call LLM
        response = self.client.chat.completions.create(
            model=self.llm_endpoint,
            messages=conversation,
            tools=self.tool_schemas,
        )

        # Check for final response
        choice = response.choices[0].message
        if not choice.tool_calls:
            return choice.content or ""

        # Execute tools (same pattern as plain Python agent)
        conversation.append(serialize_assistant_message(choice))
        for tc in choice.tool_calls:
            result = await self.tool_registry[tc.function.name](
                **json.loads(tc.function.arguments)
            )
            conversation.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": result,
            })

    return "Reached maximum iterations..."
```

The structure is identical to the plain Python agent's `run()` method. The differences are:
1. **Pre-loop**: Memory index and skills are injected into the system prompt
2. **Per-iteration**: Context manager checks and compresses if needed
3. **More tools**: 12 tools instead of 4, including system tools (bash, files, memory)

---

## What Real Claude Code Has That This Doesn't

| Capability | Real Claude Code | This Project | Gap |
|---|---|---|---|
| **Sub-agent spawning** | Agent tool launches parallel sub-agents | Single loop only | Would need task queue + parallel execution |
| **Context window** | ~1M tokens with prompt caching | ~200K, heuristic tracking | Use real tokenizer + caching API |
| **IDE integration** | VS Code, JetBrains extensions | CLI/web only | Out of scope for server-side agent |
| **Trained agentic behavior** | Model trained specifically for tool use | Generic Claude with system prompt | Prompt engineering vs. fine-tuning |
| **MCP servers** | Connect to external tool servers | Direct function calls only | Would need MCP client implementation |
| **Edit tool** | Diff-based file editing (old_string → new_string) | Full file write only | Would need diff/patch logic |
| **Glob/Grep** | Dedicated file search tools | bash `find`/`grep` via shell | Could add native implementations |
| **Permission system** | User approves/denies tool calls | All tools auto-approved | Would need confirmation flow in UI |
| **Git integration** | Reads repo state, creates commits/PRs | No git awareness | Could add git tools |
| **Multi-turn planning** | Plan mode with approval workflow | No explicit planning phase | Could add plan-then-execute pattern |

The biggest gap is **trained agentic behavior**. Real Claude Code's model has been specifically trained to be good at tool selection, error recovery, and multi-step reasoning. Our version relies entirely on the system prompt to guide behavior — which works surprisingly well for straightforward tasks but breaks down on complex, multi-step workflows.

---

## Key Takeaways

1. **Claude Code is an agent harness, not magic.** The core is the same while-loop from the plain Python agent. The power comes from the breadth of tools (bash, files, memory, search) and the quality of the model's trained agentic behavior — not from complex orchestration code.

2. **Safety is a spectrum, not a binary.** The bash tool demonstrates this: a blocklist catches the worst commands, a timeout prevents hangs, and output truncation protects the context window. Each layer is simple; together they're reasonably safe. Real production systems add sandboxing, user confirmation, and audit logs.

3. **Memory is just files with conventions.** There's no database, no vector embeddings, no complex retrieval. Markdown files with an index. The LLM reads the index and decides what to load. This works because LLMs are good at text matching and the memory set is small enough for keyword search.

4. **Context management is the hidden infrastructure.** The user never sees it, but without it the agent silently degrades as conversations get long. The pattern — estimate tokens, summarize old messages, keep recent ones — is used by every production agent system. The details vary (exact vs. heuristic counting, LLM vs. extractive summarization) but the pattern is universal.

5. **Skills are the agent's "muscle memory."** Instead of cramming every instruction into the system prompt, load what's relevant. This is the same insight behind RAG (retrieve what's needed) applied to the agent's own instructions. A 500-token skill file about SEC filing analysis is worth more than 5000 tokens of generic instructions.

6. **The tool registry pattern scales linearly.** Adding a new capability means: write the function, add the Pydantic schema, put it in the registry dict. No framework changes, no routing logic updates. This is why Claude Code can have dozens of tools without becoming unmaintainable.

---

## Exercises — Architecture & Vibe Coding

These exercises focus on **designing systems**, not writing code. Describe what you'd build, discuss trade-offs, and if you want to implement, prompt Claude Code to do it.

### 1. Design an Embedding-Based Skill Matcher

The current skill loader uses keyword overlap — if the user says "revenue" and a skill file contains "revenue", it matches. This fails for synonyms ("earnings" won't match "revenue") and for nuanced intent.

**Design exercise:**
- How would you replace keyword matching with embedding-based similarity?
- Where do the embeddings live? (Pre-computed at startup? On-demand? In a vector index?)
- What's the latency budget? (The skill loader runs before every LLM call)
- At what number of skills does keyword matching break down and embeddings become necessary?
- Could you use the LLM itself to pick skills instead of embeddings? What are the trade-offs?

### 2. How Would You Add Sub-Agent Spawning?

Real Claude Code can spawn sub-agents for parallel research. Our agent is single-threaded.

**Design exercise:**
- Draw the architecture for adding sub-agents to this system
- What state does a sub-agent need? (Its own conversation? Shared memory? Shared tools?)
- How does the parent agent know when a sub-agent is done?
- What happens if a sub-agent fails? Does the parent retry, continue without it, or fail?
- How would you handle context: does each sub-agent get the full conversation history or just its task?

### 3. Design a Permission System

Currently, all tools execute immediately. Real Claude Code asks the user before running potentially dangerous commands.

**Design exercise:**
- Which of the 12 tools need user approval? (Hint: `bash` and `write_file` are obvious. What about `memory_write`?)
- How does the approval flow work in a streaming response? (The UI needs to pause mid-stream)
- What's the default policy: allow-all with exceptions, or deny-all with exceptions?
- How would you implement "remember my approval for this type of action"?

### 4. Context Window Stress Test

The context manager uses a 4-chars-per-token heuristic. Test its limits:

- Have the agent do a long research session (5+ tool calls) and watch the token estimates
- At what point does summarization trigger? Does the summary lose important details?
- What happens if a single tool result (e.g., a large SEC filing chunk) exceeds the budget?
- Design an improvement: how would you handle "important" messages that should never be summarized?

### 5. Design a Persistent Workspace with Version History

The current file tools overwrite files. Real Claude Code has git for version history.

**Design exercise:**
- How would you add undo/version history to the file tools?
- Options: git-in-a-Volume, append-only log, snapshot-on-write. What are the trade-offs?
- How does the LLM know previous versions exist? (Does it need a `file_history` tool?)
- What's the storage cost of keeping every version vs. keeping the last N?

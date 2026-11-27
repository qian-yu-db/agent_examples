# Plan: Build Mini Claude Code Agent App

## Context

The user has built 7 agent apps covering different frameworks and patterns. The next step is a "mini Claude Code" — an agentic loop agent that mimics Claude Code's core patterns (bash, file tools, persistent memory, skill loading, context management) as a learning exercise. This builds on the `claude-sdk-agentic-loop-app` as the base.

## Architecture

```
User → Chat UI → ClaudeCodeAgent Loop
                    │
                    ├── bash(command)         → subprocess.run() with safety
                    ├── read_file(path)       → UC Volume (deployed) / local dir (dev)
                    ├── write_file(path)      → UC Volume / local dir
                    ├── list_files(dir)       → UC Volume / local dir
                    ├── memory_read(topic)    → markdown files in UC Volume
                    ├── memory_write(topic)   → markdown files in UC Volume
                    ├── memory_search(query)  → keyword search across memory files
                    ├── company_info(...)     → UC function
                    ├── sec_search(...)       → Vector Search
                    ├── financial_query(...)  → Genie
                    └── web_search(...)       → Tavily UC function
                    
                + Skill Loader: injects relevant skill docs into system prompt
                + Context Manager: summarizes old messages when near token limit
                + Memory Auto-load: reads MEMORY.md index at session start
```

## Directory Structure

```
claude-code-style-agent-app/
├── agent_server/
│   ├── __init__.py
│   ├── agent.py                  # Extended agentic loop with skills + context mgmt
│   ├── tools/
│   │   ├── __init__.py           # TOOL_REGISTRY + get_tool_schemas()
│   │   ├── schemas.py            # All Pydantic parameter models
│   │   ├── bash_tool.py          # subprocess with safety guardrails
│   │   ├── file_tools.py         # UC Volume / local filesystem backend
│   │   ├── memory_tools.py       # Markdown-based persistent memory
│   │   └── data_tools.py         # Existing Databricks tools (4 tools)
│   ├── skills/
│   │   ├── __init__.py
│   │   └── loader.py             # Keyword-based skill matching + context injection
│   ├── context_manager.py        # Token tracking + message summarization
│   ├── start_server.py           # MLflow AgentServer entry point
│   ├── utils.py                  # Auth helpers
│   └── agent_config.yaml         # Config for all components
├── skills/                       # Default skill files shipped with app
│   ├── financial-analysis.md
│   ├── sec-filing-research.md
│   ├── company-comparison.md
│   └── web-research.md
├── scripts/start_app.py
├── tests/
│   ├── test_bash_tool.py
│   ├── test_file_tools.py
│   ├── test_memory_tools.py
│   ├── test_skill_loader.py
│   ├── test_context_manager.py
│   └── test_agent.py
├── e2e-chatbot-app-next/         # Frontend (copied from langgraph app)
├── pyproject.toml
├── app.yaml
├── databricks.yml
└── package.json
```

## Components

### 1. Bash Tool (`tools/bash_tool.py`)
- `subprocess.run(["bash", "-c", command])` with timeout cap (120s)
- Command blocklist (rm -rf /, shutdown, mkfs, etc.) + regex patterns
- Output truncation at 50k chars
- Returns JSON: `{stdout, stderr, exit_code, truncated}`
- CWD constrained to `/tmp/agent_sandbox`

### 2. File Tools (`tools/file_tools.py`)
- `read_file(path)`, `write_file(path, content)`, `list_files(directory)`
- Abstract backend: `UCVolumeFileBackend` (prod) vs `LocalFileBackend` (dev)
- UC Volume paths: `/Volumes/serverless_stable_bf2875_catalog/agents/agent_workspace/`
- Path traversal prevention via `os.path.normpath` validation
- Auto-detect environment (check `DATABRICKS_HOST` env var)

### 3. Memory System (`tools/memory_tools.py`)
- Markdown files with YAML frontmatter (name, description, type, timestamps)
- Stored in UC Volume: `/Volumes/.../agent_memory/`
- `memory_read(topic)` — read specific memory or MEMORY.md index
- `memory_write(topic, content)` — write/update + regenerate index
- `memory_search(query)` — keyword search across all files
- MEMORY.md auto-loaded into system prompt at session start

### 4. Skill Loader (`skills/loader.py`)
- Skills are markdown files with YAML frontmatter (name, description, keywords)
- Before each LLM call: match conversation text against skill keywords
- Top N (default 3) relevant skills injected into system prompt
- 4 default skills: financial-analysis, sec-filing-research, company-comparison, web-research

### 5. Context Manager (`context_manager.py`)
- Token estimation: `len(content) // 4`
- Threshold: summarize when > 150k tokens (of 200k max)
- Strategy: keep system prompt + last 5 messages, summarize everything in between
- Summarization via one LLM call (cheap, fast)

### 6. Enhanced Agent Loop (`agent.py`)
- Extends `ClaudeAgenticLoopAgent` pattern from `claude-sdk-agentic-loop-app`
- Before loop: load MEMORY.md index into system prompt
- Each iteration: inject relevant skills → context management → LLM call → tool execution
- Same MLflow @invoke/@stream handlers

### 7. System Prompt
Claude Code-style instructions: read before editing, explain before acting, ask when unsure, use memory for persistence.

## Key Files to Reuse

| Source | What | How |
|--------|------|-----|
| `claude-sdk-agentic-loop-app/agent_server/agent.py` | Loop structure, @invoke/@stream | Extend with skills + context |
| `claude-sdk-agentic-loop-app/agent_server/tools.py` | Schema generation, tool registry | Split into tools/ package |
| `plain-python-agent-app/scripts/start_app.py` | Process manager | Copy verbatim |
| `plain-python-agent-app/app.yaml` | App config | Copy verbatim |
| `claude-sdk-agentic-loop-app/databricks.yml` | Resource template | Add Volume resources |
| `langgraph-memory-app/agent_server/memory_tools.py` | Memory tool patterns | Reference for error handling |

## TeamCreate Execution (4 teammates)

| Teammate | Scope | Dependencies |
|----------|-------|-------------|
| **tools-bash-files** | bash_tool.py, file_tools.py, schemas.py (bash+file), tests | None |
| **memory-skills** | memory_tools.py, skills/loader.py, 4 skill files, schemas.py (memory), tests | None |
| **agent-loop** | agent.py, context_manager.py, tools/__init__.py, data_tools.py, tests | Needs tools-bash-files + memory-skills output |
| **boilerplate-docs** | pyproject.toml, databricks.yml, app.yaml, package.json, agent_config.yaml, start_server.py, utils.py, frontend, docs/learning-claude-code-style-agent.md, update docs/README.md | None |

Teammates 1, 2, 4 run in parallel. Teammate 3 runs after 1 and 2 complete.

## Verification

1. `cd claude-code-style-agent-app && uv sync` — dependencies resolve
2. `uv run pytest tests/` — all tests pass
3. `databricks bundle validate --profile fevm-azure` — validation OK
4. `cd e2e-chatbot-app-next && npm install && npm run build:client` — frontend builds
5. Local test: start server, send "list my memory files" → memory_read tool called
6. Local test: send "run ls -la" → bash tool called with output
7. `docs/learning-claude-code-style-agent.md` exists and linked in `docs/README.md`

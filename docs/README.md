# Documentation

## Learning Guides

Step-by-step guides explaining how each agent implementation works. Read them in order:

1. [Plain Python Agent](learning-plain-python-agent.md) — Build an agent from scratch with no framework. Understand the LLM tool-calling loop, Pydantic tool schemas, and MLflow AgentServer.
2. [LangGraph Supervisor](learning-langgraph-supervisor.md) — Build a multi-agent supervisor with LangGraph. Covers MCP tool integration, self-query retrieval, and stream processing.
3. [OpenAI SDK Supervisor](learning-openai-sdk-supervisor.md) — OpenAI Agents SDK supervisor with handoffs to 4 sub-agents. Covers Agent class, @function_tool, Runner.run().
4. [OpenAI SDK Swarm](learning-openai-sdk-swarm.md) — Peer-to-peer swarm with no central supervisor. Triage routing, mutual handoffs, failure modes.
5. [Claude SDK Orchestrator](learning-claude-sdk-orchestrator.md) — Plan → Execute → Synthesize → Validate pipeline. Deterministic control flow with Claude for planning and synthesis.
6. [Claude SDK Agentic Loop](learning-claude-sdk-agentic-loop.md) — Claude Code-style autonomous loop. Compares Databricks OpenAI-compatible vs native Anthropic tool_use format.
7. [LangGraph Memory](learning-langgraph-memory.md) — LangGraph supervisor with Lakebase-backed memory. Short-term checkpointer + long-term key-value store.
8. [Mini Claude Code Agent](learning-claude-code-style-agent.md) — Build a Claude Code-style harness with bash, persistent memory, skill files, and context management.

## Setup

- [Workspace Setup Guide](workspace_setup_guide.md) — Configure your Databricks workspace with all required resources.

## Plans

Implementation plans and design documents: [plans/](plans/)

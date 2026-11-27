"""Enhanced agentic loop for the mini Claude Code agent.

Builds on the ClaudeAgenticLoopAgent pattern with:
- Context management (summarization when approaching token limits)
- Skill injection (keyword-matched skills added to system prompt)
- Memory awareness (memory index loaded at session start)
- 11-tool registry (bash, file, memory, data tools)
"""

import json
import logging
import os
from collections.abc import AsyncGenerator

logger = logging.getLogger(__name__)


class ClaudeCodeAgent:
    """An enhanced agent loop with context management and skill injection."""

    def __init__(
        self,
        tool_registry: dict | None = None,
        tool_schemas: list[dict] | None = None,
        system_prompt: str | None = None,
        llm_endpoint: str | None = None,
        max_iterations: int = 20,
        skills_path: str | None = None,
        context_config: dict | None = None,
    ):
        if tool_registry is None:
            from agent_server.tools import TOOL_REGISTRY, get_tool_schemas

            tool_registry = TOOL_REGISTRY
            tool_schemas = get_tool_schemas()

        self.tool_registry = tool_registry
        self.tool_schemas = tool_schemas or []
        self.system_prompt = system_prompt or self._load_config("system_prompt")
        self.llm_endpoint = llm_endpoint or self._load_config("llm_endpoint_name")
        self.max_iterations = max_iterations
        self._client = None

        # Skill loader
        from agent_server.skills.loader import SkillLoader

        self.skill_loader = SkillLoader(skills_path or self._get_skills_path())

        # Context manager
        from agent_server.context_manager import ContextManager

        self.context_manager = ContextManager(**(context_config or self._load_context_config()))

        self._memory_index = None

    # -- Config helpers --------------------------------------------------------

    @staticmethod
    def _load_config(key: str):
        from mlflow.models import ModelConfig

        config_path = os.path.join(os.path.dirname(__file__), "agent_config.yaml")
        cfg = ModelConfig(development_config=config_path)
        agent_cfg = cfg.get("agent_config")
        if key == "llm_endpoint_name":
            return agent_cfg.get("llm_config", {}).get("llm_endpoint_name")
        return agent_cfg.get(key)

    @staticmethod
    def _get_skills_path() -> str:
        return os.path.join(os.path.dirname(__file__), "skills", "definitions")

    @staticmethod
    def _load_context_config() -> dict:
        try:
            from mlflow.models import ModelConfig

            config_path = os.path.join(os.path.dirname(__file__), "agent_config.yaml")
            cfg = ModelConfig(development_config=config_path)
            return cfg.get("agent_config").get("context_config", {})
        except Exception:
            return {}

    # -- LLM client (lazy init) ------------------------------------------------

    @property
    def client(self):
        if self._client is None:
            from agent_server.utils import get_workspace_client

            w = get_workspace_client()
            self._client = w.serving_endpoints.get_open_ai_client()
        return self._client

    # -- The enhanced agentic loop --------------------------------------------

    async def run(self, messages: list[dict]) -> str:
        """Execute the enhanced tool-calling loop.

        Adds memory awareness, skill injection, and context management
        on top of the base agentic loop pattern.
        """
        # Step 0: Load memory index at session start
        if self._memory_index is None:
            self._memory_index = await self._load_memory_index()

        # Build system prompt with memory context
        base_prompt = self.system_prompt
        if self._memory_index:
            base_prompt += f"\n\n## Your Memory\n{self._memory_index}"

        conversation = list(messages)

        for iteration in range(self.max_iterations):
            logger.info(
                "Iteration %d/%d — calling LLM (%s)",
                iteration + 1,
                self.max_iterations,
                self.llm_endpoint,
            )

            # Inject relevant skills based on recent conversation
            skills = self.skill_loader.get_relevant_skills(conversation)
            augmented_prompt = base_prompt
            if skills:
                augmented_prompt += "\n\n## Relevant Skills\n" + "\n---\n".join(skills)

            # Apply context management (summarize if needed)
            prepared = self.context_manager.prepare_messages(
                augmented_prompt, conversation, self.client, self.llm_endpoint
            )

            # Call LLM via Databricks OpenAI-compatible endpoint
            response = self.client.chat.completions.create(
                model=self.llm_endpoint,
                messages=prepared,
                tools=self.tool_schemas if self.tool_schemas else None,
            )

            choice = response.choices[0]
            assistant_msg = choice.message

            # If no tool_calls, return the final text
            if not assistant_msg.tool_calls:
                logger.info("LLM returned final response (no tool_calls).")
                return assistant_msg.content or ""

            # Append assistant message with tool_calls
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

            # Execute each tool call
            for tool_call in assistant_msg.tool_calls:
                fn_name = tool_call.function.name
                fn_args_raw = tool_call.function.arguments

                logger.info("Executing tool: %s(%s)", fn_name, fn_args_raw)

                fn = self.tool_registry.get(fn_name)
                if fn is None:
                    result = json.dumps({"error": f"Unknown tool: {fn_name}"})
                else:
                    try:
                        fn_args = json.loads(fn_args_raw)
                        result = await fn(**fn_args)
                    except Exception as exc:
                        logger.exception("Tool %s failed", fn_name)
                        result = json.dumps(
                            {"error": f"Tool {fn_name} failed: {str(exc)}"}
                        )

                conversation.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": result,
                    }
                )

        logger.warning("Max iterations (%d) reached.", self.max_iterations)
        return "Max iterations reached."

    async def _load_memory_index(self) -> str:
        """Load the memory index at session start for context."""
        try:
            from agent_server.tools.memory_tools import memory_read

            result = await memory_read(topic=None)
            data = json.loads(result)
            return data.get("content", "")
        except Exception:
            return ""


# ---------------------------------------------------------------------------
# MLflow Agent Server integration — @invoke / @stream
# ---------------------------------------------------------------------------

from mlflow.genai.agent_server import invoke, stream  # noqa: E402
from mlflow.types.responses import (  # noqa: E402
    ResponsesAgentRequest,
    ResponsesAgentResponse,
    ResponsesAgentStreamEvent,
)

_agent: ClaudeCodeAgent | None = None


def _get_agent() -> ClaudeCodeAgent:
    global _agent
    if _agent is None:
        _agent = ClaudeCodeAgent()
    return _agent


@invoke()
async def non_streaming(request: ResponsesAgentRequest) -> ResponsesAgentResponse:
    """Handle a non-streaming agent invocation."""
    import mlflow

    mlflow.update_current_trace(tags={"agent_type": "claude_code_style"})

    messages = []
    for m in request.input:
        if hasattr(m, "role") and hasattr(m, "content"):
            messages.append({"role": m.role, "content": m.content})

    result = await _get_agent().run(messages)

    import uuid

    msg_id = f"msg_{uuid.uuid4().hex[:24]}"
    return ResponsesAgentResponse(
        output=[
            {
                "id": msg_id,
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": result}],
            }
        ]
    )


@stream()
async def streaming(
    request: ResponsesAgentRequest,
) -> AsyncGenerator[ResponsesAgentStreamEvent, None]:
    """Handle a streaming agent invocation (yields complete response as single event)."""
    import mlflow

    mlflow.update_current_trace(tags={"agent_type": "claude_code_style"})

    response = await non_streaming(request)
    for item in response.output:
        yield ResponsesAgentStreamEvent(
            type="response.output_item.done",
            item=item,
        )

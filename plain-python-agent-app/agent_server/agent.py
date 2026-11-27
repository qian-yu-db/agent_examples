"""Plain Python agent — the raw tool-calling loop with no framework.

This module implements the core agent logic: a simple loop that sends messages
to an LLM, detects tool_calls in the response, executes the matching Python
functions, feeds the results back, and repeats until the LLM returns a final
text response (or max_iterations is reached).

This is the learning centerpiece of the plain-python-agent-app.
"""

import json
import logging
from collections.abc import AsyncGenerator

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# PlainPythonAgent — the core loop
# ---------------------------------------------------------------------------


class PlainPythonAgent:
    """An agent that implements the tool-calling loop in plain Python.

    No LangGraph, no OpenAI Agents SDK — just a while loop, an OpenAI-
    compatible chat endpoint, and a dictionary of tool functions.
    """

    def __init__(
        self,
        tool_registry: dict | None = None,
        tool_schemas: list[dict] | None = None,
        system_prompt: str | None = None,
        llm_endpoint: str | None = None,
        max_iterations: int = 10,
    ):
        # Dependency injection for testing. If not provided, import from tools.py
        if tool_registry is None:
            from agent_server.tools import TOOL_REGISTRY, get_tool_schemas

            tool_registry = TOOL_REGISTRY
            tool_schemas = get_tool_schemas()

        self.tool_registry = tool_registry
        self.tool_schemas = tool_schemas or []

        # Load from config if not provided
        self.system_prompt = system_prompt or self._load_config("system_prompt")
        self.llm_endpoint = llm_endpoint or self._load_config("llm_endpoint_name")
        self.max_iterations = max_iterations

        self._client = None

    # -- Config loading -----------------------------------------------------

    @staticmethod
    def _load_config(key: str):
        """Load a value from agent_config.yaml via MLflow ModelConfig."""
        from mlflow.models import ModelConfig
        import os

        config_path = os.path.join(os.path.dirname(__file__), "agent_config.yaml")
        cfg = ModelConfig(development_config=config_path)
        agent_cfg = cfg.get("agent_config")

        # Support dotted keys like "llm_endpoint_name" which lives under llm_config
        if key == "llm_endpoint_name":
            return agent_cfg.get("llm_config", {}).get("llm_endpoint_name")
        return agent_cfg.get(key)

    # -- LLM client (lazy init) --------------------------------------------

    @property
    def client(self):
        """Lazy-initialize the OpenAI-compatible client from Databricks SDK."""
        if self._client is None:
            from agent_server.utils import get_workspace_client

            w = get_workspace_client()
            self._client = w.serving_endpoints.get_open_ai_client()
        return self._client

    # -- The core loop ------------------------------------------------------

    async def run(self, messages: list[dict]) -> str:
        """Execute the tool-calling loop.

        Args:
            messages: A list of user/assistant message dicts,
                      e.g. [{"role": "user", "content": "Tell me about AAPL"}]

        Returns:
            The final assistant text response.
        """
        # Step 1: Build the full conversation with system prompt
        conversation: list[dict] = [
            {"role": "system", "content": self.system_prompt},
        ] + messages

        # Step 2: Loop — call LLM, handle tool_calls, repeat
        for iteration in range(self.max_iterations):
            logger.info(
                "Iteration %d/%d — calling LLM (%s)",
                iteration + 1,
                self.max_iterations,
                self.llm_endpoint,
            )

            # 2a. Call the LLM
            response = self.client.chat.completions.create(
                model=self.llm_endpoint,
                messages=conversation,
                tools=self.tool_schemas if self.tool_schemas else None,
            )

            choice = response.choices[0]
            assistant_msg = choice.message

            # 2b. If no tool_calls, we're done — return the text
            if not assistant_msg.tool_calls:
                logger.info("LLM returned final response (no tool_calls).")
                return assistant_msg.content or ""

            # 2c. Append assistant message (with tool_calls) to conversation
            #     We must serialize it properly for the next API call.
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

            # 2d. Execute each tool call and append results
            for tool_call in assistant_msg.tool_calls:
                fn_name = tool_call.function.name
                fn_args_raw = tool_call.function.arguments

                logger.info("Executing tool: %s(%s)", fn_name, fn_args_raw)

                # Look up the function in our registry
                fn = self.tool_registry.get(fn_name)
                if fn is None:
                    result = json.dumps(
                        {"error": f"Unknown tool: {fn_name}"}
                    )
                else:
                    try:
                        fn_args = json.loads(fn_args_raw)
                        result = await fn(**fn_args)
                    except Exception as exc:
                        logger.exception("Tool %s failed", fn_name)
                        result = json.dumps(
                            {"error": f"Tool {fn_name} failed: {str(exc)}"}
                        )

                # Append the tool result to the conversation
                conversation.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": result,
                    }
                )

        # Step 3: If we exhaust all iterations, return a fallback
        logger.warning("Max iterations (%d) reached.", self.max_iterations)
        return (
            "I've reached the maximum number of tool-calling iterations. "
            "Here's what I've gathered so far — please try a more specific question "
            "or break your request into smaller parts."
        )


# ---------------------------------------------------------------------------
# MLflow Agent Server integration — @invoke / @stream decorators
# ---------------------------------------------------------------------------

from mlflow.genai.agent_server import invoke, stream  # noqa: E402
from mlflow.types.responses import (  # noqa: E402
    ResponsesAgentRequest,
    ResponsesAgentResponse,
    ResponsesAgentStreamEvent,
)

# Module-level singleton — created once when the module is imported
_agent = PlainPythonAgent()


@invoke()
async def non_streaming(request: ResponsesAgentRequest) -> ResponsesAgentResponse:
    """Handle a non-streaming agent invocation."""
    import mlflow
    mlflow.update_current_trace(tags={"agent_type": "plain_python"})

    # Convert ResponsesAgentRequest input messages to plain dicts
    messages = []
    for m in request.input:
        if hasattr(m, "role") and hasattr(m, "content"):
            messages.append({"role": m.role, "content": m.content})

    result = await _agent.run(messages)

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
    """Handle a streaming agent invocation.

    For now, this runs the full agent loop and then yields the complete
    response as a single event. True token-level streaming would require
    changes to the LLM call (streaming=True) and incremental yielding.
    """
    import mlflow
    mlflow.update_current_trace(tags={"agent_type": "plain_python"})

    response = await non_streaming(request)
    for item in response.output:
        yield ResponsesAgentStreamEvent(
            type="response.output_item.done",
            item=item,
        )

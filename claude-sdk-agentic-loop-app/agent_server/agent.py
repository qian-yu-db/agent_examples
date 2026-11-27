"""Claude SDK agentic loop — the raw tool-calling loop with Claude on Databricks.

This module implements the core agent logic: a simple loop that sends messages
to a Claude model via Databricks' OpenAI-compatible endpoint, detects tool_calls
in the response, executes the matching Python functions, feeds the results back,
and repeats until the model returns a final text response (or max_iterations is
reached).

IMPORTANT — Two Ways to Call Claude with Tools:

1. **Via Databricks (what runs here)**: Claude models on Databricks are served
   through OpenAI-compatible endpoints. The tool-calling format is identical to
   the plain-python-agent-app: `tool_calls` on the message, `role: "tool"` for
   results. This is the production path.

2. **Via Anthropic SDK (native)**: Claude's own API uses a different format —
   tool_use/tool_result content blocks instead of tool_calls. See the
   commented-out `_run_native_anthropic()` method for comparison.

The key learning: same model, same capabilities, different wire formats depending
on which API you call through.
"""

import json
import logging
from collections.abc import AsyncGenerator

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# ClaudeAgenticLoopAgent — the core loop
# ---------------------------------------------------------------------------


class ClaudeAgenticLoopAgent:
    """An agent that implements the tool-calling loop for Claude models.

    Uses Databricks' OpenAI-compatible serving endpoint (same wire format as
    the plain Python agent), but targets a Claude model. Also includes a
    commented-out native Anthropic SDK path for learning purposes.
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

    # -- The core loop (Databricks OpenAI-compatible) ----------------------

    async def run(self, messages: list[dict]) -> str:
        """Execute the tool-calling loop via Databricks' OpenAI-compatible API.

        This is the PRODUCTION path. Claude on Databricks uses the same
        chat.completions.create() format as OpenAI models — tool_calls on the
        assistant message, role="tool" for results.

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
                "Iteration %d/%d — calling Claude via Databricks (%s)",
                iteration + 1,
                self.max_iterations,
                self.llm_endpoint,
            )

            # 2a. Call Claude through Databricks' OpenAI-compatible endpoint
            response = self.client.chat.completions.create(
                model=self.llm_endpoint,
                messages=conversation,
                tools=self.tool_schemas if self.tool_schemas else None,
            )

            choice = response.choices[0]
            assistant_msg = choice.message

            # 2b. If no tool_calls, we're done — return the text
            if not assistant_msg.tool_calls:
                logger.info("Claude returned final response (no tool_calls).")
                return assistant_msg.content or ""

            # 2c. Append assistant message (with tool_calls) to conversation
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

    # -- Native Anthropic SDK path (for learning/comparison) ---------------
    #
    # The code below shows how the SAME agent loop would work using Claude's
    # native API (anthropic SDK) instead of the Databricks OpenAI-compatible
    # endpoint. The key differences:
    #
    # 1. Tool definitions use 'input_schema' (not 'parameters')
    # 2. Tool calls appear as content blocks with type="tool_use"
    # 3. Tool results are sent as content blocks with type="tool_result"
    # 4. The system prompt is a top-level parameter (not a message)
    # 5. stop_reason="tool_use" signals the model wants to call tools
    #
    # This is NOT used in production (Databricks serves Claude via OpenAI
    # format), but understanding both formats is valuable for debugging
    # and for cases where you call the Anthropic API directly.
    #
    # async def _run_native_anthropic(self, messages: list[dict]) -> str:
    #     """Execute the tool-calling loop via the native Anthropic SDK.
    #
    #     This method is for LEARNING ONLY — it requires an Anthropic API key
    #     and calls the Anthropic API directly, not through Databricks.
    #     """
    #     import anthropic
    #     from agent_server.tools import get_claude_tool_definitions
    #
    #     client = anthropic.Anthropic()  # Uses ANTHROPIC_API_KEY env var
    #     claude_tools = get_claude_tool_definitions()
    #
    #     # Convert messages — Claude's API doesn't use "system" role in messages
    #     conversation = [
    #         m for m in messages if m["role"] != "system"
    #     ]
    #
    #     for iteration in range(self.max_iterations):
    #         logger.info(
    #             "Iteration %d/%d — calling Claude via Anthropic API",
    #             iteration + 1,
    #             self.max_iterations,
    #         )
    #
    #         # Call Claude's native API
    #         response = client.messages.create(
    #             model="claude-sonnet-4-20250514",
    #             max_tokens=4096,
    #             system=self.system_prompt,       # System prompt is a parameter
    #             messages=conversation,
    #             tools=claude_tools,              # Uses input_schema format
    #         )
    #
    #         # Check stop reason — "tool_use" means Claude wants to call tools
    #         if response.stop_reason != "tool_use":
    #             # Extract text from content blocks
    #             text_blocks = [
    #                 block.text for block in response.content
    #                 if block.type == "text"
    #             ]
    #             return "\n".join(text_blocks)
    #
    #         # Append the full assistant response (may contain text + tool_use blocks)
    #         conversation.append({
    #             "role": "assistant",
    #             "content": response.content,     # List of ContentBlock objects
    #         })
    #
    #         # Execute each tool_use block and collect results
    #         tool_results = []
    #         for block in response.content:
    #             if block.type != "tool_use":
    #                 continue
    #
    #             fn_name = block.name
    #             fn_args = block.input            # Already a dict (not JSON string!)
    #
    #             logger.info("Executing tool: %s(%s)", fn_name, fn_args)
    #
    #             fn = self.tool_registry.get(fn_name)
    #             if fn is None:
    #                 result = json.dumps({"error": f"Unknown tool: {fn_name}"})
    #             else:
    #                 try:
    #                     result = await fn(**fn_args)
    #                 except Exception as exc:
    #                     logger.exception("Tool %s failed", fn_name)
    #                     result = json.dumps(
    #                         {"error": f"Tool {fn_name} failed: {str(exc)}"}
    #                     )
    #
    #             tool_results.append({
    #                 "type": "tool_result",
    #                 "tool_use_id": block.id,     # Must match the tool_use block's ID
    #                 "content": result,
    #             })
    #
    #         # Append ALL tool results as a single user message
    #         # (Claude expects tool_result blocks in a user message)
    #         conversation.append({
    #             "role": "user",
    #             "content": tool_results,
    #         })
    #
    #     logger.warning("Max iterations (%d) reached.", self.max_iterations)
    #     return (
    #         "I've reached the maximum number of tool-calling iterations. "
    #         "Here's what I've gathered so far — please try a more specific question "
    #         "or break your request into smaller parts."
    #     )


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
_agent = ClaudeAgenticLoopAgent()


@invoke()
async def non_streaming(request: ResponsesAgentRequest) -> ResponsesAgentResponse:
    """Handle a non-streaming agent invocation."""
    import mlflow
    mlflow.update_current_trace(tags={"agent_type": "claude_sdk_agentic_loop"})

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
    mlflow.update_current_trace(tags={"agent_type": "claude_sdk_agentic_loop"})

    response = await non_streaming(request)
    for item in response.output:
        yield ResponsesAgentStreamEvent(
            type="response.output_item.done",
            item=item,
        )

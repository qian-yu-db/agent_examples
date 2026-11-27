import logging
from typing import Any, AsyncGenerator, AsyncIterator, List, Optional

from databricks.sdk import WorkspaceClient
from databricks_langchain import ChatDatabricks
from databricks_langchain.chat_models import json
from langchain_core.messages import AIMessageChunk, BaseMessage, ToolMessage, HumanMessage, AIMessage, SystemMessage
from mlflow.genai.agent_server import get_request_headers
from mlflow.types.responses import (
    ResponsesAgentStreamEvent,
    create_text_delta,
    output_to_responses_items_stream,
)


def _sanitize_tool_message_content(content: Any) -> Any:
    """
    Remove extra 'id' fields from tool message content that Databricks API doesn't accept.

    The MCP tools return content with extra 'id' fields that cause:
    'tool_result.content.0.text.id: Extra inputs are not permitted'
    """
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        # Remove 'id' field if present, keep other fields
        sanitized = {k: v for k, v in content.items() if k != 'id'}
        # Recursively sanitize nested content
        if 'content' in sanitized:
            sanitized['content'] = _sanitize_tool_message_content(sanitized['content'])
        return sanitized
    if isinstance(content, list):
        return [_sanitize_tool_message_content(item) for item in content]
    return content


def _sanitize_messages(messages: List[BaseMessage]) -> List[BaseMessage]:
    """Sanitize all messages to remove problematic fields before sending to LLM."""
    sanitized = []
    for msg in messages:
        if isinstance(msg, ToolMessage):
            # Sanitize tool message content
            new_content = _sanitize_tool_message_content(msg.content)
            if isinstance(new_content, (dict, list)):
                new_content = json.dumps(new_content)
            sanitized.append(ToolMessage(
                content=new_content,
                tool_call_id=msg.tool_call_id,
                name=getattr(msg, 'name', None),
            ))
        else:
            sanitized.append(msg)
    return sanitized


class MCPChatDatabricks(ChatDatabricks):
    """ChatDatabricks wrapper that handles MCP tool result schema compatibility with Databricks API."""

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        sanitized_messages = _sanitize_messages(messages)
        return super()._generate(sanitized_messages, stop=stop, run_manager=run_manager, **kwargs)

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        sanitized_messages = _sanitize_messages(messages)
        return await super()._agenerate(sanitized_messages, stop=stop, run_manager=run_manager, **kwargs)

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        sanitized_messages = _sanitize_messages(messages)
        return super()._stream(sanitized_messages, stop=stop, run_manager=run_manager, **kwargs)

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
        sanitized_messages = _sanitize_messages(messages)
        async for chunk in super()._astream(sanitized_messages, stop=stop, run_manager=run_manager, **kwargs):
            yield chunk


def get_user_workspace_client() -> WorkspaceClient:
    """Get workspace client authenticated as the requesting user (OBO)."""
    token = get_request_headers().get("x-forwarded-access-token")
    return WorkspaceClient(token=token, auth_type="pat")


def get_databricks_host_from_env() -> Optional[str]:
    """Get Databricks host from environment/SDK config."""
    try:
        w = WorkspaceClient()
        return w.config.host
    except Exception as e:
        logging.exception(f"Error getting databricks host from env: {e}")
        return None


async def process_agent_astream_events(
    async_stream: AsyncIterator[Any],
) -> AsyncGenerator[ResponsesAgentStreamEvent, None]:
    """
    Process agent stream events and yield ResponsesAgentStreamEvent objects.

    This handles both 'updates' (full messages) and 'messages' (streaming chunks)
    from LangGraph's astream output.

    Args:
        async_stream: The async iterator from agent.astream()
    """
    async for event in async_stream:
        if event[0] == "updates":
            # Handle complete message updates from nodes
            for node_data in event[1].values():
                if len(node_data.get("messages", [])) > 0:
                    for msg in node_data["messages"]:
                        # Convert non-string tool content to JSON
                        if isinstance(msg, ToolMessage) and not isinstance(msg.content, str):
                            msg.content = json.dumps(msg.content)
                    for item in output_to_responses_items_stream(node_data["messages"]):
                        yield item
        elif event[0] == "messages":
            # Handle streaming message chunks
            try:
                chunk = event[1][0]
                if isinstance(chunk, AIMessageChunk) and (content := chunk.content):
                    yield ResponsesAgentStreamEvent(
                        **create_text_delta(delta=content, item_id=chunk.id)
                    )
            except Exception as e:
                logging.exception(f"Error processing agent stream event: {e}")

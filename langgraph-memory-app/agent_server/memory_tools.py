"""
Memory Tools for LangGraph Agents

Provides tools for agents to read and write long-term user memories
via a LangGraph Store (key-value store backed by Lakebase/Postgres).

Short-term memory (conversation continuity) is handled by the checkpointer —
it's automatic and doesn't need tools. These tools are for *long-term* memory:
user preferences, portfolio interests, and facts that persist across sessions.
"""

import json
import logging
from typing import Optional

from langchain_core.tools import tool
from langgraph.store.base import BaseStore

logger = logging.getLogger(__name__)

# Module-level store reference, set by agent.py during initialization
_store: Optional[BaseStore] = None


def set_store(store: Optional[BaseStore]):
    """Set the global store reference. Called once during agent initialization."""
    global _store
    _store = store


def _get_namespace(user_id: str) -> tuple:
    """Build a store namespace for a user."""
    return ("user_memory", user_id)


@tool
def get_user_memory(user_id: str, topic: Optional[str] = None) -> str:
    """Retrieve stored memories about a user. Optionally filter by topic.

    Args:
        user_id: The user identifier to retrieve memories for.
        topic: Optional topic to filter memories (e.g., 'portfolio', 'preferences', 'research_history').

    Returns:
        A JSON string of stored memories, or a message if none found.
    """
    if _store is None:
        return json.dumps({"status": "unavailable", "message": "Long-term memory store is not configured. Running in stateless mode."})

    namespace = _get_namespace(user_id)

    try:
        if topic:
            # Get a specific memory by topic key
            item = _store.get(namespace, topic)
            if item:
                return json.dumps({"status": "found", "topic": topic, "content": item.value})
            return json.dumps({"status": "not_found", "topic": topic, "message": f"No memory found for topic '{topic}'."})
        else:
            # Search all memories for this user
            items = _store.search(namespace)
            if items:
                memories = [{"topic": item.key, "content": item.value} for item in items]
                return json.dumps({"status": "found", "count": len(memories), "memories": memories})
            return json.dumps({"status": "empty", "message": "No memories stored for this user yet."})
    except Exception as e:
        logger.exception(f"Error retrieving memory for user {user_id}: {e}")
        return json.dumps({"status": "error", "message": f"Failed to retrieve memories: {str(e)}"})


@tool
def save_user_memory(user_id: str, topic: str, content: str) -> str:
    """Save a memory about the user for future reference.

    Use this to store user preferences, portfolio interests, research focus areas,
    or any facts that should persist across conversation sessions.

    Args:
        user_id: The user identifier to save the memory for.
        topic: The topic key (e.g., 'portfolio', 'preferences', 'investment_style', 'watchlist').
        content: The memory content to store.

    Returns:
        Confirmation message.
    """
    if _store is None:
        return json.dumps({"status": "unavailable", "message": "Long-term memory store is not configured. Memory not saved."})

    namespace = _get_namespace(user_id)

    try:
        _store.put(namespace, topic, {"content": content})
        return json.dumps({"status": "saved", "topic": topic, "message": f"Memory saved for topic '{topic}'."})
    except Exception as e:
        logger.exception(f"Error saving memory for user {user_id}: {e}")
        return json.dumps({"status": "error", "message": f"Failed to save memory: {str(e)}"})


@tool
def delete_user_memory(user_id: str, topic: str) -> str:
    """Delete a specific memory about the user.

    Args:
        user_id: The user identifier whose memory to delete.
        topic: The topic key of the memory to delete.

    Returns:
        Confirmation message.
    """
    if _store is None:
        return json.dumps({"status": "unavailable", "message": "Long-term memory store is not configured."})

    namespace = _get_namespace(user_id)

    try:
        _store.delete(namespace, topic)
        return json.dumps({"status": "deleted", "topic": topic, "message": f"Memory for topic '{topic}' has been deleted."})
    except Exception as e:
        logger.exception(f"Error deleting memory for user {user_id}: {e}")
        return json.dumps({"status": "error", "message": f"Failed to delete memory: {str(e)}"})

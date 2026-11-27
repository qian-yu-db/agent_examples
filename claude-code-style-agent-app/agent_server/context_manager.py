"""Context manager — keeps conversations within token limits via summarization."""

import logging

logger = logging.getLogger(__name__)


class ContextManager:
    """Manages conversation context to stay within LLM token limits.

    When the estimated token count exceeds *summarize_threshold*, older messages
    are summarized into a single condensed message while the most recent
    *keep_recent* messages are preserved verbatim.
    """

    def __init__(
        self,
        max_tokens: int = 200_000,
        summarize_threshold: int = 150_000,
        keep_recent: int = 5,
        chars_per_token: int = 4,
    ):
        self.max_tokens = max_tokens
        self.summarize_threshold = summarize_threshold
        self.keep_recent = keep_recent
        self.chars_per_token = chars_per_token

    def estimate_tokens(self, messages: list[dict]) -> int:
        """Rough token estimate: sum of content lengths / chars_per_token."""
        total_chars = 0
        for msg in messages:
            content = msg.get("content") or ""
            if isinstance(content, str):
                total_chars += len(content)
            # tool_calls arguments also contribute
            for tc in msg.get("tool_calls", []):
                fn = tc.get("function", {})
                total_chars += len(fn.get("arguments", ""))
        return total_chars // self.chars_per_token

    def needs_summarization(self, messages: list[dict]) -> bool:
        return self.estimate_tokens(messages) > self.summarize_threshold

    def prepare_messages(
        self,
        system_prompt: str,
        conversation: list[dict],
        client=None,
        llm_endpoint: str = "",
    ) -> list[dict]:
        """Return a message list ready for the LLM, summarizing if needed.

        Args:
            system_prompt: The system prompt text.
            conversation: Current conversation messages (user/assistant/tool).
            client: OpenAI-compatible client for summarization calls.
            llm_endpoint: Model name for the summarization call.

        Returns:
            List of messages starting with the system prompt.
        """
        system_msg = {"role": "system", "content": system_prompt}

        if not self.needs_summarization(conversation):
            return [system_msg] + conversation

        # Split: older messages get summarized, recent ones stay
        split_idx = max(0, len(conversation) - self.keep_recent)
        older = conversation[:split_idx]
        recent = conversation[split_idx:]

        if not older:
            return [system_msg] + conversation

        logger.info(
            "Context manager: summarizing %d older messages (keeping %d recent)",
            len(older),
            len(recent),
        )

        summary_text = self._summarize(older, client, llm_endpoint)
        summary_msg = {
            "role": "user",
            "content": (
                f"[Context summary of earlier conversation]\n{summary_text}"
            ),
        }

        return [system_msg, summary_msg] + recent

    def _summarize(self, messages: list[dict], client, llm_endpoint: str) -> str:
        """Use a single LLM call to summarize older messages."""
        if client is None:
            # Fallback: simple truncation when no client is available
            parts = []
            for msg in messages:
                role = msg.get("role", "?")
                content = msg.get("content", "")
                if isinstance(content, str) and content.strip():
                    parts.append(f"{role}: {content[:200]}")
            return "Prior conversation summary:\n" + "\n".join(parts[-20:])

        # Build a summarization prompt
        conversation_text = ""
        for msg in messages:
            role = msg.get("role", "?")
            content = msg.get("content", "")
            if isinstance(content, str) and content.strip():
                conversation_text += f"[{role}]: {content}\n"

        # Truncate to avoid sending too much to the summarizer
        max_chars = 50_000
        if len(conversation_text) > max_chars:
            conversation_text = conversation_text[:max_chars] + "\n...(truncated)"

        response = client.chat.completions.create(
            model=llm_endpoint,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Summarize the following conversation concisely. "
                        "Preserve key facts, decisions, tool results, and "
                        "any information the assistant would need to continue "
                        "the conversation coherently. Be brief but complete."
                    ),
                },
                {"role": "user", "content": conversation_text},
            ],
        )

        return response.choices[0].message.content or "No summary generated."

"""Tests for ContextManager."""

from unittest.mock import MagicMock

from agent_server.context_manager import ContextManager


def _make_messages(contents: list[str], role: str = "user") -> list[dict]:
    return [{"role": role, "content": c} for c in contents]


class TestEstimateTokens:
    def test_empty_messages(self):
        cm = ContextManager(chars_per_token=4)
        assert cm.estimate_tokens([]) == 0

    def test_simple_content(self):
        cm = ContextManager(chars_per_token=4)
        messages = _make_messages(["Hello world!"])  # 12 chars -> 3 tokens
        assert cm.estimate_tokens(messages) == 3

    def test_multiple_messages(self):
        cm = ContextManager(chars_per_token=4)
        messages = _make_messages(["abcd", "efgh"])  # 4+4=8 chars -> 2 tokens
        assert cm.estimate_tokens(messages) == 2

    def test_includes_tool_call_arguments(self):
        cm = ContextManager(chars_per_token=4)
        messages = [
            {
                "role": "assistant",
                "content": "Hi",  # 2 chars
                "tool_calls": [
                    {"function": {"arguments": "12345678"}},  # 8 chars
                ],
            }
        ]
        # 2 + 8 = 10 chars -> 2 tokens
        assert cm.estimate_tokens(messages) == 2

    def test_none_content_treated_as_empty(self):
        cm = ContextManager(chars_per_token=4)
        messages = [{"role": "assistant", "content": None}]
        assert cm.estimate_tokens(messages) == 0


class TestNeedsSummarization:
    def test_under_threshold_returns_false(self):
        cm = ContextManager(summarize_threshold=100, chars_per_token=1)
        messages = _make_messages(["x" * 50])
        assert cm.needs_summarization(messages) is False

    def test_over_threshold_returns_true(self):
        cm = ContextManager(summarize_threshold=100, chars_per_token=1)
        messages = _make_messages(["x" * 200])
        assert cm.needs_summarization(messages) is True

    def test_exact_threshold_returns_false(self):
        cm = ContextManager(summarize_threshold=100, chars_per_token=1)
        messages = _make_messages(["x" * 100])
        assert cm.needs_summarization(messages) is False


class TestPrepareMessages:
    def test_no_summary_needed(self):
        cm = ContextManager(summarize_threshold=1000, chars_per_token=1)
        conversation = _make_messages(["hello", "world"])
        result = cm.prepare_messages("You are a bot", conversation)
        assert result[0] == {"role": "system", "content": "You are a bot"}
        assert result[1:] == conversation

    def test_with_summary_mocked_llm(self):
        cm = ContextManager(
            summarize_threshold=10,
            chars_per_token=1,
            keep_recent=1,
        )
        conversation = _make_messages(
            ["a" * 20, "b" * 20, "recent message"]
        )

        # Mock the LLM client
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "Summary of prior conversation"
        mock_client.chat.completions.create.return_value = mock_response

        result = cm.prepare_messages(
            "System prompt", conversation, mock_client, "test-model"
        )

        # Should be: system + summary + last 1 message
        assert len(result) == 3
        assert result[0]["role"] == "system"
        assert "[Context summary" in result[1]["content"]
        assert result[2]["content"] == "recent message"

    def test_summary_fallback_without_client(self):
        cm = ContextManager(
            summarize_threshold=10,
            chars_per_token=1,
            keep_recent=1,
        )
        conversation = _make_messages(["a" * 20, "b" * 20, "recent"])
        result = cm.prepare_messages("System", conversation, client=None)

        # Falls back to simple truncation summary
        assert len(result) == 3
        assert result[0]["role"] == "system"
        assert "summary" in result[1]["content"].lower()
        assert result[2]["content"] == "recent"

    def test_empty_conversation(self):
        cm = ContextManager(summarize_threshold=10, chars_per_token=1)
        result = cm.prepare_messages("System", [])
        assert len(result) == 1
        assert result[0]["role"] == "system"

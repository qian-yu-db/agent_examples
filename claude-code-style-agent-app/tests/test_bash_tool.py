import asyncio
import json

import pytest

from agent_server.tools.bash_tool import bash


@pytest.fixture
def run(event_loop):
    """Helper to run async functions."""
    def _run(coro):
        return event_loop.run_until_complete(coro)
    return _run


class TestBashBlocksDangerousCommands:
    @pytest.mark.parametrize(
        "cmd",
        [
            "rm -rf /",
            "mkfs /dev/sda",
            "dd if=/dev/zero of=/dev/sda",
            ":(){:|:&};:",
            "shutdown -h now",
            "reboot",
            "halt",
            "init 0",
        ],
    )
    @pytest.mark.asyncio
    async def test_bash_blocks_dangerous_commands(self, cmd):
        result = json.loads(await bash(cmd))
        assert result["exit_code"] == -1
        assert "Blocked" in result["error"]


class TestBashBlocksPatterns:
    @pytest.mark.parametrize(
        "cmd",
        [
            "rm -rf /",
            "echo hello > /dev/sda",
        ],
    )
    @pytest.mark.asyncio
    async def test_bash_blocks_patterns(self, cmd):
        result = json.loads(await bash(cmd))
        assert result["exit_code"] == -1
        assert "Blocked" in result["error"]


class TestBashTimeout:
    @pytest.mark.asyncio
    async def test_bash_timeout(self):
        result = json.loads(await bash("sleep 10", timeout=1))
        assert result["exit_code"] == -1
        assert "timed out" in result["error"]


class TestBashOutputTruncation:
    @pytest.mark.asyncio
    async def test_bash_output_truncation(self):
        # Generate output larger than 50k chars
        result = json.loads(await bash("python3 -c \"print('x' * 60000)\"", timeout=10))
        assert result["truncated"] is True
        assert len(result["stdout"]) == 50_000


class TestBashSuccess:
    @pytest.mark.asyncio
    async def test_bash_success(self):
        result = json.loads(await bash("echo hello world"))
        assert result["exit_code"] == 0
        assert result["stdout"].strip() == "hello world"
        assert result["truncated"] is False


class TestBashStderr:
    @pytest.mark.asyncio
    async def test_bash_captures_stderr(self):
        result = json.loads(await bash("echo error >&2"))
        assert "error" in result["stderr"]


class TestBashExitCode:
    @pytest.mark.asyncio
    async def test_bash_returns_exit_code(self):
        result = json.loads(await bash("exit 42"))
        assert result["exit_code"] == 42

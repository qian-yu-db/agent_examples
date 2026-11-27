import asyncio
import json
import os
import re

BLOCKED_COMMANDS = [
    "rm -rf /",
    "mkfs",
    "dd if=",
    ":(){",
    "shutdown",
    "reboot",
    "halt",
    "init 0",
]

BLOCKED_PATTERNS = [
    re.compile(r"rm\s+-rf\s+/[^/]?$"),
    re.compile(r">\s*/dev/sd"),
]

MAX_TIMEOUT = 120
MAX_OUTPUT = 50_000
SANDBOX_DIR = "/tmp/agent_sandbox"


def _is_blocked(command: str) -> str | None:
    for blocked in BLOCKED_COMMANDS:
        if blocked in command:
            return f"Blocked command: '{blocked}'"
    for pattern in BLOCKED_PATTERNS:
        if pattern.search(command):
            return f"Blocked pattern: '{pattern.pattern}'"
    return None


async def bash(command: str, timeout: int = 30) -> str:
    reason = _is_blocked(command)
    if reason:
        return json.dumps({"error": reason, "exit_code": -1})

    timeout = min(max(timeout, 1), MAX_TIMEOUT)

    os.makedirs(SANDBOX_DIR, exist_ok=True)

    try:
        proc = await asyncio.create_subprocess_shell(
            command,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=SANDBOX_DIR,
        )
        stdout_bytes, stderr_bytes = await asyncio.wait_for(
            proc.communicate(), timeout=timeout
        )

        stdout = stdout_bytes.decode(errors="replace")
        stderr = stderr_bytes.decode(errors="replace")

        truncated = False
        if len(stdout) > MAX_OUTPUT:
            stdout = stdout[:MAX_OUTPUT]
            truncated = True

        return json.dumps(
            {
                "stdout": stdout,
                "stderr": stderr,
                "exit_code": proc.returncode,
                "truncated": truncated,
            }
        )
    except asyncio.TimeoutError:
        proc.kill()
        return json.dumps({"error": f"Command timed out after {timeout}s", "exit_code": -1})
    except Exception as e:
        return json.dumps({"error": str(e), "exit_code": -1})

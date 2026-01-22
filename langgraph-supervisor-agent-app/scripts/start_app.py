"""
Start both the agent server and the chat app.
"""

import os
import subprocess
import sys
import time
from pathlib import Path


def main():
    """Start the agent server and chat app."""
    # Start the agent server
    server_process = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "agent_server.start_server:app", "--host", "0.0.0.0", "--port", "8000"],
        cwd=Path(__file__).parent.parent,
    )

    # Check if chat app should be started
    chat_app_port = os.environ.get("CHAT_APP_PORT", "3000")
    api_proxy = os.environ.get("API_PROXY", "http://localhost:8000/invocations")

    # Wait for server to be ready
    time.sleep(3)

    print(f"Agent server started on http://localhost:8000")
    print(f"API endpoint: {api_proxy}")
    print(f"Chat app port: {chat_app_port}")

    try:
        server_process.wait()
    except KeyboardInterrupt:
        server_process.terminate()
        print("\nShutting down...")


if __name__ == "__main__":
    main()

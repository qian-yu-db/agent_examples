"""Entry point for the MLflow AgentServer.

This module loads environment variables, triggers agent registration via
import, and starts the AgentServer with the chat proxy enabled.

Usage:
    uv run start-server          # via pyproject.toml [project.scripts]
    uv run python -m agent_server.start_server   # direct
"""

import logging

from dotenv import load_dotenv
from mlflow.genai.agent_server import AgentServer

# Load .env so local dev picks up DATABRICKS_CONFIG_PROFILE, etc.
load_dotenv(dotenv_path=".env", override=True)

# Importing agent.py registers the @invoke and @stream handlers
import agent_server.agent  # noqa: E402, F401

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)

agent_server = AgentServer("ResponsesAgent", enable_chat_proxy=True)
app = agent_server.app


def main():
    """Start the agent server (called by `start-server` script entry point)."""
    agent_server.run(app_import_string="agent_server.start_server:app")


if __name__ == "__main__":
    main()

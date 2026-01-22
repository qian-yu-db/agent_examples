import os
from dotenv import load_dotenv
from mlflow.genai.agent_server import AgentServer

# Load env vars from .env.local before importing the agent for proper auth
load_dotenv(dotenv_path=".env.local", override=True)

# Need to import the agent to register the functions with the server
import agent_server.agent  # noqa: E402, F401

agent_server = AgentServer("ResponsesAgent", enable_chat_proxy=True)

# Define the app as a module level variable to enable multiple workers
app = agent_server.app  # noqa: F841

# Only enable git-based version tracking if in a git repo
try:
    from mlflow.genai.agent_server import setup_mlflow_git_based_version_tracking
    setup_mlflow_git_based_version_tracking()
except Exception as e:
    print(f"Git-based version tracking disabled: {e}")


def main():
    agent_server.run(app_import_string="agent_server.start_server:app")

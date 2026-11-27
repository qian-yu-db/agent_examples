"""Databricks auth and config helpers."""
import os
from databricks.sdk import WorkspaceClient


def get_workspace_client() -> WorkspaceClient:
    return WorkspaceClient()


def get_databricks_host() -> str:
    w = get_workspace_client()
    host = w.config.host
    if host and not host.startswith("http"):
        host = f"https://{host}"
    return host

"""
Shared workspace configuration loader.

Replaces the duplicated boilerplate (~20 lines) across 9+ data prep and agent tool scripts.
Provides:
  - load_workspace_config() — finds and loads workspace_config.yaml
  - get_spark_session()     — creates DatabricksSession (local) or SparkSession (Databricks)
  - get_workspace_client()  — creates WorkspaceClient with the configured profile
"""

import os
from pathlib import Path

import yaml

CONFIG_FILENAME = "workspace_config.yaml"


def _is_databricks() -> bool:
    """Detect if code is running inside a Databricks workspace."""
    return "DATABRICKS_RUNTIME_VERSION" in os.environ


def _find_config(start_dir: str | Path | None = None) -> Path:
    """Walk up the directory tree from *start_dir* looking for CONFIG_FILENAME.

    Args:
        start_dir: Directory to start searching from. Defaults to cwd.

    Returns:
        Resolved Path to the config file.

    Raises:
        FileNotFoundError: If the config file is not found before reaching the filesystem root.
    """
    current = Path(start_dir or os.getcwd()).resolve()
    while True:
        candidate = current / CONFIG_FILENAME
        if candidate.is_file():
            return candidate
        parent = current.parent
        if parent == current:
            break
        current = parent
    raise FileNotFoundError(
        f"Could not find '{CONFIG_FILENAME}' in any parent directory of "
        f"'{start_dir or os.getcwd()}'. "
        f"Create one by copying workspace_config.yaml from the project root."
    )


def load_workspace_config(config_path: str | Path | None = None) -> dict:
    """Load workspace configuration from a YAML file.

    Args:
        config_path: Explicit path to a config file. When None, the function walks
                     up the directory tree from cwd to find workspace_config.yaml.

    Returns:
        Parsed configuration dict.
    """
    if config_path is not None:
        path = Path(config_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Config file not found: {path}")
    else:
        path = _find_config()

    with open(path, "r") as f:
        config = yaml.safe_load(f)

    print(f"Loaded workspace config from: {path}")
    return config


def get_spark_session(config: dict | None = None):
    """Create a Spark session appropriate for the current environment.

    - **Databricks workspace**: returns ``SparkSession.builder.getOrCreate()``
    - **Local IDE**: returns a ``DatabricksSession`` connected via the profile
      specified in ``config["profile"]``.

    Args:
        config: Workspace config dict. Required when running locally (needs ``profile`` key).

    Returns:
        A Spark session object.
    """
    if _is_databricks():
        print("Running in Databricks workspace")
        from pyspark.sql import SparkSession

        return SparkSession.builder.getOrCreate()

    print("Running in local IDE - setting up Databricks Connect")
    from databricks.connect import DatabricksSession

    # Clear conflicting environment variables that can interfere with profile auth
    for env_var in [
        "DATABRICKS_AUTH_TYPE",
        "DATABRICKS_METADATA_SERVICE_URL",
        "DATABRICKS_SERVERLESS_COMPUTE_ID",
    ]:
        os.environ.pop(env_var, None)

    if config is None:
        config = load_workspace_config()

    profile = config.get("profile", "DEFAULT")
    os.environ["DATABRICKS_CONFIG_PROFILE"] = profile
    spark = DatabricksSession.builder.profile(profile).getOrCreate()
    print(f"Connected to Databricks using profile: {profile}")
    return spark


def get_workspace_client(config: dict | None = None):
    """Create a Databricks WorkspaceClient using the configured profile.

    Args:
        config: Workspace config dict. When None, loads from workspace_config.yaml.

    Returns:
        A ``databricks.sdk.WorkspaceClient`` instance.
    """
    from databricks.sdk import WorkspaceClient

    if _is_databricks():
        return WorkspaceClient()

    if config is None:
        config = load_workspace_config()

    profile = config.get("profile", "DEFAULT")
    return WorkspaceClient(profile=profile)

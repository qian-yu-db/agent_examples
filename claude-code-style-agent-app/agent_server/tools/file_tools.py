import json
import os


class FileBackend:
    def __init__(self, base_path: str):
        self.base_path = os.path.abspath(base_path)

    def _resolve(self, path: str) -> str:
        full = os.path.normpath(os.path.join(self.base_path, path))
        if not full.startswith(os.path.normpath(self.base_path)):
            raise ValueError(f"Path traversal detected: {path}")
        return full


class LocalFileBackend(FileBackend):
    def read(self, path: str) -> str:
        full = self._resolve(path)
        with open(full) as f:
            return f.read()

    def write(self, path: str, content: str) -> str:
        full = self._resolve(path)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "w") as f:
            f.write(content)
        return full

    def list(self, directory: str = "") -> list[dict]:
        full = self._resolve(directory) if directory else self.base_path
        entries = []
        for name in sorted(os.listdir(full)):
            entry_path = os.path.join(full, name)
            entries.append(
                {
                    "name": name,
                    "type": "directory" if os.path.isdir(entry_path) else "file",
                    "size": os.path.getsize(entry_path) if os.path.isfile(entry_path) else None,
                }
            )
        return entries


class UCVolumeFileBackend(FileBackend):
    """File backend using Databricks UC Volumes via workspace client."""

    def __init__(self, base_path: str = "/Volumes/serverless_stable_bf2875_catalog/agents/agent_workspace"):
        super().__init__(base_path)
        from databricks.sdk import WorkspaceClient
        self.client = WorkspaceClient()

    def read(self, path: str) -> str:
        full = self._resolve(path)
        resp = self.client.files.download(full)
        return resp.contents.read().decode()

    def write(self, path: str, content: str) -> str:
        full = self._resolve(path)
        from io import BytesIO
        self.client.files.upload(full, BytesIO(content.encode()), overwrite=True)
        return full

    def list(self, directory: str = "") -> list[dict]:
        full = self._resolve(directory) if directory else self.base_path
        entries = []
        for item in self.client.files.list_directory_contents(full):
            entries.append(
                {
                    "name": item.path.split("/")[-1],
                    "type": "directory" if item.is_directory else "file",
                    "size": item.file_size,
                }
            )
        return entries


def get_file_backend(config_path: str | None = None) -> FileBackend:
    if os.environ.get("DATABRICKS_HOST"):
        return UCVolumeFileBackend(
            config_path or "/Volumes/serverless_stable_bf2875_catalog/agents/agent_workspace"
        )
    return LocalFileBackend(config_path or ".agent_workspace")


# Module-level backend instance
_backend: FileBackend | None = None


def _get_backend() -> FileBackend:
    global _backend
    if _backend is None:
        _backend = get_file_backend()
    return _backend


async def read_file(path: str) -> str:
    try:
        content = _get_backend().read(path)
        return json.dumps({"content": content, "path": path})
    except FileNotFoundError:
        return json.dumps({"error": f"File not found: {path}"})
    except ValueError as e:
        return json.dumps({"error": str(e)})
    except Exception as e:
        return json.dumps({"error": str(e)})


async def write_file(path: str, content: str) -> str:
    try:
        full = _get_backend().write(path, content)
        return json.dumps({"status": "ok", "path": path, "bytes": len(content)})
    except ValueError as e:
        return json.dumps({"error": str(e)})
    except Exception as e:
        return json.dumps({"error": str(e)})


async def list_files(directory: str = "") -> str:
    try:
        entries = _get_backend().list(directory)
        return json.dumps({"entries": entries, "directory": directory or "."})
    except FileNotFoundError:
        return json.dumps({"error": f"Directory not found: {directory}"})
    except ValueError as e:
        return json.dumps({"error": str(e)})
    except Exception as e:
        return json.dumps({"error": str(e)})

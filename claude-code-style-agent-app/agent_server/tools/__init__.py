"""Central tool registry — aggregates all tools into a single registry and schema generator."""

from pydantic import BaseModel

from agent_server.tools.bash_tool import bash
from agent_server.tools.file_tools import list_files, read_file, write_file
from agent_server.tools.memory_tools import memory_read, memory_search, memory_write
from agent_server.tools.schemas import (
    BashParams,
    CompanyInfoParams,
    FinancialQueryParams,
    ListFilesParams,
    MemoryReadParams,
    MemorySearchParams,
    MemoryWriteParams,
    ReadFileParams,
    SecSearchParams,
    WebSearchParams,
    WriteFileParams,
)

# Data tools are imported lazily to avoid config-load errors when agent_config.yaml
# doesn't exist yet (e.g., during tests that only exercise local tools).
_data_tools_loaded = False
_data_tool_fns = {}


def _ensure_data_tools():
    global _data_tools_loaded, _data_tool_fns
    if not _data_tools_loaded:
        from agent_server.tools.data_tools import (
            company_info,
            financial_query,
            sec_search,
            web_search,
        )

        _data_tool_fns = {
            "company_info": company_info,
            "sec_search": sec_search,
            "financial_query": financial_query,
            "web_search": web_search,
        }
        _data_tools_loaded = True
    return _data_tool_fns


# ---------------------------------------------------------------------------
# Registry — local tools always available; data tools loaded on first access
# ---------------------------------------------------------------------------

_LOCAL_TOOLS = {
    "bash": bash,
    "read_file": read_file,
    "write_file": write_file,
    "list_files": list_files,
    "memory_read": memory_read,
    "memory_write": memory_write,
    "memory_search": memory_search,
}


class _ToolRegistry(dict):
    """Dict that lazily loads data tools on first access."""

    def __init__(self):
        super().__init__(_LOCAL_TOOLS)

    def _load(self):
        if not _data_tools_loaded:
            self.update(_ensure_data_tools())

    def __getitem__(self, key):
        if key not in _LOCAL_TOOLS and not _data_tools_loaded:
            self._load()
        return super().__getitem__(key)

    def __contains__(self, key):
        if key not in _LOCAL_TOOLS and not _data_tools_loaded:
            self._load()
        return super().__contains__(key)

    def keys(self):
        self._load()
        return super().keys()

    def values(self):
        self._load()
        return super().values()

    def items(self):
        self._load()
        return super().items()

    def __len__(self):
        self._load()
        return super().__len__()


TOOL_REGISTRY = _ToolRegistry()


# ---------------------------------------------------------------------------
# Tool metadata and schema generation
# ---------------------------------------------------------------------------

_TOOL_METADATA: dict[str, dict] = {
    "bash": {
        "description": "Execute a shell command in a sandboxed environment",
        "params_model": BashParams,
    },
    "read_file": {
        "description": "Read a file from the persistent workspace",
        "params_model": ReadFileParams,
    },
    "write_file": {
        "description": "Write or overwrite a file in the persistent workspace",
        "params_model": WriteFileParams,
    },
    "list_files": {
        "description": "List files and directories in the workspace",
        "params_model": ListFilesParams,
    },
    "memory_read": {
        "description": "Read a memory topic or the memory index",
        "params_model": MemoryReadParams,
    },
    "memory_write": {
        "description": "Save a memory topic with markdown content",
        "params_model": MemoryWriteParams,
    },
    "memory_search": {
        "description": "Search across all memories by keyword",
        "params_model": MemorySearchParams,
    },
    "company_info": {
        "description": "Look up S&P 500 company information by ticker or sector",
        "params_model": CompanyInfoParams,
    },
    "sec_search": {
        "description": "Search SEC 10-K filings with optional ticker and year filters",
        "params_model": SecSearchParams,
    },
    "financial_query": {
        "description": "Query structured financial data via Databricks Genie",
        "params_model": FinancialQueryParams,
    },
    "web_search": {
        "description": "Search the web for recent news using Tavily",
        "params_model": WebSearchParams,
    },
}


def get_tool_schemas() -> list[dict]:
    """Generate OpenAI function-calling format schemas for all tools."""
    schemas = []
    for name, meta in _TOOL_METADATA.items():
        model: type[BaseModel] = meta["params_model"]
        json_schema = model.model_json_schema()
        schemas.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": meta["description"],
                    "parameters": {
                        "type": "object",
                        "properties": json_schema.get("properties", {}),
                        "required": json_schema.get("required", []),
                    },
                },
            }
        )
    return schemas

from pydantic import BaseModel, Field


# ── Bash & File Tool Schemas ──────────────────────────────────────────

class BashParams(BaseModel):
    command: str = Field(..., description="Shell command to execute")
    timeout: int = Field(default=30, description="Timeout in seconds (max 120)")


class ReadFileParams(BaseModel):
    path: str = Field(..., description="File path relative to workspace root")


class WriteFileParams(BaseModel):
    path: str = Field(..., description="File path relative to workspace root")
    content: str = Field(..., description="File content to write")


class ListFilesParams(BaseModel):
    directory: str = Field(
        default="", description="Directory path relative to workspace root (empty=root)"
    )


# ── Data Tool Schemas ─────────────────────────────────────────────────

class CompanyInfoParams(BaseModel):
    ticker: str = Field(..., description="Stock ticker symbol (e.g., AAPL, NVDA)")
    search_type: str = Field(
        default="ticker", description="Search by 'ticker' or 'sector'"
    )


class SecSearchParams(BaseModel):
    query: str = Field(..., description="Search query for SEC 10-K documents")
    ticker: str | None = Field(
        default=None, description="Filter by ticker (lowercase, e.g., 'aapl')"
    )
    year: str | None = Field(
        default=None, description="Filter by year (e.g., '2023')"
    )


class FinancialQueryParams(BaseModel):
    query: str = Field(
        ..., description="Natural language question about financial statements"
    )


class WebSearchParams(BaseModel):
    query: str = Field(..., description="Web search query for recent news")


# ── Memory Tool Schemas ──────────────────────────────────────────────

class MemoryReadParams(BaseModel):
    topic: str | None = Field(default=None, description="Topic to read (None=read index)")


class MemoryWriteParams(BaseModel):
    topic: str = Field(..., description="Memory topic name (becomes filename)")
    content: str = Field(..., description="Memory content (markdown)")


class MemorySearchParams(BaseModel):
    query: str = Field(..., description="Keyword search query across all memories")

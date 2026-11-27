# Databricks notebook source
# MAGIC %md
# MAGIC # Databricks Supervisor API Demo
# MAGIC
# MAGIC Tests the Supervisor API with five hosted tools in the `fevm-azure` workspace:
# MAGIC
# MAGIC - 3 UC functions — ticker lookup, sector listing, Tavily web search
# MAGIC - 1 knowledge_assistant — `sec_10k_assistant` (KA over SEC 10-K filings)
# MAGIC - 1 genie_space — Financial Statements Analysis
# MAGIC
# MAGIC Demonstrates: sync streaming, background mode, and trace destination.

# COMMAND ----------
# MAGIC %md
# MAGIC ## 1. Install dependencies

# COMMAND ----------
# MAGIC %pip install -q databricks-openai>=0.14.0 databricks-sdk>=0.55.0 mlflow>=3.8.0rc0
# dbutils.library.restartPython()

# COMMAND ----------
# MAGIC %md
# MAGIC ## 2. Set up client and tools

# COMMAND ----------
import json

import mlflow
from databricks.sdk import WorkspaceClient
from databricks_openai import DatabricksOpenAI

mlflow.openai.autolog()

w = WorkspaceClient()
client = DatabricksOpenAI(workspace_client=w, use_ai_gateway=True)

MODEL = "databricks-claude-sonnet-4-5"

TOOLS = [
    {
        "type": "uc_function",
        "uc_function": {
            "name": "serverless_stable_bf2875_catalog.agents.search_company_information_by_stock_ticker",
            "description": "Lookup S&P 500 company metadata by ticker symbol (e.g. 'AAPL', 'NVDA'). Returns sector, industry, location, S&P membership date, company age.",
        },
    },
    {
        "type": "uc_function",
        "uc_function": {
            "name": "serverless_stable_bf2875_catalog.agents.search_company_information_by_sector_group",
            "description": "List all S&P 500 companies in a sector group (e.g. 'Technology', 'Healthcare', 'Finance').",
        },
    },
    {
        "type": "uc_function",
        "uc_function": {
            "name": "serverless_stable_bf2875_catalog.agents.search_web_tavily",
            "description": "Real-time web search, last 30 days. Input: a search query string.",
        },
    },
    {
        "type": "knowledge_assistant",
        "knowledge_assistant": {
            "knowledge_assistant_id": "fc5417e4-99d1-4003-b4a9-f2718c146e43",
            "description": "SEC 10-K annual filings for S&P 500 companies. Use for risk factors, business strategy, competitive positioning, MD&A, governance.",
        },
    },
    {
        "type": "genie_space",
        "genie_space": {
            "id": "01f1316c774f1fe4acb05d87a9114eae",
            "description": "Financial Statements Analysis via SQL — balance sheet, income statement, cash flow by S&P 500 company and fiscal year.",
        },
    },
]

SYSTEM_INSTRUCTIONS = (
    "You are an equity research assistant for S&P 500 companies with five hosted "
    "tools. Route each query to the most appropriate tool(s) and synthesize a "
    "clear answer with citations. Use lowercase tickers in sec_10k_assistant "
    "queries. Scope: S&P 500 only."
)

print(f"Ready. Model={MODEL}, tools={len(TOOLS)}")

# COMMAND ----------
# MAGIC %md
# MAGIC ## 3. Smoke test — simple non-streaming call
# MAGIC
# MAGIC Should route to `search_company_information_by_stock_ticker`.

# COMMAND ----------
def ask(query: str, stream: bool = False, background: bool = False, extra_body: dict | None = None):
    """Helper — calls responses.create() with the shared TOOLS list."""
    kwargs = dict(
        model=MODEL,
        instructions=SYSTEM_INSTRUCTIONS,
        input=[{"type": "message", "role": "user", "content": query}],
        tools=TOOLS,
        stream=stream,
        background=background,
    )
    if extra_body:
        kwargs["extra_body"] = extra_body
    return client.responses.create(**kwargs)


resp = ask("What sector is NVDA in?")
print("status:", resp.status)
for item in resp.output or []:
    print(f"[{item.type}]", item)

# COMMAND ----------
# MAGIC %md
# MAGIC ## 4. Tool-by-tool routing test

# COMMAND ----------
# MAGIC %md
# MAGIC ### 4a. ticker lookup — `search_company_information_by_stock_ticker`

# COMMAND ----------
print(ask("Where is Microsoft headquartered and what sector is it in?").output[-1])

# COMMAND ----------
# MAGIC %md
# MAGIC ### 4b. sector listing — `search_company_information_by_sector_group`

# COMMAND ----------
print(ask("List three companies in the Healthcare sector of the S&P 500.").output[-1])

# COMMAND ----------
# MAGIC %md
# MAGIC ### 4c. web search — `search_web_tavily`

# COMMAND ----------
print(ask("What was Apple's most recent product announcement this month?").output[-1])

# COMMAND ----------
# MAGIC %md
# MAGIC ### 4d. SEC 10-K RAG — `sec_10k_assistant`

# COMMAND ----------
print(ask("What are NVIDIA's top three risk factors from its 2023 10-K?").output[-1])

# COMMAND ----------
# MAGIC %md
# MAGIC ### 4e. financial statements SQL — `genie_space`

# COMMAND ----------
print(ask("What was Apple's total revenue in fiscal year 2023?").output[-1])

# COMMAND ----------
# MAGIC %md
# MAGIC ## 5. Streaming demo

# COMMAND ----------
stream_resp = ask("Compare NVDA and AMD on sector and business focus.", stream=True)
for event in stream_resp:
    etype = getattr(event, "type", None)
    if etype == "response.output_text.delta":
        print(event.delta, end="", flush=True)
    elif etype and etype.endswith(".done"):
        print(f"\n[event] {etype}")
print("\n--- stream end ---")

# COMMAND ----------
# MAGIC %md
# MAGIC ## 6. Background mode demo
# MAGIC
# MAGIC Long-running queries — submit async, poll `responses.retrieve(id)` until terminal status.

# COMMAND ----------
import time

bg_resp = ask(
    "Give a full equity research summary of NVDA: sector, most recent fiscal revenue, "
    "top risk factors from the 10-K, and any news from the last 30 days.",
    background=True,
)
print(f"Submitted: id={bg_resp.id}, initial status={bg_resp.status}")

poll_count = 0
while bg_resp.status in ("queued", "in_progress"):
    poll_count += 1
    time.sleep(2)
    bg_resp = client.responses.retrieve(bg_resp.id)
    print(f"  poll {poll_count}: status={bg_resp.status}, items={len(bg_resp.output or [])}")

print(f"\nTerminal status: {bg_resp.status}")
for item in bg_resp.output or []:
    if item.type == "message":
        for part in item.content:
            if part.type == "output_text":
                print(part.text)

# COMMAND ----------
# MAGIC %md
# MAGIC ## 7. Trace destination — write full agent-loop trace to a UC table
# MAGIC
# MAGIC Set `CATALOG`, `SCHEMA`, `TABLE_PREFIX` to a location where the calling user has CREATE TABLE.

# COMMAND ----------
CATALOG = "serverless_stable_bf2875_catalog"
SCHEMA = "agents"
TABLE_PREFIX = "supervisor_api_demo_traces"

trace_resp = ask(
    "What sector is Apple in and what was its 2023 revenue?",
    extra_body={
        "trace_destination": {
            "catalog_name": CATALOG,
            "schema_name": SCHEMA,
            "table_prefix": TABLE_PREFIX,
        },
        "databricks_options": {"return_trace": True},
    },
)
print("status:", trace_resp.status)
# The returned trace is usually attached as a custom output
trace = getattr(trace_resp, "custom_outputs", None)
if trace:
    print("inline trace keys:", list(trace.keys()) if isinstance(trace, dict) else type(trace))
print(
    f"\nFull trace written to UC tables under: {CATALOG}.{SCHEMA}.{TABLE_PREFIX}_*"
)

# COMMAND ----------
# MAGIC %md
# MAGIC ## Done
# MAGIC
# MAGIC Next steps:
# MAGIC - Scaffold the full app: `supervisor-api-agent-app/`
# MAGIC - Deploy via DAB: `databricks bundle deploy --profile fevm-azure`
# MAGIC - See `supervisor-api-agent-app/README.md` for end-to-end docs.

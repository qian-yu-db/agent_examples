# Workspace Setup Guide

## Overview

This guide explains how to set up all Databricks resources needed for the `agent_examples` project in a new workspace. The `setup_workspace.py` bootstrap script automates the creation of schemas, volumes, tables, UC functions, Vector Search endpoints, Tavily connections, and downstream config propagation. All steps are idempotent -- re-running them will skip resources that already exist.

## Quick Start

1. Copy `workspace_config.yaml` to `workspace_config.<name>.yaml` (e.g., `workspace_config.fevm_azure.yaml`)
2. Edit the new file: set `profile`, `catalog`, `schema`, endpoint names, and other workspace-specific values
3. Run the full setup:
   ```bash
   uv run python setup_workspace.py all --config workspace_config.<name>.yaml
   ```
4. Follow the manual steps printed at the end (Genie space creation, unstructured data pipeline)

## Prerequisites

- **Databricks CLI** v0.283.0+ installed and authenticated:
  ```bash
  databricks auth login --profile <your-profile>
  ```
- **uv** installed:
  ```bash
  brew install uv
  ```
- **Python 3.12+**
- A **Unity Catalog** already exists in the target workspace (the script creates schemas, not catalogs)
- **Local data files** present in `data/financials/`, `data/sec_docs/`, and `data/industry/` (these are committed to the repo)
- (Optional) **Tavily API key** stored in a Databricks secret scope for web search functionality

## Configuration Reference

The workspace config YAML (`workspace_config.yaml`) defines all workspace-specific settings:

| Field | Description | Example |
|-------|-------------|---------|
| `profile` | Databricks CLI profile name used for authentication | `DEFAULT` |
| `catalog` | Unity Catalog name (must already exist) | `fins_genai` |
| `schema` | Schema within the catalog (created by the script) | `agents` |
| `volumes.financial_data` | Volume name for financial parquet files | `financial_data` |
| `volumes.sec_docs` | Volume name for SEC 10-K PDF files | `sec_docs` |
| `table_prefix` | Prefix used for naming vector search indexes | `sec_docs` |
| `vector_search.endpoint_name` | Name for the Vector Search endpoint | `one-env-shared-endpoint-10` |
| `vector_search.embedding_model` | Embedding model for vector search | `databricks-gte-large-en` |
| `llm_endpoints.default` | Default LLM endpoint for most agents | `databricks-claude-sonnet-4` |
| `llm_endpoints.high_capacity` | Higher-capacity LLM for synthesis tasks | `databricks-claude-sonnet-4-5` |
| `llm_endpoints.transformation` | LLM for data transformation tasks | `databricks-gpt-oss-120b` |
| `llm_endpoints.quality_filter` | LLM for quality filtering | `databricks-claude-sonnet-4` |
| `genie_space_id` | Genie space ID (set after manual creation) | `01f0e835975712dfb706d68f72a93622` |
| `tavily.secret_scope` | Databricks secret scope containing Tavily API key | `LLM_tokens_qyu` |
| `tavily.secret_key` | Key name within the secret scope | `tavily` |
| `tavily.connection_name` | UC connection name for Tavily HTTP | `tavily_api` |
| `local_data.financials_dir` | Local path to financial parquet files | `data/financials` |
| `local_data.sec_docs_dir` | Local path to SEC 10-K PDFs | `data/sec_docs` |
| `local_data.industry_dir` | Local path to industry data files | `data/industry` |

## What Gets Created

The setup script creates or verifies the following resources:

| Resource | Type | Name/Path |
|----------|------|-----------|
| Schema | UC Schema | `{catalog}.{schema}` |
| Volume | UC Volume | `{catalog}.{schema}.financial_data` |
| Volume | UC Volume | `{catalog}.{schema}.sec_docs` |
| Table | UC Table | `{catalog}.{schema}.balance_sheets` |
| Table | UC Table | `{catalog}.{schema}.income_statements` |
| Table | UC Table | `{catalog}.{schema}.cashflow` |
| Table | UC Table | `{catalog}.{schema}.sp500_company_entities` |
| Function | UC Function | `{catalog}.{schema}.search_company_information_by_stock_ticker` |
| Function | UC Function | `{catalog}.{schema}.search_company_information_by_sector_group` |
| Function | UC Function | `{catalog}.{schema}.search_web_tavily` |
| Endpoint | VS Endpoint | `{vector_search.endpoint_name}` |
| Connection | UC Connection | `{tavily.connection_name}` (HTTP to Tavily API) |

**Not created by this script** (requires manual steps or separate pipeline):
- Unity Catalog (must pre-exist)
- Vector Search Index (created by the unstructured data pipeline DAB job)
- Genie Space (created manually in the workspace UI)
- LLM Serving Endpoints (provisioned separately by workspace admins)

## Step-by-Step Guide

### 1. Check Workspace Status

Before making any changes, run the status check to see what already exists:

```bash
uv run python setup_workspace.py status --config workspace_config.fevm_azure.yaml
```

This produces a formatted report like:

```
Workspace Status (profile: fevm-azure)
========================================
  Catalog: serverless_stable_bf2875_catalog .. EXISTS
  Schema: agents ............................ MISSING
  Volume: financial_data .................... MISSING
  Volume: sec_docs .......................... MISSING
  Table: balance_sheets ..................... MISSING
  Table: income_statements .................. MISSING
  Table: cashflow ........................... MISSING
  Table: sp500_company_entities ............. MISSING
  UC Function: search_company_information_by_stock_ticker .. MISSING
  UC Function: search_company_information_by_sector_group .. MISSING
  UC Function: search_web_tavily ............ MISSING
  VS Endpoint: one-env-shared-endpoint-10 ... MISSING
  VS Index: ................................. MISSING
  Genie Space configured .................... MISSING
  Tavily Connection: tavily_api ............. MISSING

Summary: 1/15 resources exist, 14 missing
```

### 2. Run Full Setup

Run all steps at once:

```bash
uv run python setup_workspace.py all --config workspace_config.fevm_azure.yaml
```

The `all` command executes these steps in order:
1. Verify the catalog exists (aborts if not)
2. Create the schema
3. Create volumes
4. Upload local data files to volumes
5. Create UC tables from parquet files
6. Create UC functions for company search
7. Create Vector Search endpoint (if not exists)
8. Create Tavily HTTP connection and web search function
9. Propagate config values into downstream YAML files

Each step is idempotent -- existing resources are skipped with a `[SKIP]` message.

### 3. Manual Steps

After the automated setup completes, several resources require manual creation:

#### Creating a Genie Space

Genie Spaces cannot be created via API and must be set up through the workspace UI:

1. Navigate to your Databricks workspace
2. Go to **Genie** in the left sidebar
3. Click **Create new space**
4. Add these tables as data sources:
   - `{catalog}.{schema}.balance_sheets`
   - `{catalog}.{schema}.income_statements`
   - `{catalog}.{schema}.cashflow`
5. Copy the space ID from the URL: the URL will look like `/genie/rooms/<SPACE_ID>`
6. Update your workspace config file:
   ```yaml
   genie_space_id: "<SPACE_ID>"
   ```
7. Re-run config propagation to push the new ID to all downstream configs:
   ```bash
   uv run python setup_workspace.py generate-configs --config workspace_config.fevm_azure.yaml
   ```

#### Running the Unstructured Data Pipeline

The PDF parsing and vector index creation is handled by a separate Databricks Asset Bundle job:

```bash
cd agent_infra/unstructured_data_preparation
databricks bundle deploy --profile <profile> --var="catalog=<catalog>,schema=<schema>"
databricks bundle run unstructured_data_prep_job --profile <profile>
```

This job:
- Reads PDFs from the `sec_docs` volume
- Parses and chunks the documents
- Creates embeddings using the configured embedding model
- Creates/updates the Vector Search index: `{catalog}.{schema}.{table_prefix}_gold_content_vs_index`

The job may take 15-30 minutes depending on the volume of documents.

#### Verifying LLM Endpoints

Confirm that the LLM serving endpoints referenced in your config are available:

```bash
databricks serving-endpoints list --profile <profile> --output json | jq '.[].name'
```

Compare the output against the endpoints in your workspace config (`llm_endpoints` section). If any are missing, contact your workspace administrator to provision them.

## Running Individual Steps

Each setup step can be run independently. This is useful for debugging or re-running a specific step.

### Upload Data

Upload local parquet and PDF files to Databricks Volumes:

```bash
uv run python setup_workspace.py upload-data --config workspace_config.fevm_azure.yaml
```

Uploads:
- `data/financials/*.parquet` to `/Volumes/{catalog}/{schema}/financial_data/`
- `data/industry/sp500_company_entities.parquet` to `/Volumes/{catalog}/{schema}/financial_data/`
- `data/sec_docs/*.pdf` to `/Volumes/{catalog}/{schema}/sec_docs/`

### Create Tables

Create UC tables from parquet files already in Volumes:

```bash
uv run python setup_workspace.py tables --config workspace_config.fevm_azure.yaml
```

Creates: `balance_sheets`, `income_statements`, `cashflow`, `sp500_company_entities`

### Create UC Functions

Create Unity Catalog functions for company information lookup:

```bash
uv run python setup_workspace.py uc-functions --config workspace_config.fevm_azure.yaml
```

Creates:
- `search_company_information_by_stock_ticker(ticker_symbol STRING)` -- queries `sp500_company_entities` by ticker
- `search_company_information_by_sector_group(input_sector_group STRING)` -- queries by sector group

### Create Vector Search Endpoint

Create the Vector Search endpoint (not the index):

```bash
uv run python setup_workspace.py vector-search --config workspace_config.fevm_azure.yaml
```

The endpoint may take 5-10 minutes to become ONLINE. The script polls until ready. The actual vector search **index** is created by the unstructured data pipeline (see manual steps above).

### Create Tavily Connection

Set up the Tavily web search integration:

```bash
uv run python setup_workspace.py tavily --config workspace_config.fevm_azure.yaml
```

Creates:
- UC HTTP connection to `api.tavily.com` using a secret-backed bearer token
- `search_web_tavily(query STRING)` UC function that calls the Tavily search API

**Prerequisite**: A Databricks secret scope must already contain your Tavily API key:
```bash
databricks secrets create-scope <scope> --profile <profile>
databricks secrets put-secret <scope> <key> --profile <profile>
```

### Generate Configs

Propagate workspace-specific values into all downstream YAML config files:

```bash
uv run python setup_workspace.py generate-configs --config workspace_config.fevm_azure.yaml
```

Updates these files:
- `configs/langgraph_agent_config.yaml` -- catalog, schema, genie_space_id, vs_endpoint_name, all LLM endpoints
- `configs/openai_agent_config.yaml` -- catalog, schema, genie_space_id, LLM endpoints
- `plain-python-agent-app/agent_server/agent_config.yaml` -- catalog, schema, tool references, genie_space_id, LLM endpoint
- `plain-python-agent-app/databricks.yml` -- securable_full_name references, space_id, serving endpoint name

## Troubleshooting

### Authentication Errors

If you see `AuthenticationError` or `401 Unauthorized`:

```bash
# Re-authenticate
databricks auth login --profile <profile>

# Verify the profile works
databricks auth profiles
databricks workspace list / --profile <profile>
```

### Catalog Not Found

The script does not create catalogs. Verify the catalog exists:

```bash
databricks unity-catalog catalogs list --profile <profile>
```

If the catalog does not exist, create it through the workspace admin console or ask a workspace admin.

### Vector Search Endpoint Stuck Provisioning

If the VS endpoint stays in `PROVISIONING` state for more than 15 minutes:
- Check the workspace admin console for quota limits
- Verify your workspace has Vector Search enabled
- Contact your workspace administrator

### Secret Scope Missing

The Tavily integration requires a pre-existing secret scope:

```bash
# Create the scope
databricks secrets create-scope <scope> --profile <profile>

# Add the Tavily API key
databricks secrets put-secret <scope> <key> --profile <profile>

# Verify
databricks secrets list-secrets <scope> --profile <profile>
```

### Permission Denied

Common permission issues and fixes:
- **Cannot create schema**: Need `CREATE SCHEMA` permission on the catalog
- **Cannot create volume**: Need `MANAGE` permission on the schema
- **Cannot create function**: Need `CREATE FUNCTION` permission on the schema
- **Cannot create table**: Need `CREATE TABLE` permission on the schema
- **Cannot access VS endpoint**: Need `CAN_MANAGE` permission on the endpoint

### Config Propagation Issues

If `generate-configs` produces unexpected results:
- Check that the source workspace config has all required fields
- For `databricks.yml`, the script uses string replacement (not YAML parsing) to preserve `${var}` references -- verify the file structure has not changed significantly
- Run `git diff` after `generate-configs` to review all changes before committing

## Architecture

The workspace config (`workspace_config.yaml`) acts as the single source of truth for workspace-specific settings. The `generate-configs` subcommand propagates these values into the various downstream config files used by different agent implementations:

```
workspace_config.yaml (source of truth)
    |
    +-- generate-configs -->  configs/langgraph_agent_config.yaml
    |                         configs/openai_agent_config.yaml
    |                         plain-python-agent-app/agent_server/agent_config.yaml
    |                         plain-python-agent-app/databricks.yml
    |
    +-- loaded at runtime by src/utils/workspace_config.py
```

This architecture means you only need to maintain one config file per workspace. When switching workspaces, copy the template, edit it for your target workspace, and run `generate-configs` to update everything.

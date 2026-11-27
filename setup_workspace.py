"""
Bootstrap script to set up all Databricks workspace resources for agent_examples.

Usage:
    uv run python setup_workspace.py status [--config path]
    uv run python setup_workspace.py all [--config path]
    uv run python setup_workspace.py tables [--config path]
    uv run python setup_workspace.py uc-functions [--config path]
    uv run python setup_workspace.py vector-search [--config path]
    uv run python setup_workspace.py tavily [--config path]
    uv run python setup_workspace.py upload-data [--config path]
    uv run python setup_workspace.py generate-configs [--config path]
"""

import argparse
import glob
import os
import sys
import time

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_config(config_path: str) -> dict:
    """Load workspace config using the workspace_config loader."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from src.utils.workspace_config import load_workspace_config
    return load_workspace_config(config_path)


def _get_clients(config: dict):
    """Return (spark, workspace_client) for the given config."""
    from src.utils.workspace_config import get_spark_session, get_workspace_client
    spark = get_spark_session(config)
    w = get_workspace_client(config)
    return spark, w


def _sql_result_non_empty(spark, sql: str) -> bool:
    """Return True if the SQL query returns at least one row."""
    try:
        return spark.sql(sql).count() > 0
    except Exception:
        return False


def _check_exists(label: str, exists: bool, results: list) -> bool:
    """Print a formatted status line and append to results list."""
    status = "EXISTS" if exists else "MISSING"
    tag = "\033[32mEXISTS\033[0m" if exists else "\033[31mMISSING\033[0m"
    dots = "." * max(2, 50 - len(label))
    print(f"  {label} {dots} {tag}")
    results.append((label, exists))
    return exists


# ---------------------------------------------------------------------------
# Subcommand: status
# ---------------------------------------------------------------------------

def cmd_status(config: dict):
    """Read-only check of all workspace resources."""
    spark, w = _get_clients(config)
    catalog = config["catalog"]
    schema = config["schema"]
    volumes = config.get("volumes", {})
    table_prefix = config.get("table_prefix", "sec_docs")
    vs_cfg = config.get("vector_search", {})
    vs_endpoint = vs_cfg.get("endpoint_name", "")
    genie_space_id = config.get("genie_space_id", "")
    tavily_cfg = config.get("tavily", {})
    connection_name = tavily_cfg.get("connection_name", "tavily_api")
    profile = config.get("profile", "unknown")

    print(f"\nWorkspace Status (profile: {profile})")
    print("=" * 55)

    results = []

    # Catalog
    _check_exists(
        f"Catalog: {catalog}",
        _sql_result_non_empty(spark, f"SHOW CATALOGS LIKE '{catalog}'"),
        results,
    )

    # Schema
    _check_exists(
        f"Schema: {schema}",
        _sql_result_non_empty(spark, f"SHOW SCHEMAS IN {catalog} LIKE '{schema}'"),
        results,
    )

    # Volumes
    for vol_key, vol_name in volumes.items():
        try:
            vol_rows = spark.sql(f"SHOW VOLUMES IN {catalog}.{schema}").collect()
            vol_names = {r["volume_name"] for r in vol_rows}
            exists = vol_name in vol_names
        except Exception:
            exists = False
        _check_exists(f"Volume: {vol_name}", exists, results)

    # Tables
    table_names = [
        "balance_sheets",
        "income_statements",
        "cashflow",
        "sp500_company_entities",
    ]
    for tbl in table_names:
        _check_exists(
            f"Table: {tbl}",
            _sql_result_non_empty(spark, f"SHOW TABLES IN {catalog}.{schema} LIKE '{tbl}'"),
            results,
        )

    # UC Functions
    uc_functions = [
        "search_company_information_by_stock_ticker",
        "search_company_information_by_sector_group",
        "search_web_tavily",
    ]
    for fn in uc_functions:
        _check_exists(
            f"UC Function: {fn}",
            _sql_result_non_empty(spark, f"SHOW USER FUNCTIONS IN {catalog}.{schema} LIKE '{fn}'"),
            results,
        )

    # Vector Search endpoint
    vs_exists = False
    if vs_endpoint:
        try:
            w.vector_search_endpoints.get_endpoint(vs_endpoint)
            vs_exists = True
        except Exception:
            vs_exists = False
    _check_exists(f"VS Endpoint: {vs_endpoint}", vs_exists, results)

    # Vector Search index
    vs_index_name = f"{catalog}.{schema}.{table_prefix}_gold_content_vs_index"
    vs_index_exists = False
    try:
        w.vector_search_indexes.get_index(vs_index_name)
        vs_index_exists = True
    except Exception:
        vs_index_exists = False
    _check_exists(f"VS Index: {vs_index_name}", vs_index_exists, results)

    # Genie space
    genie_configured = genie_space_id and genie_space_id != "PLACEHOLDER_CREATE_MANUALLY"
    _check_exists("Genie Space configured", genie_configured, results)

    # Tavily connection
    tavily_exists = False
    try:
        tavily_exists = _sql_result_non_empty(
            spark, f"SHOW CONNECTIONS LIKE '{connection_name}'"
        )
    except Exception:
        tavily_exists = False
    _check_exists(f"Tavily Connection: {connection_name}", tavily_exists, results)

    # Summary
    total = len(results)
    found = sum(1 for _, e in results if e)
    missing = total - found
    print(f"\nSummary: {found}/{total} resources exist, {missing} missing")
    return missing == 0


# ---------------------------------------------------------------------------
# Subcommand: upload-data
# ---------------------------------------------------------------------------

def cmd_upload_data(config: dict):
    """Upload local parquet and PDF files to Databricks Volumes."""
    _, w = _get_clients(config)
    catalog = config["catalog"]
    schema = config["schema"]
    volumes = config.get("volumes", {})
    local_data = config.get("local_data", {})
    project_root = os.path.dirname(os.path.abspath(__file__))

    uploaded = 0

    # Financial parquet files
    fin_vol = volumes.get("financial_data", "financial_data")
    fin_dir = os.path.join(project_root, local_data.get("financials_dir", "data/financials"))
    if os.path.isdir(fin_dir):
        for fpath in sorted(glob.glob(os.path.join(fin_dir, "*.parquet"))):
            fname = os.path.basename(fpath)
            remote = f"/Volumes/{catalog}/{schema}/{fin_vol}/{fname}"
            print(f"[UPLOAD] {fname} -> {remote}")
            with open(fpath, "rb") as f:
                w.files.upload(remote, f, overwrite=True)
            uploaded += 1
    else:
        print(f"[WARN] Financials directory not found: {fin_dir}")

    # Industry parquet files
    ind_dir = os.path.join(project_root, local_data.get("industry_dir", "data/industry"))
    if os.path.isdir(ind_dir):
        for fpath in sorted(glob.glob(os.path.join(ind_dir, "*.parquet"))):
            fname = os.path.basename(fpath)
            remote = f"/Volumes/{catalog}/{schema}/{fin_vol}/{fname}"
            print(f"[UPLOAD] {fname} -> {remote}")
            with open(fpath, "rb") as f:
                w.files.upload(remote, f, overwrite=True)
            uploaded += 1
    else:
        print(f"[WARN] Industry directory not found: {ind_dir}")

    # SEC PDF files
    sec_vol = volumes.get("sec_docs", "sec_docs")
    sec_dir = os.path.join(project_root, local_data.get("sec_docs_dir", "data/sec_docs"))
    if os.path.isdir(sec_dir):
        for fpath in sorted(glob.glob(os.path.join(sec_dir, "*.pdf"))):
            fname = os.path.basename(fpath)
            remote = f"/Volumes/{catalog}/{schema}/{sec_vol}/{fname}"
            print(f"[UPLOAD] {fname} -> {remote}")
            with open(fpath, "rb") as f:
                w.files.upload(remote, f, overwrite=True)
            uploaded += 1
    else:
        print(f"[WARN] SEC docs directory not found: {sec_dir}")

    print(f"\n[DONE] Uploaded {uploaded} files")


# ---------------------------------------------------------------------------
# Subcommand: tables
# ---------------------------------------------------------------------------

def cmd_tables(config: dict):
    """Create structured tables from parquet files in Volumes."""
    spark, _ = _get_clients(config)
    catalog = config["catalog"]
    schema = config["schema"]
    volumes = config.get("volumes", {})
    fin_vol = volumes.get("financial_data", "financial_data")
    vol_path = f"/Volumes/{catalog}/{schema}/{fin_vol}"

    table_files = {
        "balance_sheets": f"{vol_path}/balance_sheets.parquet",
        "income_statements": f"{vol_path}/income_statements.parquet",
        "cashflow": f"{vol_path}/cashflow.parquet",
        "sp500_company_entities": f"{vol_path}/sp500_company_entities.parquet",
    }

    for table_name, parquet_path in table_files.items():
        full_table = f"{catalog}.{schema}.{table_name}"
        exists = _sql_result_non_empty(spark, f"SHOW TABLES IN {catalog}.{schema} LIKE '{table_name}'")
        if exists:
            print(f"[SKIP] Table '{full_table}' already exists")
            continue
        print(f"[CREATE] Creating table '{full_table}' from {parquet_path}")
        try:
            df = spark.read.parquet(parquet_path)
            df.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(full_table)
            print(f"[DONE] Table '{full_table}' created ({df.count()} rows)")
        except Exception as e:
            print(f"[ERROR] Failed to create table '{full_table}': {e}")


# ---------------------------------------------------------------------------
# Subcommand: uc-functions
# ---------------------------------------------------------------------------

def cmd_uc_functions(config: dict):
    """Create Unity Catalog functions for company search."""
    spark, _ = _get_clients(config)
    catalog = config["catalog"]
    schema = config["schema"]

    # Function 1: search by ticker
    fn_ticker = f"{catalog}.{schema}.search_company_information_by_stock_ticker"
    sql_ticker = f"""
CREATE OR REPLACE FUNCTION {fn_ticker} (
    ticker_symbol STRING COMMENT 'stock ticker symbol'
)
RETURNS TABLE
COMMENT 'Returns company information by stock ticker symbol from sp500 company entities'
RETURN
SELECT
    security,
    gics_sector,
    sector_group,
    gics_sub_industry,
    city,
    state,
    country,
    date_added,
    company_age
FROM {catalog}.{schema}.sp500_company_entities
WHERE symbol = ticker_symbol
;
"""

    # Function 2: search by sector group
    fn_sector = f"{catalog}.{schema}.search_company_information_by_sector_group"
    sql_sector = f"""
CREATE OR REPLACE FUNCTION {fn_sector} (
    input_sector_group STRING COMMENT 'sector group such as Industrial, Healthcare, Finance etc'
)
RETURNS TABLE
COMMENT 'Returns company information by stock ticker symbol from sp500 company entities'
RETURN
SELECT
    symbol,
    security,
    gics_sector,
    gics_sub_industry,
    city,
    state,
    country,
    date_added,
    company_age
FROM {catalog}.{schema}.sp500_company_entities
WHERE sector_group = input_sector_group
;
"""

    for fn_name, sql in [(fn_ticker, sql_ticker), (fn_sector, sql_sector)]:
        print(f"[CREATE] Creating UC function '{fn_name}'")
        try:
            spark.sql(sql)
            print(f"[DONE] UC function '{fn_name}' created")
        except Exception as e:
            print(f"[ERROR] Failed to create '{fn_name}': {e}")


# ---------------------------------------------------------------------------
# Subcommand: vector-search
# ---------------------------------------------------------------------------

def cmd_vector_search(config: dict):
    """Create Vector Search endpoint (index is created by the unstructured data pipeline)."""
    _, w = _get_clients(config)
    vs_cfg = config.get("vector_search", {})
    endpoint_name = vs_cfg.get("endpoint_name", "")

    if not endpoint_name:
        print("[ERROR] No vector_search.endpoint_name in config")
        return

    try:
        ep = w.vector_search_endpoints.get_endpoint(endpoint_name)
        print(f"[SKIP] VS endpoint '{endpoint_name}' already exists")
    except Exception:
        from databricks.sdk.service.vectorsearch import EndpointType

        print(f"[CREATE] Creating VS endpoint '{endpoint_name}'...")
        w.vector_search_endpoints.create_endpoint(
            name=endpoint_name,
            endpoint_type=EndpointType.STANDARD,
        )
        print("[WAIT] Polling until endpoint is ONLINE (may take 5-10 minutes)...")
        while True:
            ep = w.vector_search_endpoints.get_endpoint(endpoint_name)
            status = ep.endpoint_status.state.value if ep.endpoint_status else "UNKNOWN"
            if status == "ONLINE":
                print(f"[DONE] VS endpoint '{endpoint_name}' is ONLINE")
                break
            print(f"  Status: {status}, waiting 30s...")
            time.sleep(30)

    print(
        "\n  NOTE: The vector search INDEX is created by the unstructured data pipeline."
    )
    print("  Run the pipeline after setup:")
    print("    cd agent_infra/unstructured_data_preparation")
    catalog = config["catalog"]
    schema = config["schema"]
    profile = config.get("profile", "DEFAULT")
    print(f'    databricks bundle deploy --profile {profile} --var="catalog={catalog},schema={schema}"')
    print(f"    databricks bundle run unstructured_data_prep_job --profile {profile}")


# ---------------------------------------------------------------------------
# Subcommand: tavily
# ---------------------------------------------------------------------------

def cmd_tavily(config: dict):
    """Create Tavily HTTP connection and web search UC function."""
    spark, _ = _get_clients(config)
    catalog = config["catalog"]
    schema = config["schema"]
    tavily_cfg = config.get("tavily", {})
    secret_scope = tavily_cfg.get("secret_scope", "")
    secret_key = tavily_cfg.get("secret_key", "")
    connection_name = tavily_cfg.get("connection_name", "tavily_api")

    if not secret_scope or not secret_key:
        print("[ERROR] tavily.secret_scope and tavily.secret_key must be set in config")
        print("  Create a secret scope first:")
        print(f"    databricks secrets create-scope {secret_scope} --profile {config.get('profile', 'DEFAULT')}")
        print(f"    databricks secrets put-secret {secret_scope} {secret_key} --profile {config.get('profile', 'DEFAULT')}")
        return

    # Create connection
    sql_connection = f"""
CREATE CONNECTION IF NOT EXISTS {connection_name}
TYPE HTTP
OPTIONS (
  host 'https://api.tavily.com',
  port '443',
  base_path '/',
  bearer_token secret('{secret_scope}', '{secret_key}')
)
"""
    print(f"[CREATE] Creating UC connection '{connection_name}'")
    try:
        spark.sql(sql_connection)
        print(f"[DONE] UC connection '{connection_name}' created")
    except Exception as e:
        err_str = str(e)
        if "RESOURCE_DOES_NOT_EXIST" in err_str or "SecretScope" in err_str or "secret" in err_str.lower():
            print(f"[ERROR] Secret scope or key not found: {e}")
            print(f"  Create the secret scope and key first:")
            profile = config.get("profile", "DEFAULT")
            print(f"    databricks secrets create-scope {secret_scope} --profile {profile}")
            print(f"    databricks secrets put-secret {secret_scope} {secret_key} --profile {profile}")
        else:
            print(f"[ERROR] Failed to create connection: {e}")
        return

    # Create web search function
    fn_name = f"{catalog}.{schema}.search_web_tavily"
    sql_function = f"""
CREATE OR REPLACE FUNCTION {fn_name}(query STRING)
RETURNS STRING
LANGUAGE SQL
RETURN (
    http_request(
        conn => '{connection_name}',
        method => 'POST',
        path => '/search',
        json => to_json(named_struct(
            'query', query,
            'search_depth', 'advanced',
            'include_answser', true,
            'include_raw_content', false,
            'days', 30,
            'max_results', 5
        ))
    )
)
"""
    print(f"[CREATE] Creating UC function '{fn_name}'")
    try:
        spark.sql(sql_function)
        print(f"[DONE] UC function '{fn_name}' created")
    except Exception as e:
        print(f"[ERROR] Failed to create function '{fn_name}': {e}")


# ---------------------------------------------------------------------------
# Subcommand: genie
# ---------------------------------------------------------------------------

def cmd_genie(config: dict):
    """Create a Genie Space from the genie_space config section."""
    from scripts.create_genie_space import create_genie_space, update_genie_space, _space_exists

    _, w = _get_clients(config)
    genie_space_id = config.get("genie_space_id", "")
    genie_cfg = config.get("genie_space", {})

    if not genie_cfg:
        print("[SKIP] No 'genie_space' section in config — skipping Genie setup")
        return

    existing = _space_exists(w, genie_space_id)
    if existing:
        print(f"[SKIP] Genie Space already exists: '{existing.get('title')}' (ID: {genie_space_id})")
        return

    new_id = create_genie_space(w, config)
    host = w.config.host
    if host and not host.startswith("http"):
        host = f"https://{host}"
    print(f"\n  Genie Space URL: {host}/genie/rooms/{new_id}")
    print(f"\n  Update your workspace config with:")
    print(f"    genie_space_id: \"{new_id}\"")
    print(f"\n  Then re-run: uv run python setup_workspace.py generate-configs --config <your-config>.yaml")


# ---------------------------------------------------------------------------
# Subcommand: generate-configs
# ---------------------------------------------------------------------------

def cmd_generate_configs(config: dict):
    """Propagate workspace config values into downstream YAML config files."""
    import yaml

    project_root = os.path.dirname(os.path.abspath(__file__))
    catalog = config["catalog"]
    schema = config["schema"]
    vs_cfg = config.get("vector_search", {})
    vs_endpoint = vs_cfg.get("endpoint_name", "")
    genie_space_id = config.get("genie_space_id", "")
    llm_endpoints = config.get("llm_endpoints", {})
    default_llm = llm_endpoints.get("default", "databricks-claude-sonnet-4")
    high_capacity_llm = llm_endpoints.get("high_capacity", "databricks-claude-sonnet-4-5")

    updated_files = []

    # --- 1. configs/langgraph_agent_config.yaml ---
    lg_path = os.path.join(project_root, "configs", "langgraph_agent_config.yaml")
    if os.path.exists(lg_path):
        with open(lg_path, "r") as f:
            lg = yaml.safe_load(f)

        lg["databricks_config"]["catalog"] = catalog
        lg["databricks_config"]["schema"] = schema

        if "genie_agent_config" in lg:
            lg["genie_agent_config"]["genie_space_id"] = genie_space_id

        if "retriever_agent_config" in lg:
            lg["retriever_agent_config"]["vs_endpoint_name"] = vs_endpoint

        # Update LLM endpoints throughout
        for section_key in [
            "uc_function_agent_config",
            "genie_agent_config",
            "retriever_agent_config",
            "web_search_agent_config",
            "supervisor_agent_config",
            "planner_agent_config",
            "validator_agent_config",
        ]:
            if section_key in lg and "llm_config" in lg[section_key]:
                lg[section_key]["llm_config"]["llm_endpoint_name"] = default_llm

        # High-capacity endpoints
        for section_key in ["uc_function_agent_config", "synthesizer_agent_config"]:
            if section_key in lg and "llm_config" in lg[section_key]:
                lg[section_key]["llm_config"]["llm_endpoint_name"] = high_capacity_llm

        with open(lg_path, "w") as f:
            yaml.dump(lg, f, default_flow_style=False, sort_keys=False, allow_unicode=True, width=120)
        updated_files.append(lg_path)
        print(f"[DONE] Updated {lg_path}")
    else:
        print(f"[SKIP] File not found: {lg_path}")

    # --- 2. configs/openai_agent_config.yaml ---
    oai_path = os.path.join(project_root, "configs", "openai_agent_config.yaml")
    if os.path.exists(oai_path):
        with open(oai_path, "r") as f:
            oai = yaml.safe_load(f)

        oai["databricks_config"]["catalog"] = catalog
        oai["databricks_config"]["schema"] = schema

        if "genie_agent_config" in oai:
            oai["genie_agent_config"]["genie_space_id"] = genie_space_id

        for section_key in [
            "uc_function_agent_config",
            "rag_agent_config",
            "genie_agent_config",
            "supervisor_agent_config",
        ]:
            if section_key in oai and "llm_config" in oai[section_key]:
                oai[section_key]["llm_config"]["llm_endpoint_name"] = default_llm

        with open(oai_path, "w") as f:
            yaml.dump(oai, f, default_flow_style=False, sort_keys=False, allow_unicode=True, width=120)
        updated_files.append(oai_path)
        print(f"[DONE] Updated {oai_path}")
    else:
        print(f"[SKIP] File not found: {oai_path}")

    # --- 3. plain-python-agent-app/agent_server/agent_config.yaml ---
    pp_path = os.path.join(project_root, "plain-python-agent-app", "agent_server", "agent_config.yaml")
    if os.path.exists(pp_path):
        with open(pp_path, "r") as f:
            pp = yaml.safe_load(f)

        pp["databricks_config"]["catalog"] = catalog
        pp["databricks_config"]["schema"] = schema

        # Update tool configs
        if "tools_config" in pp:
            tc = pp["tools_config"]
            if "company_info" in tc and "uc_functions" in tc["company_info"]:
                tc["company_info"]["uc_functions"]["by_ticker"] = f"{catalog}.{schema}.search_company_information_by_stock_ticker"
                tc["company_info"]["uc_functions"]["by_sector"] = f"{catalog}.{schema}.search_company_information_by_sector_group"
            if "sec_search" in tc and "vector_search" in tc["sec_search"]:
                tc["sec_search"]["vector_search"]["endpoint"] = vs_endpoint
                tc["sec_search"]["vector_search"]["index"] = f"{catalog}.{schema}.sec_docs_gold_content_vs_index"
            if "financial_query" in tc and "genie" in tc["financial_query"]:
                tc["financial_query"]["genie"]["space_id"] = genie_space_id
            if "web_search" in tc:
                tc["web_search"]["uc_function"] = f"{catalog}.{schema}.search_web_tavily"

        if "agent_config" in pp and "llm_config" in pp["agent_config"]:
            pp["agent_config"]["llm_config"]["llm_endpoint_name"] = default_llm

        with open(pp_path, "w") as f:
            yaml.dump(pp, f, default_flow_style=False, sort_keys=False, allow_unicode=True, width=120)
        updated_files.append(pp_path)
        print(f"[DONE] Updated {pp_path}")
    else:
        print(f"[SKIP] File not found: {pp_path}")

    # --- 4. plain-python-agent-app/databricks.yml ---
    # This file uses ${var} references, so we use string replacement instead of YAML parsing.
    dab_path = os.path.join(project_root, "plain-python-agent-app", "databricks.yml")
    if os.path.exists(dab_path):
        with open(dab_path, "r") as f:
            content = f.read()

        original = content

        # Replace securable_full_name values: old catalog.schema -> new
        # Match pattern: securable_full_name: '<anything>.<anything>.<function_or_table>'
        import re
        content = re.sub(
            r"(securable_full_name:\s*')([^']+)\.([^']+)\.(search_company_information_by_stock_ticker')",
            rf"\g<1>{catalog}.{schema}.\g<4>",
            content,
        )
        content = re.sub(
            r"(securable_full_name:\s*')([^']+)\.([^']+)\.(search_company_information_by_sector_group')",
            rf"\g<1>{catalog}.{schema}.\g<4>",
            content,
        )
        content = re.sub(
            r"(securable_full_name:\s*')([^']+)\.([^']+)\.(search_web_tavily')",
            rf"\g<1>{catalog}.{schema}.\g<4>",
            content,
        )
        content = re.sub(
            r"(securable_full_name:\s*')([^']+)\.([^']+)\.(sec_docs_gold_content_vs_index')",
            rf"\g<1>{catalog}.{schema}.\g<4>",
            content,
        )

        # Replace genie space_id
        if genie_space_id:
            content = re.sub(
                r"(space_id:\s*')([^']*')",
                rf"\g<1>{genie_space_id}'",
                content,
            )

        # Replace serving endpoint name
        content = re.sub(
            r"(name:\s*')([^']*'[\s]*\n\s*permission:\s*'CAN_QUERY')",
            rf"name: '{default_llm}'\n            permission: 'CAN_QUERY'",
            content,
        )

        if content != original:
            with open(dab_path, "w") as f:
                f.write(content)
            updated_files.append(dab_path)
            print(f"[DONE] Updated {dab_path}")
        else:
            print(f"[SKIP] No changes needed in {dab_path}")
    else:
        print(f"[SKIP] File not found: {dab_path}")

    print(f"\nUpdated {len(updated_files)} config file(s)")


# ---------------------------------------------------------------------------
# Subcommand: all
# ---------------------------------------------------------------------------

def cmd_all(config: dict):
    """Run all setup steps in order."""
    spark, w = _get_clients(config)
    catalog = config["catalog"]
    schema = config["schema"]
    volumes = config.get("volumes", {})
    profile = config.get("profile", "DEFAULT")

    # Step 1: Check catalog exists
    print("\n[Step 1/9] Checking catalog...")
    if not _sql_result_non_empty(spark, f"SHOW CATALOGS LIKE '{catalog}'"):
        print(f"[ERROR] Catalog '{catalog}' does not exist. Create it first or update config.")
        print(f"  databricks unity-catalog catalogs create --name {catalog} --profile {profile}")
        return
    print(f"[DONE] Catalog '{catalog}' exists")

    # Step 2: Create schema
    print(f"\n[Step 2/9] Creating schema '{catalog}.{schema}'...")
    if _sql_result_non_empty(spark, f"SHOW SCHEMAS IN {catalog} LIKE '{schema}'"):
        print(f"[SKIP] Schema '{catalog}.{schema}' already exists")
    else:
        try:
            spark.sql(f"CREATE SCHEMA IF NOT EXISTS {catalog}.{schema}")
            print(f"[DONE] Schema '{catalog}.{schema}' created")
        except Exception as e:
            print(f"[ERROR] Failed to create schema: {e}")
            return

    # Step 3: Create volumes
    print(f"\n[Step 3/9] Creating volumes...")
    for vol_key, vol_name in volumes.items():
        full_vol = f"{catalog}.{schema}.{vol_name}"
        try:
            vol_rows = spark.sql(f"SHOW VOLUMES IN {catalog}.{schema}").collect()
            vol_names = {r["volume_name"] for r in vol_rows}
            if vol_name in vol_names:
                print(f"[SKIP] Volume '{full_vol}' already exists")
                continue
        except Exception:
            pass
        try:
            spark.sql(f"CREATE VOLUME IF NOT EXISTS {full_vol}")
            print(f"[DONE] Volume '{full_vol}' created")
        except Exception as e:
            print(f"[ERROR] Failed to create volume '{full_vol}': {e}")

    # Step 4: Upload data
    print(f"\n[Step 4/9] Uploading data to volumes...")
    cmd_upload_data(config)

    # Step 5: Create tables
    print(f"\n[Step 5/9] Creating tables from parquet...")
    cmd_tables(config)

    # Step 6: Create UC functions
    print(f"\n[Step 6/9] Creating UC functions...")
    cmd_uc_functions(config)

    # Step 7: Create VS endpoint
    print(f"\n[Step 7/9] Setting up Vector Search endpoint...")
    cmd_vector_search(config)

    # Step 8: Create Tavily connection + function
    print(f"\n[Step 8/10] Setting up Tavily web search...")
    cmd_tavily(config)

    # Step 9: Create Genie Space
    print(f"\n[Step 9/10] Setting up Genie Space...")
    cmd_genie(config)

    # Step 10: Generate configs
    print(f"\n[Step 10/10] Propagating config to downstream YAML files...")
    cmd_generate_configs(config)

    # Print manual steps
    print("\n" + "=" * 55)
    print("SETUP COMPLETE - Manual steps remaining:")
    print("=" * 55)

    genie_space_id = config.get("genie_space_id", "")
    if not genie_space_id or genie_space_id == "PLACEHOLDER_CREATE_MANUALLY":
        print("""
  1. CREATE GENIE SPACE:
     - Navigate to your workspace -> Genie
     - Create a new space with tables:
         {catalog}.{schema}.balance_sheets
         {catalog}.{schema}.income_statements
         {catalog}.{schema}.cashflow
     - Copy the space ID from the URL: /genie/rooms/<SPACE_ID>
     - Update workspace config: genie_space_id: "<SPACE_ID>"
     - Re-run: uv run python setup_workspace.py generate-configs --config <your-config>.yaml
""".format(catalog=catalog, schema=schema))

    print(f"""
  2. RUN UNSTRUCTURED DATA PIPELINE (creates VS index):
     cd agent_infra/unstructured_data_preparation
     databricks bundle deploy --profile {profile} --var="catalog={catalog},schema={schema}"
     databricks bundle run unstructured_data_prep_job --profile {profile}

  3. VERIFY LLM ENDPOINTS are available:
     databricks serving-endpoints list --profile {profile} --output json | jq '.[].name'
""")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Bootstrap Databricks workspace resources for agent_examples",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
subcommands:
  status          Check which resources exist (read-only)
  all             Run full setup (idempotent)
  upload-data     Upload local data files to Volumes
  tables          Create UC tables from parquet in Volumes
  uc-functions    Create UC functions for company search
  vector-search   Create Vector Search endpoint
  tavily          Create Tavily connection and web search function
  generate-configs  Propagate workspace config into downstream YAML files
""",
    )
    parser.add_argument(
        "--config",
        default="workspace_config.yaml",
        help="Path to workspace config YAML (default: workspace_config.yaml)",
    )

    subparsers = parser.add_subparsers(dest="command", help="Subcommand to run")

    # Add --config to each subparser so it works in any position
    _config_kwargs = dict(default=None, help="Path to workspace config YAML (overrides parent --config)")
    for name, hlp in [
        ("status", "Check which resources exist (read-only)"),
        ("all", "Run full setup (idempotent)"),
        ("upload-data", "Upload local data files to Volumes"),
        ("tables", "Create UC tables from parquet in Volumes"),
        ("uc-functions", "Create UC functions for company search"),
        ("vector-search", "Create Vector Search endpoint"),
        ("tavily", "Create Tavily connection and web search function"),
        ("genie", "Create Genie Space with financial tables"),
        ("generate-configs", "Propagate workspace config into downstream YAML files"),
    ]:
        sp = subparsers.add_parser(name, help=hlp)
        sp.add_argument("--config", **_config_kwargs)

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(1)

    # Subparser --config takes precedence over parent --config
    config_path = getattr(args, "config", None) or "workspace_config.yaml"
    config = _load_config(config_path)

    commands = {
        "status": cmd_status,
        "all": cmd_all,
        "upload-data": cmd_upload_data,
        "tables": cmd_tables,
        "uc-functions": cmd_uc_functions,
        "vector-search": cmd_vector_search,
        "tavily": cmd_tavily,
        "genie": cmd_genie,
        "generate-configs": cmd_generate_configs,
    }

    cmd_fn = commands.get(args.command)
    if cmd_fn:
        cmd_fn(config)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()

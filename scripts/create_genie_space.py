"""
Create or update a Databricks Genie Space from configuration.

Reads workspace_config.yaml for connection info and configs/genie_space_config.yaml
for the full knowledge store (instructions, SQL examples, joins, measures).

Uses the Databricks REST API serialized_space format to programmatically configure:
- Table descriptions and entity matching columns
- Text instructions for the LLM
- Curated SQL examples (produce "Trusted" responses)
- JOIN specifications between tables
- Reusable measures (SQL snippets with synonyms)
- Sample questions for the chat UI

Usage:
    uv run python scripts/create_genie_space.py [--config workspace_config.yaml]
    uv run python scripts/create_genie_space.py --config workspace_config.fevm_azure.yaml
    uv run python scripts/create_genie_space.py --config workspace_config.fevm_azure.yaml --update
"""

import argparse
import json
import sys
import os
import uuid

import yaml

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.utils.workspace_config import load_workspace_config, get_workspace_client


def _hex_id() -> str:
    """Generate a 32-char lowercase hex ID (required by Genie API)."""
    return uuid.uuid4().hex


def _find_warehouse(w, preferred_id: str = "") -> str:
    """Find a SQL warehouse. Prefers configured, then auto-detects."""
    if preferred_id:
        try:
            wh = w.warehouses.get(preferred_id)
            print(f"  Using configured warehouse: {wh.name} ({preferred_id})")
            return preferred_id
        except Exception:
            print(f"  [WARN] Configured warehouse_id '{preferred_id}' not found, auto-detecting...")

    warehouses = list(w.warehouses.list())
    if not warehouses:
        print("  [ERROR] No SQL warehouses found in workspace.")
        sys.exit(1)

    warehouses.sort(key=lambda wh: (
        0 if str(wh.state) == "State.RUNNING" else 1,
        wh.cluster_size or "",
    ))
    chosen = warehouses[0]
    print(f"  Auto-detected warehouse: {chosen.name} ({chosen.id}, state: {chosen.state})")
    return chosen.id


def _space_exists(w, space_id: str) -> dict | None:
    """Check if a Genie Space exists. Returns space dict or None."""
    if not space_id or space_id == "PLACEHOLDER_CREATE_MANUALLY":
        return None
    try:
        return w.api_client.do("GET", f"/api/2.0/genie/spaces/{space_id}")
    except Exception:
        return None


def _load_genie_config() -> dict:
    """Load configs/genie_space_config.yaml."""
    config_path = os.path.join(PROJECT_ROOT, "configs", "genie_space_config.yaml")
    if not os.path.exists(config_path):
        print(f"[ERROR] Genie space config not found: {config_path}")
        sys.exit(1)
    with open(config_path) as f:
        return yaml.safe_load(f)


def _build_serialized_space(genie_cfg: dict, catalog: str, schema: str) -> dict:
    """Build the serialized_space dict from genie_space_config.yaml."""

    # --- data_sources.tables ---
    tables = []
    for t in genie_cfg.get("tables", []):
        identifier = t["identifier"]
        if "." not in identifier:
            identifier = f"{catalog}.{schema}.{identifier}"

        table_entry = {"identifier": identifier}

        if t.get("description"):
            table_entry["description"] = [t["description"].strip()]

        if t.get("entity_matching_columns"):
            table_entry["column_configs"] = [
                {
                    "column_name": col,
                    "enable_format_assistance": True,
                    "enable_entity_matching": True,
                }
                for col in t["entity_matching_columns"]
            ]

        tables.append(table_entry)

    # Sort tables by identifier (required by API)
    tables.sort(key=lambda t: t["identifier"])

    # --- config.sample_questions ---
    sample_questions = []
    for q in genie_cfg.get("sample_questions", []):
        sample_questions.append({
            "id": _hex_id(),
            "question": [q],
        })

    # --- instructions.text_instructions (single entry, all instructions joined) ---
    text_instructions = []
    raw_instructions = genie_cfg.get("text_instructions", [])
    if raw_instructions:
        combined = "\n\n".join(instr.strip() for instr in raw_instructions)
        text_instructions = [{
            "id": _hex_id(),
            "content": [combined],
        }]

    # --- instructions.example_question_sqls ---
    example_sqls = []
    for ex in genie_cfg.get("example_queries", []):
        sql = ex["sql"].strip().format(catalog=catalog, schema=schema)
        example_sqls.append({
            "id": _hex_id(),
            "question": [ex["question"]],
            "sql": [sql],
        })

    # --- instructions.join_specs ---
    join_specs = []
    rt_map = {
        "one_to_one": "FROM_RELATIONSHIP_TYPE_ONE_TO_ONE",
        "one_to_many": "FROM_RELATIONSHIP_TYPE_ONE_TO_MANY",
        "many_to_one": "FROM_RELATIONSHIP_TYPE_MANY_TO_ONE",
    }
    for j in genie_cfg.get("join_specs", []):
        left = j["left_table"]
        right = j["right_table"]
        if "." not in left:
            left = f"{catalog}.{schema}.{left}"
        if "." not in right:
            right = f"{catalog}.{schema}.{right}"

        condition = j["condition"]
        rt = rt_map.get(j.get("relationship_type", "one_to_one"), "FROM_RELATIONSHIP_TYPE_ONE_TO_ONE")

        join_specs.append({
            "id": _hex_id(),
            "left": left,
            "right": right,
            "sql": [
                f"ON {condition}",
                f"--rt={rt}--",
            ],
        })

    # --- instructions.sql_snippets.measures ---
    measures = []
    for m in genie_cfg.get("measures", []):
        entry = {
            "id": _hex_id(),
            "alias": m["alias"],
            "sql": [m["sql"]],
            "display_name": m["display_name"],
        }
        if m.get("synonyms"):
            entry["synonyms"] = m["synonyms"]
        measures.append(entry)

    # --- Sort all ID-keyed arrays (required by API) ---
    sample_questions.sort(key=lambda x: x["id"])
    text_instructions.sort(key=lambda x: x["id"])
    example_sqls.sort(key=lambda x: x["id"])
    join_specs.sort(key=lambda x: x["id"])
    measures.sort(key=lambda x: x["id"])

    # --- Assemble ---
    serialized = {"version": 2}

    if sample_questions:
        serialized["config"] = {"sample_questions": sample_questions}

    if tables:
        serialized["data_sources"] = {"tables": tables}

    instructions = {}
    if text_instructions:
        instructions["text_instructions"] = text_instructions
    if example_sqls:
        instructions["example_question_sqls"] = example_sqls
    # join_specs via serialized_space is fragile; joins are better added via UI
    # if join_specs:
    #     instructions["join_specs"] = join_specs
    if measures:
        instructions.setdefault("sql_snippets", {})["measures"] = measures
    if instructions:
        serialized["instructions"] = instructions

    return serialized


def create_genie_space(w, config: dict) -> str:
    """Create a new Genie Space with full knowledge store. Returns space_id."""
    catalog = config["catalog"]
    schema = config["schema"]
    genie_cfg = _load_genie_config()
    ws_genie = config.get("genie_space", {})

    title = genie_cfg.get("title", "Genie Space")
    description = genie_cfg.get("description", "")
    warehouse_id = _find_warehouse(w, ws_genie.get("warehouse_id", ""))

    serialized = _build_serialized_space(genie_cfg, catalog, schema)

    print(f"\n[CREATE] Creating Genie Space: '{title}'")
    print(f"  Tables: {len(serialized.get('data_sources', {}).get('tables', []))}")
    print(f"  Instructions: {len(serialized.get('instructions', {}).get('text_instructions', []))}")
    print(f"  SQL Examples: {len(serialized.get('instructions', {}).get('example_question_sqls', []))}")
    print(f"  Measures: {len(serialized.get('instructions', {}).get('sql_snippets', {}).get('measures', []))}")
    print(f"  Sample Questions: {len(serialized.get('config', {}).get('sample_questions', []))}")

    result = w.api_client.do(
        "POST",
        "/api/2.0/genie/spaces",
        body={
            "warehouse_id": warehouse_id,
            "title": title,
            "description": description,
            "serialized_space": json.dumps(serialized),
        },
    )
    space_id = result["space_id"]
    print(f"[DONE] Created Genie Space (ID: {space_id})")
    return space_id


def update_genie_space(w, space_id: str, config: dict):
    """Update an existing Genie Space with full knowledge store from config."""
    catalog = config["catalog"]
    schema = config["schema"]
    genie_cfg = _load_genie_config()

    title = genie_cfg.get("title")
    description = genie_cfg.get("description")

    # Get current etag (required for serialized_space updates)
    current = w.api_client.do(
        "GET",
        f"/api/2.0/genie/spaces/{space_id}",
        query={"include_serialized_space": "true"},
    )
    serialized = _build_serialized_space(genie_cfg, catalog, schema)

    # Carry over the etag from current space (required for updates)
    current_ss = json.loads(current.get("serialized_space", "{}"))
    etag = current_ss.get("etag")
    if etag:
        serialized["etag"] = etag

    print(f"\n[UPDATE] Updating Genie Space '{title}' (ID: {space_id})")
    print(f"  Tables: {len(serialized.get('data_sources', {}).get('tables', []))}")
    print(f"  Instructions: {len(serialized.get('instructions', {}).get('text_instructions', []))}")
    print(f"  SQL Examples: {len(serialized.get('instructions', {}).get('example_question_sqls', []))}")
    print(f"  Measures: {len(serialized.get('instructions', {}).get('sql_snippets', {}).get('measures', []))}")

    body = {"serialized_space": json.dumps(serialized)}
    if title:
        body["title"] = title
    if description:
        body["description"] = description.strip()

    w.api_client.do("PATCH", f"/api/2.0/genie/spaces/{space_id}", body=body)
    print(f"[DONE] Genie Space updated")


def main():
    parser = argparse.ArgumentParser(
        description="Create or update a Databricks Genie Space with full knowledge store."
    )
    parser.add_argument(
        "--config",
        default="workspace_config.yaml",
        help="Path to workspace config YAML (default: workspace_config.yaml)",
    )
    parser.add_argument(
        "--update",
        action="store_true",
        help="Force update an existing space with current config values",
    )
    args = parser.parse_args()

    config = load_workspace_config(args.config)
    w = get_workspace_client(config)

    profile = config.get("profile", "DEFAULT")
    host = w.config.host
    if host and not host.startswith("http"):
        host = f"https://{host}"

    print(f"Workspace: {host} (profile: {profile})")
    print(f"Catalog: {config['catalog']}, Schema: {config['schema']}")
    print(f"Genie config: configs/genie_space_config.yaml")

    space_id = config.get("genie_space_id", "")
    existing = _space_exists(w, space_id)

    if existing and not args.update:
        print(f"\n[SKIP] Genie Space already exists: '{existing.get('title')}' (ID: {space_id})")
        print(f"  URL: {host}/genie/rooms/{space_id}")
        print(f"  Use --update to push knowledge store changes.")
        return

    if existing and args.update:
        update_genie_space(w, space_id, config)
        print(f"\n  Genie Space URL: {host}/genie/rooms/{space_id}")
    else:
        new_id = create_genie_space(w, config)
        print(f"\n  Genie Space URL: {host}/genie/rooms/{new_id}")
        print(f"\n  Update your workspace config:")
        print(f"    genie_space_id: \"{new_id}\"")
        print(f"\n  Then propagate:")
        print(f"    uv run python setup_workspace.py generate-configs --config {args.config}")


if __name__ == "__main__":
    main()

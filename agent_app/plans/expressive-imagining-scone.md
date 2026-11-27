# Plan: Convert Unstructured Ingestion Pipeline to Structured Streaming

## Context

The current unstructured data ingestion pipeline (`agent_infra/unstructured_data_preparation/`) uses batch `CREATE TABLE AS SELECT` statements across 3 notebooks to parse SEC PDFs, quality-filter pages, and populate a Vector Search index. The user wants new files dropped into the UC Volume to be automatically processed end-to-end without manual job triggers.

**Approach:** Replace the batch pipeline with a Spark Structured Streaming notebook using Auto Loader (`cloudFiles`) + `foreachBatch`. AI SQL functions (`ai_parse_document`, `ai_query`) require static DataFrames, which `foreachBatch` provides naturally. The Vector Search index will be changed to `CONTINUOUS` for auto-sync.

The existing batch pipeline is preserved for full rebuilds.

---

## Files to Create

### 1. `agent_infra/unstructured_data_preparation/notebooks/03_streaming_pipeline.py`

Single streaming notebook with these sections:

**a) Environment setup** — same Databricks Connect / workspace detection pattern as existing notebooks

**b) Widgets** — `catalog`, `schema`, `document_volume`, `table_prefix`

**c) Config loading** — load `unstructured_data_prep_config.yaml` for LLM endpoints, prompts, VS config

**d) Table pre-creation** — `CREATE TABLE IF NOT EXISTS` with explicit schemas for all 5 tables:
- `{prefix}_raw_files` (path, file_name, ticker, company_name, form_type, year, parsed)
- `{prefix}_parsed_content` (path, file_name, ticker, company_name, form_type, year, page_id, page_content)
- `{prefix}_quality_scored_content` (above + quality_score)
- `{prefix}_quality_filtered_content` (same as scored)
- `{prefix}_gold_content` (chunk_id, path, doc_uri, file_name, ticker, company_name, form_type, year, page_id, page_content) — with `delta.enableChangeDataFeed = true`
  - `doc_uri`: clickable Databricks workspace URL with page anchor, constructed as `concat('{workspace_host}', '/api/2.0/fs/files', path, '#page=', page_id)` (e.g. `https://my-workspace.cloud.databricks.com/api/2.0/fs/files/Volumes/fins_genai/agents/sec_docs/aapl-10k-2023.pdf#page=42`)
  - Workspace host is obtained from `WorkspaceClient().config.host` and passed into the SQL via a variable

**e) Vector Search index** — create with `pipeline_type="CONTINUOUS"` if not exists

**f) Auto Loader stream:**
```python
stream = (spark.readStream
    .format("cloudFiles")
    .option("cloudFiles.format", "binaryFile")
    .option("cloudFiles.schemaLocation", checkpoint_path + "/_schema")
    .option("pathGlobFilter", "*.pdf")
    .load(volume_path))
```

**g) `foreachBatch` function** — single function that processes each micro-batch:
1. Register batch as temp view
2. Parse with `ai_parse_document` → MERGE into `raw_files` (on `path`)
3. Explode to page-level content → MERGE into `parsed_content` (on `path` + `page_id`)
4. Quality score with `ai_query` → MERGE into `quality_scored_content`
5. Filter quality=1 → MERGE into `quality_filtered_content`
6. Add deterministic `chunk_id` via `md5(concat(path, '-', page_id))`, add `doc_uri` as `concat('{workspace_host}/api/2.0/fs/files', path, '#page=', page_id)` for clickable page-level references → MERGE into `gold_content`

Using MERGE (not append) ensures idempotency on retry. Using `md5(path + page_id)` instead of `uuid()` ensures deterministic chunk IDs.

**h) Stream start:**
```python
query = (stream.writeStream
    .foreachBatch(process_batch)
    .option("checkpointLocation", f"{volume_path}/_checkpoints/streaming_pipeline")
    .trigger(processingTime="5 minutes")
    .start())
query.awaitTermination()
```

### 2. `agent_infra/unstructured_data_preparation/resources/streaming_data_prep.job.yml`

New DAB job definition:
- Single task running `03_streaming_pipeline.py`
- Serverless environment with client version `"5"` and `databricks-vectorsearch` dependency
- `max_concurrent_runs: 1`
- No schedule (continuous streaming job)

---

## Files to Modify

### 3. `agent_infra/unstructured_data_preparation/configs/unstructured_data_prep_config.yaml`

Add streaming config section:
```yaml
streaming_config:
  vs_pipeline_type: CONTINUOUS
  checkpoint_sub_path: _checkpoints/streaming_pipeline
```

### 4. `agent_infra/unstructured_data_preparation/databricks.yml`

- No new variables needed (streaming notebook reuses existing `catalog`, `schema`, `document_volume`, `table_prefix`)
- The new job YAML in `resources/` is auto-included via `include: resources/*.yml`

---

### 5. `configs/langgraph_agent_config.yaml`

Update the retriever agent's VS schema to use the new `doc_uri` column instead of `path`:
```yaml
vs_schema:
    doc_uri: doc_uri   # was: path — now points to page-level reference
```

---

## Files NOT Modified (preserved as-is)

- `notebooks/00_parse_chunk_docs.py` — batch pipeline for full rebuilds
- `notebooks/01_page_content_quality_filter.py` — batch pipeline
- `notebooks/02-create-vs-index.py` — batch pipeline (creates TRIGGERED index; streaming notebook creates CONTINUOUS)
- `resources/unstructured_data_prep.job.yml` — batch job
- `run_workflow.sh` — batch deployment script

---

## Key Design Decisions

| Decision | Choice | Why |
|----------|--------|-----|
| Streaming approach | Auto Loader + `foreachBatch` (not DLT/SDP) | AI SQL functions need static DataFrames; `foreachBatch` provides this |
| Notebook count | Single notebook (03) | All steps are sequential within a micro-batch; no benefit to splitting |
| Trigger mode | `processingTime="5 minutes")` continuous | Auto Loader detects files; serverless handles compute; no schedule needed |
| Compute | Serverless, env version 5 | User requirement |
| VS index sync | `CONTINUOUS` | Completes end-to-end automation; auto-syncs via CDF |
| Chunk ID | `md5(path + page_id)` not `uuid()` | Deterministic for idempotent MERGE on retry |
| Write pattern | MERGE (not append) | Prevents duplicates if micro-batch retries |
| Batch pipeline | Keep | Needed for full rebuilds and initial bulk load |

---

## One-Time Migration

Before running the streaming pipeline for the first time:
1. The existing TRIGGERED VS index must be deleted and recreated as CONTINUOUS (cannot change pipeline_type in-place)
2. The streaming notebook handles this: creates CONTINUOUS index if none exists
3. If an existing TRIGGERED index is detected, the notebook will log a warning — user runs batch pipeline with `rebuild_tables=True` first to clean up, or manually deletes the old index

---

## Verification

1. **Deploy:** `databricks bundle deploy --target dev` from `agent_infra/unstructured_data_preparation/`
2. **Run streaming job:** Launch `streaming_data_prep_job` from Databricks workspace
3. **Test:** Drop a new PDF into `/Volumes/fins_genai/agents/sec_docs/`
4. **Verify tables:** Check that all 5 tables have new rows for the dropped file
5. **Verify VS index:** Query the vector search index for content from the new document
6. **Test idempotency:** Restart the streaming job — no duplicate rows should appear

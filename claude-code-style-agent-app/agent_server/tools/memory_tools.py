import json
import os
from datetime import datetime, timezone

MEMORY_BASE = os.environ.get("MEMORY_PATH", ".agent_memory")


def _get_memory_path() -> str:
    if os.environ.get("DATABRICKS_HOST"):
        return "/Volumes/serverless_stable_bf2875_catalog/agents/agent_memory"
    os.makedirs(MEMORY_BASE, exist_ok=True)
    return MEMORY_BASE


def _format_memory(topic: str, content: str) -> str:
    now = datetime.now(timezone.utc).isoformat()
    return f"""---
name: {topic}
description: Auto-saved memory
type: memory
created: {now}
updated: {now}
---

{content}
"""


def _regenerate_index(memory_path: str):
    entries = []
    for f in sorted(os.listdir(memory_path)):
        if f.endswith(".md") and f != "MEMORY.md":
            entries.append(f"- [{f.replace('.md', '')}]({f})")
    index = "# Memory Index\n\n" + "\n".join(entries) + "\n"
    with open(os.path.join(memory_path, "MEMORY.md"), "w") as fh:
        fh.write(index)


async def memory_read(topic: str = None) -> str:
    memory_path = _get_memory_path()
    if topic:
        filepath = os.path.join(memory_path, f"{topic}.md")
        if not os.path.exists(filepath):
            return json.dumps({"status": "not_found", "message": f"No memory found for topic '{topic}'"})
        with open(filepath) as f:
            content = f.read()
        return json.dumps({"status": "ok", "topic": topic, "content": content})
    else:
        index_path = os.path.join(memory_path, "MEMORY.md")
        if not os.path.exists(index_path):
            return json.dumps({"status": "ok", "content": "# Memory Index\n\n(empty)\n"})
        with open(index_path) as f:
            content = f.read()
        return json.dumps({"status": "ok", "content": content})


async def memory_write(topic: str, content: str) -> str:
    memory_path = _get_memory_path()
    filepath = os.path.join(memory_path, f"{topic}.md")
    formatted = _format_memory(topic, content)
    with open(filepath, "w") as f:
        f.write(formatted)
    _regenerate_index(memory_path)
    return json.dumps({"status": "ok", "message": f"Memory '{topic}' saved", "path": filepath})


async def memory_search(query: str) -> str:
    memory_path = _get_memory_path()
    keywords = query.lower().split()
    results = []
    if not os.path.isdir(memory_path):
        return json.dumps({"status": "ok", "matches": []})
    for f in sorted(os.listdir(memory_path)):
        if not f.endswith(".md") or f == "MEMORY.md":
            continue
        filepath = os.path.join(memory_path, f)
        with open(filepath) as fh:
            content = fh.read()
        content_lower = content.lower()
        if any(kw in content_lower for kw in keywords):
            matching_lines = [
                line.strip()
                for line in content.split("\n")
                if any(kw in line.lower() for kw in keywords)
            ]
            results.append({
                "topic": f.replace(".md", ""),
                "matching_lines": matching_lines[:5],
            })
    return json.dumps({"status": "ok", "matches": results})

import asyncio
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import agent_server.tools.memory_tools as mem


@pytest.fixture(autouse=True)
def set_memory_path(tmp_path, monkeypatch):
    monkeypatch.setattr(mem, "MEMORY_BASE", str(tmp_path / "memory"))
    monkeypatch.delenv("DATABRICKS_HOST", raising=False)


def test_memory_write_and_read(tmp_path):
    result = asyncio.run(mem.memory_write("test_topic", "Hello world"))
    data = json.loads(result)
    assert data["status"] == "ok"
    assert "test_topic" in data["message"]

    result = asyncio.run(mem.memory_read("test_topic"))
    data = json.loads(result)
    assert data["status"] == "ok"
    assert "Hello world" in data["content"]
    assert "name: test_topic" in data["content"]


def test_memory_read_nonexistent_topic():
    result = asyncio.run(mem.memory_read("nonexistent"))
    data = json.loads(result)
    assert data["status"] == "not_found"


def test_memory_read_index():
    asyncio.run(mem.memory_write("alpha", "Alpha content"))
    asyncio.run(mem.memory_write("beta", "Beta content"))

    result = asyncio.run(mem.memory_read(None))
    data = json.loads(result)
    assert data["status"] == "ok"
    assert "alpha" in data["content"]
    assert "beta" in data["content"]


def test_memory_search_finds_match():
    asyncio.run(mem.memory_write("apple", "Information about Apple Inc revenue"))
    asyncio.run(mem.memory_write("google", "Information about Google ads"))

    result = asyncio.run(mem.memory_search("revenue"))
    data = json.loads(result)
    assert data["status"] == "ok"
    assert len(data["matches"]) == 1
    assert data["matches"][0]["topic"] == "apple"


def test_memory_search_no_match():
    asyncio.run(mem.memory_write("apple", "Information about Apple Inc"))

    result = asyncio.run(mem.memory_search("zzzznotfound"))
    data = json.loads(result)
    assert data["status"] == "ok"
    assert len(data["matches"]) == 0


def test_memory_index_regeneration():
    memory_path = mem._get_memory_path()

    asyncio.run(mem.memory_write("first", "First entry"))
    asyncio.run(mem.memory_write("second", "Second entry"))

    index_path = os.path.join(memory_path, "MEMORY.md")
    assert os.path.exists(index_path)
    with open(index_path) as f:
        content = f.read()
    assert "first" in content
    assert "second" in content
    assert content.startswith("# Memory Index")

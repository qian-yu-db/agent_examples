import json

import pytest

from agent_server.tools.file_tools import (
    LocalFileBackend,
    read_file,
    write_file,
    list_files,
    _get_backend,
)
import agent_server.tools.file_tools as file_tools_mod


@pytest.fixture(autouse=True)
def use_tmp_backend(tmp_path):
    """Override the module-level backend with a local tmp_path backend."""
    backend = LocalFileBackend(str(tmp_path))
    file_tools_mod._backend = backend
    yield backend
    file_tools_mod._backend = None


class TestPathTraversal:
    def test_path_traversal_blocked(self, tmp_path):
        backend = LocalFileBackend(str(tmp_path))
        with pytest.raises(ValueError, match="Path traversal"):
            backend._resolve("../../etc/passwd")

    def test_path_traversal_blocked_absolute(self, tmp_path):
        backend = LocalFileBackend(str(tmp_path))
        # normpath + join: absolute path that escapes base
        with pytest.raises(ValueError, match="Path traversal"):
            backend._resolve("../../../tmp/evil")


class TestWriteAndReadFile:
    @pytest.mark.asyncio
    async def test_write_and_read_file(self):
        write_result = json.loads(await write_file("test.txt", "hello world"))
        assert write_result["status"] == "ok"
        assert write_result["bytes"] == 11

        read_result = json.loads(await read_file("test.txt"))
        assert read_result["content"] == "hello world"


class TestListFiles:
    @pytest.mark.asyncio
    async def test_list_files(self):
        await write_file("a.txt", "aaa")
        await write_file("b.txt", "bbb")

        result = json.loads(await list_files())
        names = [e["name"] for e in result["entries"]]
        assert "a.txt" in names
        assert "b.txt" in names


class TestReadNonexistent:
    @pytest.mark.asyncio
    async def test_read_nonexistent_file(self):
        result = json.loads(await read_file("does_not_exist.txt"))
        assert "error" in result
        assert "not found" in result["error"].lower()

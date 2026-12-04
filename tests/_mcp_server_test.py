import shutil
from pathlib import Path

import pytest
from mcp import Client
from mcp_types import TextContent

from .conftest import FIXTURE_REPO
from code_rag import PREVIEW_LINES, TransformerEmbedder, create_mcp_server


@pytest.mark.anyio
async def test_lists_tools(
    embedder: TransformerEmbedder,
    db_path: Path,
) -> None:
    server = create_mcp_server(FIXTURE_REPO, embedder, db_path=db_path)
    async with Client(server) as client:
        tools = {t.name for t in (await client.list_tools()).tools}
    assert tools == {
        "search_code",
        "get_code",
        "find_symbol",
        "index_repository",
    }


@pytest.mark.anyio
async def test_search_then_read_the_code(
    embedder: TransformerEmbedder,
    db_path: Path,
) -> None:
    server = create_mcp_server(FIXTURE_REPO, embedder, db_path=db_path)
    async with Client(server) as client:
        found = await _call(client, "search_code", query="hash a password")
        assert found.startswith("1. function hash_password (shop/auth.py:6-")
        code = await _call(
            client,
            "get_code",
            file_path="shop/auth.py",
            start_line=6,
        )
        assert "def hash_password" in code
        missing = await _call(
            client,
            "get_code",
            file_path="shop/auth.py",
            start_line=7,
        )
        assert missing == "Nothing starts at shop/auth.py:7."

        symbols = await _call(client, "find_symbol", name="logout")
        assert symbols.startswith("method SessionManager.logout (shop/auth.py")
        assert await _call(client, "find_symbol", name="out") == (
            "Nothing named 'out'."
        ), "Matched part of a name."

        result = await client.call_tool(
            "search_code",
            {"query": "x", "limit": 0},
        )
        assert result.is_error, "A limit of 0 was accepted."


@pytest.mark.anyio
async def test_index_repository_sees_changed_files(
    tmp_path: Path,
    embedder: TransformerEmbedder,
) -> None:
    repo = tmp_path / "repo"
    shutil.copytree(FIXTURE_REPO, repo)
    server = create_mcp_server(repo, embedder, db_path=tmp_path / "index.db")
    body = "".join(f"    step_{i} = {i}\n" for i in range(PREVIEW_LINES + 5))
    (repo / "report.py").write_text(f"def build_report():\n{body}")
    async with Client(server) as client:
        assert await _call(client, "find_symbol", name="build_report") == (
            "Nothing named 'build_report'."
        )

        summary = await _call(client, "index_repository")
        assert summary.endswith("chunks in 4 files.")
        found = await _call(client, "search_code", query="build report")
        assert "6 more lines, call get_code to see all" in found
        code = await _call(
            client,
            "get_code",
            file_path="report.py",
            start_line=1,
        )
        assert f"step_{PREVIEW_LINES + 4} = " in code, "Code was cut off."


async def _call(client: Client, tool: str, **arguments: object) -> str:
    result = await client.call_tool(tool, arguments)
    assert not result.is_error, result
    [content] = result.content
    assert isinstance(content, TextContent)

    return content.text

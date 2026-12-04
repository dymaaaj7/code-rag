"""MCP server that lets AI agents such as Claude Code search a repository."""

from pathlib import Path
from typing import Annotated

import anyio
from mcp.server.mcpserver import MCPServer
from mcp_types import ToolAnnotations
from pydantic import Field

from ._embedder_base import EmbedderBase
from ._models import Chunk, SearchMode
from ._retriever import Retriever
from ._version import __version__

PREVIEW_LINES = 30
"""Lines of code shown per search result; ``get_code`` returns the rest."""

INSTRUCTIONS = """\
Search over the Python code of one repository.

Use `search_code` with a description of what the code does ("where are
passwords hashed") when you do not know its name, and `find_symbol` when you
do. Results show the first lines of each match; call `get_code` with its file
and start line to read all of it. After editing files, call `index_repository`
so that searches see the changes.
"""
"""Tells the agent which tool to use when."""


def create_mcp_server(  # noqa: C901
    repo_path: Path,
    embedder: EmbedderBase,
    *,
    db_path: Path | None = None,
) -> MCPServer:
    """Create an MCP server that searches ``repo_path``, indexing it first.

    Parameters
    ----------
    repo_path
        Repository root.
    embedder
        Model that embeds the chunks and the queries.
    db_path
        SQLite file of the index, passed to :meth:`Retriever.from_repo`.

    Returns
    -------
    MCPServer
        Server with the tools ``search_code``, ``get_code``, ``find_symbol``
        and ``index_repository``.

    Raises
    ------
    NotADirectoryError
        If ``repo_path`` is not a directory.
    """
    retriever = Retriever.from_repo(repo_path, embedder, db_path=db_path)
    server: MCPServer = MCPServer(
        name="code-rag",
        instructions=INSTRUCTIONS,
        version=__version__,
    )
    read_only = ToolAnnotations(read_only_hint=True, open_world_hint=False)

    @server.tool(annotations=read_only, structured_output=False)
    async def search_code(
        query: str,
        limit: Annotated[int, Field(ge=1, le=50)] = 5,
    ) -> str:
        """Find functions, methods and classes by what they do.

        Parameters
        ----------
        query
            Description of the code you need, or words that appear in it.
        limit
            Maximum number of results.

        Returns
        -------
        str
            The matches, best first, each with its place in the repository and
            the first :data:`PREVIEW_LINES` lines of its code.
        """
        results = await anyio.to_thread.run_sync(
            lambda: retriever.search(
                query,
                limit=limit,
                mode=SearchMode.HYBRID,
            ),
        )
        if not results:
            return "No results."

        blocks = []
        for rank, result in enumerate(results, start=1):
            lines = result.chunk.code.splitlines()
            preview = "\n".join(lines[:PREVIEW_LINES])
            if len(lines) > PREVIEW_LINES:
                preview += (
                    f"\n# ... {len(lines) - PREVIEW_LINES} more lines, "
                    "call get_code to see all"
                )
            blocks.append(
                f"{rank}. {_get_summary(result.chunk)}\n"
                f"```python\n{preview}\n```",
            )

        return "\n\n".join(blocks)

    @server.tool(annotations=read_only, structured_output=False)
    async def get_code(file_path: str, start_line: int) -> str:
        """Get the full code of a function, method or class from the results.

        Parameters
        ----------
        file_path
            Path of the file, as shown in the results.
        start_line
            First line of the code, as shown in the results.

        Returns
        -------
        str
            The code, or a message that nothing starts there.
        """
        for chunk in retriever.chunks:
            if chunk.file_path == file_path and chunk.start_line == start_line:
                return f"{_get_summary(chunk)}\n```python\n{chunk.code}\n```"

        return f"Nothing starts at {file_path}:{start_line}."

    @server.tool(annotations=read_only, structured_output=False)
    async def find_symbol(name: str) -> str:
        """Find functions, methods and classes by name.

        Parameters
        ----------
        name
            Short name ("logout") or qualified name ("SessionManager.logout").

        Returns
        -------
        str
            One line per match with its place in the repository.
        """
        found = [
            _get_summary(c)
            for c in retriever.chunks
            if c.qualified_name == name or c.qualified_name.endswith(f".{name}")
        ]
        if not found:
            return f"Nothing named {name!r}."

        return "\n".join(found)

    @server.tool(
        annotations=ToolAnnotations(
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        ),
        structured_output=False,
    )
    async def index_repository() -> str:
        """Bring the index up to date after files were changed.

        Only the files that changed are parsed and embedded again.

        Returns
        -------
        str
            How many chunks and files the index now holds.
        """
        nonlocal retriever
        retriever = await anyio.to_thread.run_sync(
            lambda: Retriever.from_repo(repo_path, embedder, db_path=db_path),
        )
        files = {c.file_path for c in retriever.chunks}

        return f"Indexed {len(retriever.chunks)} chunks in {len(files)} files."

    return server


def _get_summary(chunk: Chunk) -> str:
    return (
        f"{chunk.kind.value} {chunk.qualified_name} "
        f"({chunk.file_path}:{chunk.start_line}-{chunk.end_line})"
    )

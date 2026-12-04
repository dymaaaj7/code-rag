"""Data models of the package."""

from enum import StrEnum

from pydantic import BaseModel


class ChunkKind(StrEnum):
    """Kind of code chunk extracted from a Python file."""

    FUNCTION = "function"
    """Function outside a class, at module level or nested in a function."""

    METHOD = "method"
    """Function defined directly in a class body."""

    CLASS = "class"
    """Class, including the code of its methods."""


class SearchMode(StrEnum):
    """How chunks are ranked for a query."""

    BM25 = "bm25"
    """Keyword match: shared words, weighted by how rare they are."""

    EMBEDDINGS = "embeddings"
    """Meaning match: cosine similarity of embedding vectors."""

    HYBRID = "hybrid"
    """Both rankings merged with reciprocal rank fusion."""


class Chunk(BaseModel):
    """A function, method or class extracted from a Python file."""

    file_path: str
    """Path of the file, relative to the repository root, using ``/``."""

    kind: ChunkKind
    """Whether the chunk is a function, method or class."""

    qualified_name: str
    """Name including enclosing classes and functions, e.g. ``Cart.total``."""

    docstring: str | None
    """The docstring, without indentation."""

    start_line: int
    """First line of the chunk (1-based, includes decorators)."""

    end_line: int
    """Last line of the chunk (1-based, inclusive)."""

    code: str
    """Full source code of the chunk."""


class SearchResult(BaseModel):
    """A chunk together with its score for the query."""

    chunk: Chunk
    """The matching chunk."""

    score: float
    """BM25 score, cosine similarity or fused score, depending on the mode."""


class RetrievedContext(BaseModel):
    """Search results that fit in a token budget, formatted for an LLM prompt."""

    text: str
    """The selected chunks as Markdown, one fenced code block per chunk."""

    results: list[SearchResult]
    """The selected results, in rank order."""

    tokens: int
    """Estimated number of tokens in ``text``."""

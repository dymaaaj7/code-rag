"""Searching a repository by keywords, meaning, or both."""

import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from ._bm25_index import BM25Index
from ._code_parser import CodeParser
from ._context_packer import pack_context
from ._embedder_base import EmbedderBase, Vectors
from ._models import Chunk, RetrievedContext, SearchMode, SearchResult

HYBRID_CANDIDATES = 50
"""How many results each method contributes before they are fused."""

RRF_K = 60
"""Damping constant of reciprocal rank fusion, as in the original paper."""

EXCLUDED_DIRS = frozenset(
    {"venv", "env", "__pycache__", "build", "dist", "site-packages"},
)
"""Directory names that are never scanned, besides hidden ones."""


class Retriever:
    """Searches the code chunks of a repository by keywords, meaning, or both.

    Everything is kept in memory.
    """

    def __init__(
        self,
        chunks: Sequence[Chunk],
        embedder: EmbedderBase | None = None,
    ) -> None:
        """Initialize the instance, indexing ``chunks``.

        Parameters
        ----------
        chunks
            Chunks to search.
        embedder
            Needed for the ``embeddings`` and ``hybrid`` modes. Wrap it in
            :class:`CachedEmbedder` to avoid embedding the chunks on every run.
        """
        self.chunks = list(chunks)
        """Indexed chunks; document IDs are indices into this list."""

        self._bm25 = BM25Index(
            [
                f"{c.file_path}\n{c.qualified_name}\n{c.docstring or ''}\n{c.code}"
                for c in self.chunks
            ],
        )

        self._embedder = embedder
        self._vectors: Vectors | None = None
        if embedder is not None:
            self._vectors = embedder.embed(
                [
                    f"{c.kind.value} {c.qualified_name}\nfile: {c.file_path}\n"
                    f"{c.docstring or ''}\n{c.code}"
                    for c in self.chunks
                ],
            )

    @classmethod
    def from_repo(
        cls,
        repo_path: str | Path,
        embedder: EmbedderBase | None = None,
    ) -> "Retriever":
        """Index the Python files under ``repo_path``.

        Hidden directories, ``*.egg-info`` directories and :data:`EXCLUDED_DIRS`
        are skipped.

        Parameters
        ----------
        repo_path
            Repository root.
        embedder
            Passed to :meth:`__init__`.

        Returns
        -------
        Retriever
            Instance that searches the repository's chunks.

        Raises
        ------
        NotADirectoryError
            If ``repo_path`` is not a directory.
        """
        root = Path(repo_path).expanduser().resolve()
        if not root.is_dir():
            raise NotADirectoryError(f"Not a directory: {root}")
        parser = CodeParser()
        chunks: list[Chunk] = []
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(
                d
                for d in dirnames
                if d not in EXCLUDED_DIRS
                and not d.startswith(".")
                and not d.endswith(".egg-info")
            )
            for filename in sorted(filenames):
                if not filename.endswith(".py"):
                    continue
                path = Path(dirpath) / filename
                chunks.extend(
                    parser.parse(
                        path.read_bytes(),
                        path.relative_to(root).as_posix(),
                    ),
                )
        return cls(chunks, embedder)

    def search(
        self,
        query: str,
        limit: int = 10,
        *,
        mode: SearchMode = SearchMode.BM25,
    ) -> list[SearchResult]:
        """Find the chunks that best match ``query``.

        Parameters
        ----------
        query
            What to look for; natural language or identifiers.
        limit
            Maximum number of results.
        mode
            Rank by keywords, by meaning, or by both.

        Returns
        -------
        list[SearchResult]
            Matching chunks, best first.

        Raises
        ------
        ValueError
            If ``query`` is empty, or ``mode`` needs an embedder and there is
            none.
        """
        if not query.strip():
            raise ValueError("Query must not be empty")
        k = HYBRID_CANDIDATES if mode == SearchMode.HYBRID else limit

        keyword: list[tuple[int, float]] = []
        if mode != SearchMode.EMBEDDINGS:
            keyword = self._bm25.search(query, k)

        semantic: list[tuple[int, float]] = []
        if mode != SearchMode.BM25:
            if self._embedder is None or self._vectors is None:
                raise ValueError(
                    f"Search mode {mode.value!r} needs an embedder",
                )
            scores = self._vectors @ self._embedder.embed([query])[0]
            semantic = [
                (int(i), float(scores[i]))
                for i in np.argsort(-scores, kind="stable")[:k]
            ]

        if mode == SearchMode.BM25:
            ranked = keyword
        elif mode == SearchMode.EMBEDDINGS:
            ranked = semantic
        else:
            fused: dict[int, float] = {}
            for ranking in (keyword, semantic):
                for rank, (doc_id, _) in enumerate(ranking, start=1):
                    fused[doc_id] = fused.get(doc_id, 0.0) + 1 / (RRF_K + rank)
            ranked = sorted(fused.items(), key=lambda item: (-item[1], item[0]))
        return [
            SearchResult(chunk=self.chunks[doc_id], score=score)
            for doc_id, score in ranked[:limit]
        ]

    def context(
        self,
        query: str,
        token_budget: int = 4000,
        *,
        candidates: int = 20,
        mode: SearchMode = SearchMode.BM25,
    ) -> RetrievedContext:
        """Search for ``query`` and pack the best results into a token budget.

        Parameters
        ----------
        query
            What to look for; natural language or identifiers.
        token_budget
            Maximum estimated number of tokens of code.
        candidates
            Number of search results to choose from.
        mode
            Rank by keywords, by meaning, or by both.

        Returns
        -------
        RetrievedContext
            The selected chunks, ready to put in a prompt.
        """
        return pack_context(
            self.search(query, candidates, mode=mode),
            token_budget,
        )

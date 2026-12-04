"""Searching a repository by keywords, meaning, or both."""

import hashlib
import logging
import math
import os
from pathlib import Path

import numpy as np

from ._bm25_index import BM25Index
from ._code_parser import CodeParser
from ._embedder_base import EmbedderBase, Vectors
from ._models import Chunk, RetrievedContext, SearchMode, SearchResult
from ._sqlite_store import SQLiteStore

logger = logging.getLogger(__name__)

HYBRID_CANDIDATES = 50
"""How many results each method contributes before they are fused."""

RRF_K = 60
"""Damping constant of reciprocal rank fusion, as in the original paper."""

CHARS_PER_TOKEN = 3.0
"""Characters per token assumed when estimating the size of the context."""

EXCLUDED_DIRS = frozenset(
    {"venv", "env", "__pycache__", "build", "dist", "site-packages"},
)
"""Directory names that are never scanned, besides hidden ones."""

DEFAULT_CACHE_DIR = Path.home() / ".cache" / "code-rag"
"""Where :meth:`Retriever.from_repo` keeps the index of each repository."""


class Retriever:
    """Searches the code chunks of a repository by keywords, meaning, or both."""

    def __init__(
        self,
        chunks: list[Chunk],
        embedder: EmbedderBase,
        *,
        vectors: Vectors | None = None,
    ) -> None:
        """Initialize the instance, indexing ``chunks``.

        Parameters
        ----------
        chunks
            Chunks to search.
        embedder
            Model that embeds the queries, and the chunks if ``vectors`` is
            ``None``.
        vectors
            Vectors of ``chunks``, already computed with ``embedder``.
        """
        self.chunks = chunks

        self._bm25 = BM25Index(
            [
                f"{c.file_path}\n{c.qualified_name}\n{c.docstring or ''}\n{c.code}"
                for c in self.chunks
            ],
        )

        self._embedder = embedder
        self._vectors = (
            embedder.embed([_get_embedding_text(c) for c in self.chunks])
            if vectors is None
            else vectors
        )

    @staticmethod
    def from_repo(
        repo_path: str | Path,
        embedder: EmbedderBase,
        *,
        db_path: Path | None = None,
    ) -> "Retriever":
        """Index the Python files under ``repo_path``, reusing the stored index.

        Only the files that changed since the last run are parsed and embedded.
        Hidden directories, ``*.egg-info`` directories and :data:`EXCLUDED_DIRS`
        are skipped.

        Parameters
        ----------
        repo_path
            Repository root.
        embedder
            Model that embeds the chunks and the queries.
        db_path
            SQLite file of the index. If ``None``, a file per repository and
            model in :data:`DEFAULT_CACHE_DIR` is used.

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

        index_hash = hashlib.sha256(
            f"{root}\n{embedder.model_name}".encode(),
        ).hexdigest()[:12]
        index_path = (
            db_path or DEFAULT_CACHE_DIR / f"{root.name}-{index_hash}.db"
        )
        with SQLiteStore(index_path) as store:
            if (
                store.get_meta("repo_root") != str(root)
                or store.get_meta("model") != embedder.model_name
            ):
                store.clear()
                store.set_meta("repo_root", str(root))
                store.set_meta("model", embedder.model_name)
            known = store.get_file_hashes()

            parser = CodeParser()
            seen: set[str] = set()
            changed: dict[str, tuple[str, list[Chunk]]] = {}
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
                    file_path = path.relative_to(root).as_posix()
                    source = path.read_bytes()
                    sha256 = hashlib.sha256(source).hexdigest()
                    seen.add(file_path)
                    if known.get(file_path) != sha256:
                        changed[file_path] = (
                            sha256,
                            parser.parse(source, file_path),
                        )

            new_chunks = [c for _, chunks in changed.values() for c in chunks]
            if new_chunks:
                logger.info("Embedding %d chunks", len(new_chunks))
            vectors = embedder.embed(
                [_get_embedding_text(c) for c in new_chunks],
            )
            start = 0
            for file_path, (sha256, chunks) in changed.items():
                end = start + len(chunks)
                store.replace_file(
                    file_path,
                    sha256,
                    chunks,
                    vectors[start:end],
                )
                start = end
            removed = sorted(set(known) - seen)
            store.remove_files(removed)
            logger.info(
                "Indexed %s: %d changed, %d unchanged, %d removed files",
                root,
                len(changed),
                len(seen) - len(changed),
                len(removed),
            )

            chunks, vectors = store.get_chunks()

        return Retriever(chunks, embedder, vectors=vectors)

    def search(
        self,
        query: str,
        *,
        limit: int = 10,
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
            If ``query`` is empty.
        """
        if not query.strip():
            raise ValueError("Query must not be empty")
        if not self.chunks:
            return []

        if mode == SearchMode.BM25:
            ranked = self._bm25.search(query, limit)
        elif mode == SearchMode.EMBEDDINGS:
            ranked = self._search_vectors(query, limit)
        else:
            fused: dict[int, float] = {}
            for ranking in (
                self._bm25.search(query, HYBRID_CANDIDATES),
                self._search_vectors(query, HYBRID_CANDIDATES),
            ):
                for rank, (doc_id, _) in enumerate(ranking, start=1):
                    fused[doc_id] = fused.get(doc_id, 0.0) + 1 / (RRF_K + rank)
            ranked = sorted(fused.items(), key=lambda item: (-item[1], item[0]))

        return [
            SearchResult(chunk=self.chunks[doc_id], score=score)
            for doc_id, score in ranked[:limit]
        ]

    def get_context(
        self,
        query: str,
        *,
        token_budget: int = 4000,
        candidates: int = 20,
        mode: SearchMode = SearchMode.BM25,
    ) -> RetrievedContext:
        """Search for ``query`` and pack the best results into a token budget.

        Parameters
        ----------
        query
            What to look for; natural language or identifiers.
        token_budget
            Maximum estimated number of tokens in the packed text.
        candidates
            Number of search results to choose from.
        mode
            Rank by keywords, by meaning, or by both.

        Returns
        -------
        RetrievedContext
            The selected chunks, ready to put in a prompt.
        """
        selected: list[SearchResult] = []
        blocks: list[str] = []
        tokens = 0
        for result in self.search(query, limit=candidates, mode=mode):
            chunk = result.chunk
            if any(
                s.chunk.file_path == chunk.file_path
                and s.chunk.start_line <= chunk.end_line
                and chunk.start_line <= s.chunk.end_line
                for s in selected
            ):
                continue
            block = (
                f"### {chunk.file_path}:{chunk.start_line}-{chunk.end_line} "
                f"({chunk.kind.value} {chunk.qualified_name})\n"
                f"```python\n{chunk.code}\n```\n"
            )
            block_tokens = math.ceil(len(block) / CHARS_PER_TOKEN)
            if tokens + block_tokens > token_budget:
                continue
            selected.append(result)
            blocks.append(block)
            tokens += block_tokens

        return RetrievedContext(
            text="\n".join(blocks),
            results=selected,
            tokens=tokens,
        )

    def _search_vectors(
        self,
        query: str,
        limit: int,
    ) -> list[tuple[int, float]]:
        scores = self._vectors @ self._embedder.embed([query])[0]
        return [
            (int(i), float(scores[i]))
            for i in np.argsort(-scores, kind="stable")[:limit]
        ]


def _get_embedding_text(chunk: Chunk) -> str:
    return (
        f"{chunk.kind.value} {chunk.qualified_name}\nfile: {chunk.file_path}\n"
        f"{chunk.docstring or ''}\n{chunk.code}"
    )

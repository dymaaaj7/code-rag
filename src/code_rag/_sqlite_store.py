"""Keeping the chunks of a repository and their vectors in a SQLite file."""

import sqlite3
from pathlib import Path
from types import TracebackType
from typing import Self

import numpy as np

from ._embedder_base import Vectors
from ._models import Chunk, ChunkKind

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS files (
    path   TEXT PRIMARY KEY,
    sha256 TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    id             INTEGER PRIMARY KEY,
    file_path      TEXT NOT NULL REFERENCES files(path) ON DELETE CASCADE,
    kind           TEXT NOT NULL,
    qualified_name TEXT NOT NULL,
    docstring      TEXT,
    start_line     INTEGER NOT NULL,
    end_line       INTEGER NOT NULL,
    code           TEXT NOT NULL,
    vector         BLOB NOT NULL
);
"""
"""Tables of the index: settings it was built with, files, and their chunks."""


class SQLiteStore:
    """Keeps chunks and their vectors in a SQLite file, file by file.

    Each file is stored with the SHA-256 of its content, so a changed file can
    be found and replaced on its own.
    """

    def __init__(self, path: Path) -> None:
        """Initialize the instance, opening the database at ``path``.

        Parameters
        ----------
        path
            Database file; created, with its folder, if it does not exist.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(path)
        self._connection.row_factory = sqlite3.Row
        self._connection.execute("PRAGMA foreign_keys = ON")
        self._connection.executescript(SCHEMA)

    def __enter__(self) -> Self:
        """Enter the ``with`` block.

        Returns
        -------
        Self
            The store itself.
        """
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Close the store."""
        self.close()

    def close(self) -> None:
        """Close the database connection."""
        self._connection.close()

    def get_meta(self, key: str) -> str | None:
        """Get a setting the index was built with.

        Parameters
        ----------
        key
            Name of the setting.

        Returns
        -------
        str | None
            The value, or ``None`` if it is not set.
        """
        row = self._connection.execute(
            "SELECT value FROM meta WHERE key = ?",
            (key,),
        ).fetchone()

        return None if row is None else str(row["value"])

    def set_meta(self, key: str, value: str) -> None:
        """Set a setting the index was built with.

        Parameters
        ----------
        key
            Name of the setting.
        value
            The value.
        """
        with self._connection:
            self._connection.execute(
                "INSERT INTO meta (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, value),
            )

    def get_file_hashes(self) -> dict[str, str]:
        """Get the SHA-256 of every stored file.

        Returns
        -------
        dict[str, str]
            Hash of each file, by its path relative to the repository root.
        """
        rows = self._connection.execute("SELECT path, sha256 FROM files")

        return {row["path"]: row["sha256"] for row in rows}

    def replace_file(
        self,
        file_path: str,
        sha256: str,
        chunks: list[Chunk],
        vectors: Vectors,
    ) -> None:
        """Replace everything stored for ``file_path`` in one transaction.

        Parameters
        ----------
        file_path
            Path of the file, relative to the repository root.
        sha256
            Hash of the file content.
        chunks
            Chunks of the file.
        vectors
            One vector per chunk.
        """
        with self._connection:
            self._connection.execute(
                "DELETE FROM files WHERE path = ?",
                (file_path,),
            )
            self._connection.execute(
                "INSERT INTO files (path, sha256) VALUES (?, ?)",
                (file_path, sha256),
            )
            self._connection.executemany(
                "INSERT INTO chunks (file_path, kind, qualified_name, "
                "docstring, start_line, end_line, code, vector) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        chunk.file_path,
                        chunk.kind.value,
                        chunk.qualified_name,
                        chunk.docstring,
                        chunk.start_line,
                        chunk.end_line,
                        chunk.code,
                        vector.astype(np.float32).tobytes(),
                    )
                    for chunk, vector in zip(chunks, vectors, strict=True)
                ],
            )

    def remove_files(self, file_paths: list[str]) -> None:
        """Remove files and their chunks.

        Parameters
        ----------
        file_paths
            Paths of the files, relative to the repository root.
        """
        with self._connection:
            self._connection.executemany(
                "DELETE FROM files WHERE path = ?",
                [(path,) for path in file_paths],
            )

    def clear(self) -> None:
        """Remove all files and chunks; the settings are kept."""
        with self._connection:
            self._connection.execute("DELETE FROM files")

    def get_chunks(self) -> tuple[list[Chunk], Vectors]:
        """Get all stored chunks and their vectors, in the order they were added.

        Returns
        -------
        tuple[list[Chunk], Vectors]
            The chunks, and one vector per chunk.
        """
        rows = self._connection.execute(
            "SELECT file_path, kind, qualified_name, docstring, start_line, "
            "end_line, code, vector FROM chunks ORDER BY id",
        ).fetchall()
        chunks = [
            Chunk(
                file_path=row["file_path"],
                kind=ChunkKind(row["kind"]),
                qualified_name=row["qualified_name"],
                docstring=row["docstring"],
                start_line=row["start_line"],
                end_line=row["end_line"],
                code=row["code"],
            )
            for row in rows
        ]
        if not rows:
            return chunks, np.zeros((0, 0), dtype=np.float32)

        return chunks, np.stack(
            [np.frombuffer(row["vector"], dtype=np.float32) for row in rows],
        )

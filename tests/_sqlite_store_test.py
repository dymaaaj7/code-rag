from pathlib import Path

import numpy as np

from code_rag import Chunk, ChunkKind, SQLiteStore


def test_chunks_and_vectors_survive_reopening(tmp_path: Path) -> None:
    path = tmp_path / "index.db"
    vectors = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    with SQLiteStore(path) as store:
        store.replace_file(
            "a.py",
            "hash-a",
            [_chunk("a.py", "one"), _chunk("a.py", "two")],
            vectors,
        )
        store.set_meta("model", "some/model")

    with SQLiteStore(path) as store:
        chunks, stored = store.get_chunks()
        assert [c.qualified_name for c in chunks] == ["one", "two"]
        np.testing.assert_array_equal(stored, vectors)
        assert store.get_file_hashes() == {"a.py": "hash-a"}
        assert store.get_meta("model") == "some/model"
        assert store.get_meta("missing") is None


def test_replacing_a_file_drops_its_old_chunks(tmp_path: Path) -> None:
    with SQLiteStore(tmp_path / "index.db") as store:
        store.replace_file("a.py", "v1", [_chunk("a.py", "old")], _vectors(1))
        store.replace_file("b.py", "v1", [_chunk("b.py", "other")], _vectors(1))
        store.replace_file("a.py", "v2", [_chunk("a.py", "new")], _vectors(1))

        chunks, vectors = store.get_chunks()
        assert [c.qualified_name for c in chunks] == ["other", "new"]
        assert len(vectors) == len(chunks)
        assert store.get_file_hashes() == {"a.py": "v2", "b.py": "v1"}


def test_removing_files_removes_their_chunks(tmp_path: Path) -> None:
    with SQLiteStore(tmp_path / "index.db") as store:
        store.replace_file("a.py", "h", [_chunk("a.py", "one")], _vectors(1))
        store.replace_file("b.py", "h", [_chunk("b.py", "two")], _vectors(1))
        store.remove_files(["a.py"])
        assert [c.qualified_name for c in store.get_chunks()[0]] == ["two"]

        store.set_meta("model", "some/model")
        store.clear()
        chunks, vectors = store.get_chunks()
        assert chunks == []
        assert vectors.size == 0, "Expected no vectors."
        assert store.get_meta("model") == "some/model", "Settings were lost."


def _chunk(file_path: str, name: str) -> Chunk:
    return Chunk(
        file_path=file_path,
        kind=ChunkKind.FUNCTION,
        qualified_name=name,
        docstring=None,
        start_line=1,
        end_line=2,
        code=f"def {name}(): pass",
    )


def _vectors(count: int) -> np.ndarray:
    return np.ones((count, 2), dtype=np.float32)

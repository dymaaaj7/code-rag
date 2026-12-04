import logging
import math
import shutil
from pathlib import Path

import pytest

from .conftest import FIXTURE_REPO
from code_rag import (
    CHARS_PER_TOKEN,
    RRF_K,
    Chunk,
    ChunkKind,
    Retriever,
    SearchMode,
    TransformerEmbedder,
)


def test_from_repo_skips_excluded_dirs(
    retriever: Retriever,
) -> None:
    assert {c.file_path for c in retriever.chunks} == {
        "shop/auth.py",
        "shop/cart.py",
        "web/checkout.py",
    }


def test_search_ranks_relevant_chunk_first(retriever: Retriever) -> None:
    [first, *_] = retriever.search("hash a password")
    assert first.chunk.qualified_name == "hash_password"
    assert len(retriever.search("total price cents", limit=2)) == 2  # noqa: PLR2004


def test_search_matches_docstrings_and_split_identifiers(
    retriever: Retriever,
) -> None:
    [first, *_] = retriever.search("payment provider")
    assert first.chunk.qualified_name == "submit_order"
    names = [r.chunk.qualified_name for r in retriever.search("shipping cost")]
    assert names[0] == "ShippingCalculator.cost"


def test_search_rejects_bad_input(retriever: Retriever) -> None:
    with pytest.raises(ValueError, match="empty"):
        retriever.search("   ")


def test_query_without_known_words_returns_nothing(
    retriever: Retriever,
) -> None:
    assert retriever.search("xylophone") == [], "Unknown word matched."


def test_context_packs_the_best_chunks(retriever: Retriever) -> None:
    context = retriever.get_context("verify password hash", token_budget=300)
    assert context.results
    assert context.tokens <= 300, "Context is over budget."  # noqa: PLR2004
    assert "### shop/auth.py:" in context.text


def test_context_formats_chunks_as_markdown(
    embedder: TransformerEmbedder,
) -> None:
    retriever = Retriever([_chunk("load", 3, 5, "def load(): pass")], embedder)
    context = retriever.get_context("load")
    assert context.text == (
        "### app.py:3-5 (function load)\n```python\ndef load(): pass\n```\n"
    )
    assert context.tokens == math.ceil(len(context.text) / CHARS_PER_TOKEN)


def test_context_skips_what_does_not_fit(
    embedder: TransformerEmbedder,
) -> None:
    big = _chunk("big", 1, 10, "cache " * 1000)
    small = _chunk("small", 20, 22, "cache")
    retriever = Retriever([big, small], embedder)
    ranked = [r.chunk.qualified_name for r in retriever.search("cache")]
    assert ranked == ["big", "small"], "Big chunk should rank first."

    context = retriever.get_context("cache", token_budget=200)
    assert [r.chunk.qualified_name for r in context.results] == ["small"]
    assert context.tokens <= 200  # noqa: PLR2004


def test_context_skips_chunks_overlapping_a_selected_one(
    embedder: TransformerEmbedder,
) -> None:
    method = _chunk(
        "Cart.total",
        5,
        8,
        "def total(self): return sum(price)",
        kind=ChunkKind.METHOD,
    )
    cls = _chunk(
        "Cart",
        1,
        20,
        "class Cart:\n    def total(self): return sum(price)\n"
        "    def clear(self): items = []",
        kind=ChunkKind.CLASS,
    )
    helper = _chunk("helper", 30, 31, "def helper(): return price")
    retriever = Retriever([cls, method, helper], embedder)
    ranked = [r.chunk.qualified_name for r in retriever.search("total price")]
    assert ranked == ["Cart.total", "Cart", "helper"], "Unexpected ranking."

    context = retriever.get_context("total price")
    assert [r.chunk.qualified_name for r in context.results] == [
        "Cart.total",
        "helper",
    ]


def test_context_of_empty_repo_is_empty(
    embedder: TransformerEmbedder,
) -> None:
    context = Retriever([], embedder).get_context("anything")
    assert context.text == ""
    assert context.results == []


def test_from_repo_rejects_missing_dir(
    tmp_path: Path,
    embedder: TransformerEmbedder,
) -> None:
    with pytest.raises(NotADirectoryError):
        Retriever.from_repo(tmp_path / "missing", embedder)


def test_empty_repo_finds_nothing(
    tmp_path: Path,
    embedder: TransformerEmbedder,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    empty = Retriever.from_repo(repo, embedder, db_path=tmp_path / "index.db")
    assert empty.search("cart", mode=SearchMode.HYBRID) == []


def test_index_only_processes_changed_files(
    tmp_path: Path,
    embedder: TransformerEmbedder,
    caplog: pytest.LogCaptureFixture,
) -> None:
    repo = tmp_path / "repo"
    shutil.copytree(FIXTURE_REPO, repo)
    db_path = tmp_path / "index.db"
    caplog.set_level(logging.INFO, logger="code_rag")
    Retriever.from_repo(repo, embedder, db_path=db_path)
    assert "3 changed, 0 unchanged, 0 removed" in caplog.text

    caplog.clear()
    Retriever.from_repo(repo, embedder, db_path=db_path)
    assert "0 changed, 3 unchanged, 0 removed" in caplog.text, (
        "Unchanged files were indexed again."
    )

    caplog.clear()
    with (repo / "shop" / "cart.py").open("a") as file:
        file.write("\n\ndef empty_cart():\n    pass\n")
    (repo / "web" / "checkout.py").unlink()
    retriever = Retriever.from_repo(repo, embedder, db_path=db_path)
    assert "1 changed, 1 unchanged, 1 removed" in caplog.text
    names = {c.qualified_name for c in retriever.chunks}
    assert "empty_cart" in names, "Changed file not indexed again."
    assert "format_price" not in names, "Removed file still indexed."
    places = [(c.file_path, c.start_line) for c in retriever.chunks]
    assert len(places) == len(set(places)), "A chunk is stored twice."


def test_index_of_another_repo_starts_over(
    tmp_path: Path,
    embedder: TransformerEmbedder,
) -> None:
    db_path = tmp_path / "index.db"
    Retriever.from_repo(FIXTURE_REPO, embedder, db_path=db_path)
    other = tmp_path / "other"
    other.mkdir()
    (other / "tool.py").write_text("def run():\n    pass\n")
    retriever = Retriever.from_repo(other, embedder, db_path=db_path)
    assert [c.file_path for c in retriever.chunks] == ["tool.py"], (
        "Chunks of the previous repository left in the index."
    )


def test_embeddings_mode(retriever: Retriever) -> None:
    results = retriever.search("hash password", mode=SearchMode.EMBEDDINGS)
    assert results[0].chunk.qualified_name == "hash_password"
    assert all(-1.0 <= r.score <= 1.0 for r in results), "Not cosine scores."


def test_hybrid_fuses_both_rankings(retriever: Retriever) -> None:
    query = "hash password"
    keyword = retriever.search(query, limit=5, mode=SearchMode.BM25)
    semantic = retriever.search(query, limit=5, mode=SearchMode.EMBEDDINGS)
    hybrid = retriever.search(query, limit=5, mode=SearchMode.HYBRID)
    assert keyword[0].chunk == semantic[0].chunk == hybrid[0].chunk, (
        "Top results differ."
    )
    assert hybrid[0].score == pytest.approx(2 / (RRF_K + 1)), "Wrong RRF score."


def _chunk(
    name: str,
    start: int,
    end: int,
    code: str,
    *,
    kind: ChunkKind = ChunkKind.FUNCTION,
) -> Chunk:
    return Chunk(
        file_path="app.py",
        kind=kind,
        qualified_name=name,
        docstring=None,
        start_line=start,
        end_line=end,
        code=code,
    )

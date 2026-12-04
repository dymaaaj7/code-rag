from pathlib import Path

import pytest

from .conftest import FIXTURE_REPO
from code_rag import RRF_K, Retriever, SearchMode, TransformerEmbedder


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
    context = retriever.context("verify password hash", token_budget=300)
    assert context.results
    assert context.tokens <= 300, "Context is over budget."  # noqa: PLR2004
    assert "### shop/auth.py:" in context.text


def test_from_repo_rejects_missing_dir(tmp_path: Path) -> None:
    with pytest.raises(NotADirectoryError):
        Retriever.from_repo(tmp_path / "missing")


def test_empty_repo_finds_nothing(
    tmp_path: Path,
    embedder: TransformerEmbedder,
) -> None:
    empty = Retriever.from_repo(tmp_path, embedder=embedder)
    assert empty.search("cart", mode=SearchMode.HYBRID) == []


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


def test_modes_other_than_bm25_need_an_embedder() -> None:
    bare = Retriever(Retriever.from_repo(FIXTURE_REPO).chunks)
    with pytest.raises(ValueError, match="needs an embedder"):
        bare.search("cart", mode=SearchMode.HYBRID)

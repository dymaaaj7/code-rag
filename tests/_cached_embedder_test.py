from pathlib import Path

import numpy as np

from code_rag import CachedEmbedder, TransformerEmbedder


def test_cache_mixes_cached_and_new_texts(
    embedder: TransformerEmbedder,
    tmp_path: Path,
) -> None:
    cache = CachedEmbedder(embedder, tmp_path / "cache.npz")
    first = cache.embed(["alpha"])
    second = cache.embed(["gamma", "alpha"])

    assert len(second) == len(["gamma", "alpha"]), "Wrong number of vectors."
    np.testing.assert_array_equal(second[1], first[0])


def test_cached_texts_never_reach_the_model(
    embedder: TransformerEmbedder,
    tmp_path: Path,
) -> None:
    path = tmp_path / "cache.npz"
    first = CachedEmbedder(embedder, path).embed(["alpha", "beta"])
    missing_model = TransformerEmbedder("no-such/model")
    second = CachedEmbedder(missing_model, path).embed(["beta", "alpha"])

    np.testing.assert_array_equal(second[0], first[1])
    np.testing.assert_array_equal(second[1], first[0])


def test_cache_with_no_texts(
    embedder: TransformerEmbedder,
    tmp_path: Path,
) -> None:
    vectors = CachedEmbedder(embedder, tmp_path / "cache.npz").embed([])
    assert vectors.size == 0, "Expected no vectors."

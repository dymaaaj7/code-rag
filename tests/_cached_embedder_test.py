from pathlib import Path

import numpy as np

from code_rag import CachedEmbedder, TransformerEmbedder


def test_cache_mixes_cached_and_new_texts(
    embedder: TransformerEmbedder,
    tmp_path: Path,
) -> None:
    cache = CachedEmbedder(embedder, path=tmp_path / "cache.npz")
    first = cache.embed(["alpha"])
    second = cache.embed(["gamma", "alpha"])

    assert len(second) == len(["gamma", "alpha"]), "Wrong number of vectors."
    np.testing.assert_array_equal(second[1], first[0])


def test_cached_texts_never_reach_the_model(
    embedder: TransformerEmbedder,
    tmp_path: Path,
) -> None:
    path = tmp_path / "cache.npz"
    first = CachedEmbedder(embedder, path=path).embed(["alpha", "beta"])
    missing_model = TransformerEmbedder(model_name="no-such/model")
    second = CachedEmbedder(missing_model, path=path).embed(["beta", "alpha"])

    np.testing.assert_array_equal(second[0], first[1])
    np.testing.assert_array_equal(second[1], first[0])


def test_cache_with_no_texts(tmp_path: Path) -> None:
    missing_model = TransformerEmbedder(model_name="no-such/model")
    cache = CachedEmbedder(missing_model, path=tmp_path / "cache.npz")
    vectors = cache.embed([])
    assert vectors.size == 0, "Expected no vectors."


def test_cache_file_is_replaced_whole(
    embedder: TransformerEmbedder,
    tmp_path: Path,
) -> None:
    path = tmp_path / "cache.npz"
    (tmp_path / "cache.npz.tmp").write_bytes(b"left by an interrupted run")
    CachedEmbedder(embedder, path=path).embed(["alpha"])

    assert [p.name for p in tmp_path.iterdir()] == ["cache.npz"], (
        "Temporary file left behind."
    )
    reloaded = CachedEmbedder(
        TransformerEmbedder(model_name="no-such/model"),
        path=path,
    )
    assert len(reloaded.embed(["alpha"])) == 1, "Cache file not readable."

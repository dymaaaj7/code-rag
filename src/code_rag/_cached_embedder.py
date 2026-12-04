"""Keeping embedding vectors in a file, so no text is embedded twice."""

import hashlib
import logging
from pathlib import Path

import numpy as np

from ._embedder_base import EmbedderBase, Vectors

logger = logging.getLogger(__name__)

DEFAULT_CACHE_DIR = Path.home() / ".cache" / "code-rag"
"""Where ``CachedEmbedder`` keeps its vectors, one file per model."""


class CachedEmbedder(EmbedderBase):
    """Wraps an embedder and keeps its vectors in a file between runs.

    Vectors are stored by the SHA-256 of their text, so no text is embedded
    twice.
    """

    def __init__(
        self,
        embedder: EmbedderBase,
        *,
        path: Path | None = None,
    ) -> None:
        """Initialize the instance and load the cache file, if it exists.

        Parameters
        ----------
        embedder
            Embedder for texts that are not cached yet.
        path
            ``.npz`` cache file. If ``None``, a file per model in
            :data:`DEFAULT_CACHE_DIR` is used.
        """
        self._embedder = embedder
        self._path = path or (
            DEFAULT_CACHE_DIR / f"{embedder.model_name.replace('/', '--')}.npz"
        )
        self._vectors: dict[str, Vectors] = {}
        if self._path.exists():
            with np.load(self._path) as data:
                self._vectors = dict(
                    zip(data["keys"].tolist(), data["vectors"], strict=True),
                )

    @property
    def model_name(self) -> str:
        """Get the identifier of the wrapped model."""
        return self._embedder.model_name

    def embed(self, texts: list[str]) -> Vectors:
        """Embed ``texts``, computing only the ones that are not cached.

        Parameters
        ----------
        texts
            Texts to embed.

        Returns
        -------
        Vectors
            One L2-normalized row per text.
        """
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)

        keys = [hashlib.sha256(text.encode()).hexdigest() for text in texts]
        missing = {
            k: t
            for k, t in zip(keys, texts, strict=True)
            if k not in self._vectors
        }
        if missing:
            logger.info(
                "Embedding %d new texts with %s",
                len(missing),
                self.model_name,
            )
            vectors = self._embedder.embed(list(missing.values()))
            self._vectors.update(zip(missing, vectors, strict=True))
            self._save()

        return np.stack([self._vectors[k] for k in keys])

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = self._path.with_name(f"{self._path.name}.tmp")
        with temp_path.open("wb") as file:
            np.savez(
                file,
                keys=np.array(list(self._vectors)),
                vectors=np.stack(list(self._vectors.values())),
            )
        temp_path.replace(self._path)

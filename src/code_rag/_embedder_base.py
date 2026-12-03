"""Interface of the embedders: turning texts into vectors."""

from collections.abc import Sequence
from typing import Protocol

import numpy as np
import numpy.typing as npt

Vectors = npt.NDArray[np.float32]
"""2-D array of shape ``(n, dimension)``, one L2-normalized row per text."""


class Embedder(Protocol):
    """Turns texts into normalized vectors."""

    @property
    def model_name(self) -> str:
        """Get the model identifier; vectors of different models don't mix."""
        ...

    def embed(self, texts: Sequence[str]) -> Vectors:
        """Embed ``texts``.

        Parameters
        ----------
        texts
            Texts to embed.

        Returns
        -------
        Vectors
            One L2-normalized row per text.
        """
        ...

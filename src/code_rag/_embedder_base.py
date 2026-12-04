"""Base class of the embedders: turning texts into vectors."""

from abc import ABC, abstractmethod

import numpy as np
import numpy.typing as npt

Vectors = npt.NDArray[np.float32]
"""2-D array of shape ``(n, dimension)``, one L2-normalized row per text."""


class EmbedderBase(ABC):
    """Base class of embedders, which turn texts into normalized vectors."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Get the model identifier."""
        raise NotImplementedError

    @abstractmethod
    def embed(self, texts: list[str]) -> Vectors:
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
        raise NotImplementedError

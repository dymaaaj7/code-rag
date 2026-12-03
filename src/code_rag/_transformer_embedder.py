"""Semantic search: embedding texts with a Hugging Face transformer model."""

import logging
import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from ._embedder_base import Vectors

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "jinaai/jina-embeddings-v2-base-code"
"""Embedding model trained on pairs of natural language and code."""

MAX_LENGTH = 512
"""Maximum tokens per text; the rest is cut off."""

BATCH_SIZE = 16
"""Texts per forward pass of the model."""


class TransformerEmbedder:
    """Embeds texts with a Hugging Face transformer model and mean pooling.

    The model is loaded on the first call to :meth:`embed`.
    """

    def __init__(self, model_name: str = DEFAULT_MODEL) -> None:
        """Initialize the instance.

        Parameters
        ----------
        model_name
            Hugging Face model identifier.
        """
        self._model_name = model_name
        self._tokenizer: Any = None
        self._model: Any = None

    @property
    def model_name(self) -> str:
        """Get the model identifier."""
        return self._model_name

    def embed(self, texts: Sequence[str]) -> Vectors:
        """Embed ``texts``, averaging the vectors of their tokens.

        Parameters
        ----------
        texts
            Texts to embed.

        Returns
        -------
        Vectors
            One L2-normalized row per text.
        """
        if self._model is None:
            logger.info("Loading %s", self._model_name)
            self._tokenizer = AutoTokenizer.from_pretrained(self._model_name)
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message=".*optimum.*")
                self._model = AutoModel.from_pretrained(
                    self._model_name,
                    trust_remote_code=True,
                )
            self._model.eval()

        batches: list[Vectors] = []
        with torch.inference_mode():
            for start in range(0, len(texts), BATCH_SIZE):
                inputs = self._tokenizer(
                    list(texts[start : start + BATCH_SIZE]),
                    padding=True,
                    truncation=True,
                    max_length=MAX_LENGTH,
                    return_tensors="pt",
                )
                hidden = self._model(**inputs).last_hidden_state
                mask = inputs["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(
                    min=1,
                )
                batches.append(pooled.float().numpy())
        if not batches:
            return np.zeros((0, 0), dtype=np.float32)
        vectors = np.concatenate(batches)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return (vectors / np.maximum(norms, 1e-12)).astype(np.float32)

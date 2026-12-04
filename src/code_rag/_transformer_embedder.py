"""Semantic search: embedding texts with a Hugging Face transformer model."""

import logging
import warnings

import numpy as np
import torch
from torch.nn.functional import normalize
from transformers import (
    AutoModel,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from ._embedder_base import EmbedderBase, Vectors

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "jinaai/jina-embeddings-v2-base-code"
"""Embedding model trained on pairs of natural language and code."""

MAX_LENGTH = 512
"""Maximum tokens per text; the rest is cut off."""

BATCH_SIZE = 16
"""Texts per forward pass of the model."""


class TransformerEmbedder(EmbedderBase):
    """Embeds texts with a Hugging Face transformer model and mean pooling.

    The model is loaded on the first call to :meth:`embed`.
    """

    def __init__(self, *, model_name: str = DEFAULT_MODEL) -> None:
        """Initialize the instance.

        Parameters
        ----------
        model_name
            Hugging Face model identifier.
        """
        self._model_name = model_name
        self._tokenizer: PreTrainedTokenizerBase | None = None
        self._model: PreTrainedModel | None = None

    @property
    def model_name(self) -> str:
        """Get the model identifier."""
        return self._model_name

    def embed(self, texts: list[str]) -> Vectors:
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
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        if self._tokenizer is None or self._model is None:
            self._tokenizer, self._model = self._load()

        batches: list[Vectors] = []
        with torch.inference_mode():
            for start in range(0, len(texts), BATCH_SIZE):
                inputs = self._tokenizer(
                    texts[start : start + BATCH_SIZE],
                    padding=True,
                    truncation=True,
                    max_length=MAX_LENGTH,
                    return_tensors="pt",
                )
                hidden = self._model(**inputs).last_hidden_state
                mask = inputs["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                summed = (hidden * mask).sum(dim=1)
                counts = mask.sum(dim=1).clamp(min=1)
                pooled = normalize(summed / counts, dim=1)
                batches.append(pooled.float().numpy())

        return np.concatenate(batches)

    def _load(self) -> tuple[PreTrainedTokenizerBase, PreTrainedModel]:
        logger.info("Loading %s", self._model_name)
        tokenizer = AutoTokenizer.from_pretrained(self._model_name)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*optimum.*")
            model = AutoModel.from_pretrained(
                self._model_name,
                trust_remote_code=True,
            )
        return tokenizer, model.eval()

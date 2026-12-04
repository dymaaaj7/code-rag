"""Retrieval-augmented generation over a code repository, built from scratch."""

from ._answer import SYSTEM_PROMPT, answer
from ._bm25_index import K1, STOP_WORDS, B, BM25Index, tokenize
from ._cached_embedder import DEFAULT_CACHE_DIR, CachedEmbedder
from ._code_parser import CodeParser
from ._context_packer import CHARS_PER_TOKEN, pack_context
from ._embedder_base import EmbedderBase, Vectors
from ._models import (
    Chunk,
    ChunkKind,
    RetrievedContext,
    SearchMode,
    SearchResult,
)
from ._retriever import EXCLUDED_DIRS, HYBRID_CANDIDATES, RRF_K, Retriever
from ._transformer_embedder import (
    BATCH_SIZE,
    DEFAULT_MODEL,
    MAX_LENGTH,
    TransformerEmbedder,
)
from ._version import __version__

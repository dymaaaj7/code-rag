"""Retrieval-augmented generation over a code repository."""

from ._answer import SYSTEM_PROMPT, generate_answer
from ._bm25_index import K1, STOP_WORDS, B, BM25Index, tokenize
from ._code_parser import CodeParser
from ._embedder_base import EmbedderBase, Vectors
from ._mcp_server import INSTRUCTIONS, PREVIEW_LINES, create_mcp_server
from ._models import (
    Chunk,
    ChunkKind,
    RetrievedContext,
    SearchMode,
    SearchResult,
)
from ._retriever import (
    CHARS_PER_TOKEN,
    DEFAULT_CACHE_DIR,
    EXCLUDED_DIRS,
    HYBRID_CANDIDATES,
    RRF_K,
    Retriever,
)
from ._sqlite_store import SCHEMA, SQLiteStore
from ._transformer_embedder import (
    BATCH_SIZE,
    DEFAULT_MODEL,
    MAX_LENGTH,
    TransformerEmbedder,
)
from ._version import __version__

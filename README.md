# code-rag

Ask questions about a Python repository. Retrieval-augmented generation built
from scratch, without RAG frameworks:

1. **Chunking:** tree-sitter splits the code into functions, methods and classes.
2. **Search:** BM25 (keywords), embeddings (meaning), or both merged with
   reciprocal rank fusion (hybrid).
3. **Context:** the best chunks are packed into a token budget.
4. **Answer:** an LLM answers from those chunks and cites `path:lines`.

## Usage

```bash
python3 -m venv venv && source venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu  # optional: smaller CPU-only torch
pip install -e .

code-rag search path/to/repo "where are session cookies signed"
code-rag context path/to/repo "set a cookie" --budget 4000
code-rag ask path/to/repo "how are sessions stored?"
code-rag serve path/to/repo
```

`serve` indexes the repository once and serves a web API on
`http://localhost:8000` (`POST /api/context`, `POST /api/ask`; interactive docs
at `/docs`). It also serves the web UI at `/`, once the UI is built:

```bash
cd frontend && npm install && npm run build
```

While working on the UI, run `npm run dev` in `frontend/` next to
`code-rag serve`: the page reloads on every change, and its `/api` requests go
to the running server.

The default `hybrid` mode embeds the repository on first use, which takes
minutes on a CPU; the vectors are cached in `~/.cache/code-rag/`. Add
`--mode bm25` for instant keyword search without the embedding model.

`ask` and `serve` work with any OpenAI-compatible API (Kimi, GLM, Ollama, ...):
copy `.env.example` to `.env` in the directory you run `code-rag` from, and
fill it in.

## Evaluation

35 hand-labelled questions on Flask 3.1.0 (`python evals/run_eval.py`):

| Mode | Recall@1 | Recall@10 | MRR@10 | Context hit @4k tokens |
|---|---|---|---|---|
| bm25 | 0.40 | 0.89 | 0.53 | 0.77 |
| embeddings | 0.31 | 0.71 | 0.43 | 0.74 |
| hybrid | **0.69** | **0.89** | **0.75** | **0.97** |

BM25 and embeddings miss different questions, so fusing them helps most.

## Tests

The tests use the real embedding model and the LLM from `.env`:

```bash
pip install -e ".[dev,test]"
pytest
ruff check . && mypy
```

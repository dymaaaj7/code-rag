# code-rag

Ask questions about a Python codebase and get answers that cite the code they
come from.

code-rag is a retrieval-augmented generation (RAG) pipeline I built from
scratch, without RAG frameworks, to learn how a coding agent can quickly find
the code that matters for a task. It runs as a command-line tool or as a small
web app (FastAPI + React), and works with any LLM provider that has an
OpenAI-compatible API.

## How it works

```text
repository ─► chunks ─► BM25 ─────────┐
                  └───► embeddings ───┴─► hybrid ranking ─► context ─► LLM answer
```

1. **Chunking:** tree-sitter splits every `.py` file into functions, methods
   and classes, so each search result is a complete piece of code.
2. **Search**, in one of three modes:
   - `bm25`: keyword match, written from scratch;
   - `embeddings`: meaning match with
     [jina-embeddings-v2-base-code](https://huggingface.co/jinaai/jina-embeddings-v2-base-code);
   - `hybrid` (default): both rankings merged with reciprocal rank fusion.
3. **Context:** the best chunks are packed into a token budget (4000 by
   default), skipping overlapping ones.
4. **Answer:** the LLM answers only from those chunks, cites each claim as
   `path:start-end`, and the answer is streamed as it is written.

## Results

I labelled 35 questions about Flask 3.1.0 with the code that answers them, and
measured how often each mode finds it:

| Mode | Recall@1 | Recall@10 | MRR@10 | Context hit @4k tokens |
| --- | --- | --- | --- | --- |
| bm25 | 0.40 | 0.89 | 0.53 | 0.77 |
| embeddings | 0.31 | 0.71 | 0.43 | 0.74 |
| hybrid | **0.69** | **0.89** | **0.75** | **0.97** |

BM25 and embeddings miss different questions, so combining them helps the
most: with hybrid search, the right code reaches the LLM for 34 of the 35
questions. With 35 questions, one question is 0.03, so differences below about
0.06 are noise.

Run it with `python evals/run_eval.py` (it clones Flask into `evals/repos/`).

## Quick start

Requirements: Python 3.12+, and Node.js 20.19+ for the web UI.

### 1. Install

```bash
python3 -m venv venv && source venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu  # optional: smaller CPU-only torch
pip install -e .
```

### 2. Connect an LLM

Copy `.env.example` to `.env` in the directory you run
`code-rag` from, and fill in the URL, key and model of your provider (Kimi,
GLM, a local Ollama, ...). Only `ask` and `serve` need it.

### 3. Build the web UI

```bash
cd frontend && npm install && npm run build && cd ..
```

### 4. Run

```bash
code-rag serve path/to/repo
```

Open <http://localhost:8000>, ask a question, and click a citation in the
answer to jump to the code it cites.

The first run in `hybrid` or `embeddings` mode embeds the whole repository,
which takes minutes on a CPU for a large one; the vectors are cached in
`~/.cache/code-rag/`, so later runs start fast. Add `--mode bm25` to skip the
embedding model.

## Command line

| Command | What it does |
| --- | --- |
| `code-rag search REPO "query" [-n 10]` | list the best matching chunks with their scores |
| `code-rag context REPO "question" [--budget 4000]` | print the code the LLM would get |
| `code-rag ask REPO "question" [--budget 4000]` | answer the question in the terminal |
| `code-rag serve REPO [--port 8000]` | start the web UI and API |

Every command takes `--mode bm25|embeddings|hybrid` (default `hybrid`).

The API behind the UI has two endpoints, `POST /api/context` and
`POST /api/ask`; interactive docs are at <http://localhost:8000/docs>.

## Project layout

```text
src/code_rag/
  _code_parser.py         tree-sitter chunking
  _bm25_index.py          BM25 from scratch
  _transformer_embedder.py, _cached_embedder.py
                          embedding model and its on-disk cache
  _retriever.py           search modes, hybrid fusion, context packing
  _answer.py              prompt and streamed LLM answer
  _cli.py, _server.py     command line and web API
frontend/                 React + TypeScript UI, built into src/code_rag/ui/
evals/                    evaluation questions and script
tests/                    tests on a small sample repository
```

## Development

```bash
pip install -e ".[dev,test]"
pytest                      # uses the real embedding model and the LLM from .env
ruff check . && mypy
```

To work on the UI, run `npm run dev` in `frontend/` next to `code-rag serve`:
the page reloads on every change, and its `/api` requests go to the running
server.

## Limitations

- Only Python is parsed.
- The index lives in memory and is rebuilt on every start; only the embeddings
  are cached.
- Token counts are estimated from the number of characters, not counted with
  the model's tokenizer.
- The evaluation covers one repository and 35 questions.

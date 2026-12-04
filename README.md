# code-rag

Ask questions about a Python codebase and get answers that cite the code they
come from.

code-rag is a retrieval-augmented generation (RAG) pipeline I built from
scratch, without RAG frameworks, to learn how a coding agent can quickly find
the code that matters for a task. It runs as a command-line tool, a small web
app (FastAPI + React) or an MCP server for AI agents, and works with any LLM
provider that has an OpenAI-compatible API.

## How it works

```text
repository ─► chunks ─► BM25 ─────────┐
                  └───► embeddings ───┴─► hybrid ranking ─► context ─► LLM answer
```

1. **Chunking:** tree-sitter splits every `.py` file into functions, methods
   and classes, so each result is a complete piece of code.
2. **Search:** `bm25` (keyword match, written from scratch), `embeddings`
   (meaning match with
   [jina-embeddings-v2-base-code](https://huggingface.co/jinaai/jina-embeddings-v2-base-code)
   by default) or `hybrid` (default: both merged with reciprocal rank fusion).
3. **Context:** the best chunks are packed into a token budget (4000 by
   default), skipping overlapping ones.
4. **Answer:** the LLM answers only from those chunks, cites each claim as
   `path:start-end`, and streams the answer.

The index is kept in SQLite in `~/.cache/code-rag/`; later runs only parse and
embed the files that changed.

## Results

35 questions about Flask 3.1.0, each labelled with the code that answers it:

| Mode | Recall@1 | Recall@10 | MRR@10 | Context hit @4k tokens |
| --- | --- | --- | --- | --- |
| bm25 | 0.40 | 0.89 | 0.53 | 0.77 |
| embeddings | 0.31 | 0.71 | 0.43 | 0.74 |
| hybrid | **0.69** | **0.89** | **0.75** | **0.97** |

BM25 and embeddings miss different questions, so combining them helps most:
with hybrid search the right code reaches the LLM for 34 of 35 questions. One
question is 0.03, so differences below about 0.06 are noise.

Reproduce with `python evals/run_eval.py` (it clones Flask into `evals/repos/`).

## Quick start

Requires Python 3.12+, and Node.js 20.19+ for the web UI.

```bash
python3 -m venv venv && source venv/bin/activate
pip install -e .
cd frontend && npm install && npm run build && cd ..
cp .env.example .env
code-rag serve path/to/repo
```

Fill in `.env` with the URL, key and model of your LLM provider (Kimi, GLM, a
local Ollama, ...); only `ask` and `serve` need it. Then open
<http://localhost:8000>, ask a question, and click a citation to jump to the
code.

## Command line

| Command | What it does |
| --- | --- |
| `code-rag index REPO` | build the index, or bring it up to date |
| `code-rag search REPO "query" [-n 10]` | list the best matching chunks with their scores |
| `code-rag context REPO "question" [--budget 4000]` | print the code the LLM would get |
| `code-rag ask REPO "question" [--budget 4000]` | answer the question in the terminal |
| `code-rag serve REPO [--port 8000]` | start the web UI and API |
| `code-rag mcp REPO` | serve the search tools to AI agents over MCP |

Every command takes `--mode bm25|embeddings|hybrid` (default `hybrid`) and
`--db PATH` to keep the index elsewhere. `EMBEDDING_MODEL` in `.env` picks
another Hugging Face embedding model. The web API has interactive docs at
<http://localhost:8000/docs>.

## Use it from Claude Code

```bash
code-rag index /path/to/repo
claude mcp add code-rag -- "$(which code-rag)" mcp /path/to/repo
```

The agent gets four tools:

| Tool | What it does |
| --- | --- |
| `search_code` | hybrid search; shows the first 30 lines of each match |
| `get_code` | the full code of a match, by file and start line |
| `find_symbol` | functions, methods and classes by name |
| `index_repository` | bring the index up to date after the agent edits files |

## Limitations

- Only Python is parsed.
- Token counts are estimated from the number of characters, not counted with
  the model's tokenizer.
- The evaluation covers one repository and 35 questions.

## Contributing

See [CONTRIBUTING.md](./CONTRIBUTING.md).

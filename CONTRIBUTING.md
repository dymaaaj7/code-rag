# Contributing instructions

## Setup

Python `3.12` or higher, and Node.js `20.19` or higher for the web UI.

```console
python3 -m venv venv
source venv/bin/activate
pip install -e .[dev,test]
cp .env.example .env
```

Fill in `.env` with the URL, key and model of an OpenAI-compatible LLM provider.

## Checks

```console
pytest
ruff check .
mypy
```

Tests use the real embedding model and the LLM from `.env`, not mocks.

To work on the UI, run `npm run dev` in `frontend/` next to `code-rag serve`:
the page reloads on every change and its `/api` requests go to the running
server. `npm run build` writes the UI into `src/code_rag/ui/`.

## Project layout

```text
src/code_rag/
  _code_parser.py           tree-sitter chunking
  _bm25_index.py            BM25 from scratch
  _transformer_embedder.py  embedding model
  _sqlite_store.py          index on disk, file by file
  _retriever.py             indexing, search modes, hybrid fusion, context packing
  _answer.py                prompt and streamed LLM answer
  _cli.py                   command line
  _server.py                web API
  _mcp_server.py            MCP tools for AI agents
frontend/                   React + TypeScript UI
evals/                      evaluation questions and script
tests/                      tests on a small sample repository
```

## Working on the project

Every change should be atomic and done on its own branch from the latest
`main`. It is merged to `main` through a PR with a single commit, whose message
is one line in imperative mood, lowercase and without a period at the end, for
example `implement index storage`.

## Coding standards

- Follow the configuration in [pyproject.toml](./pyproject.toml); `ruff` and
  `mypy` must pass.
- Type annotations are required.
- Public classes and functions have docstrings in
  [numpy format](https://numpydoc.readthedocs.io/en/latest/format.html);
  class attributes are documented with a docstring under each attribute.
- Code should explain itself: no comments, and no commented-out code.

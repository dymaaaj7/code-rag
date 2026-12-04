"""Command-line interface: ``code-rag COMMAND REPO``."""

import argparse
import logging
import os
import sys
from pathlib import Path

import openai
import uvicorn
from dotenv import find_dotenv, load_dotenv

from ._answer import generate_answer
from ._mcp_server import create_mcp_server
from ._models import SearchMode
from ._retriever import Retriever
from ._server import create_app
from ._transformer_embedder import DEFAULT_MODEL, TransformerEmbedder


def main(argv: list[str] | None = None) -> int:  # noqa: C901, PLR0911
    """Run the command-line interface.

    Parameters
    ----------
    argv
        Command-line arguments. If ``None``, ``sys.argv`` is used.

    Returns
    -------
    int
        Exit code: 0 on success, 1 if nothing was found, 2 on error.
    """
    load_dotenv(find_dotenv(usecwd=True))
    logging.basicConfig(format="%(message)s")
    logging.getLogger("code_rag").setLevel(logging.INFO)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "repo",
        type=Path,
        help="repository root; the first run embeds all of it, later runs "
        "only the files that changed",
    )
    common.add_argument(
        "--mode",
        choices=[m.value for m in SearchMode],
        default=SearchMode.HYBRID.value,
        help="ranking method (default: %(default)s)",
    )
    common.add_argument(
        "--db",
        type=Path,
        metavar="PATH",
        help="index file (default: one per repository and model in "
        "~/.cache/code-rag/)",
    )

    parser = argparse.ArgumentParser(
        prog="code-rag",
        description="Find the code relevant to a question, and answer it.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser(
        "index",
        parents=[common],
        help="index the repository, or bring its index up to date",
    )
    search = sub.add_parser(
        "search",
        parents=[common],
        help="list matching chunks",
    )
    search.add_argument("query", help="what to look for")
    search.add_argument("-n", "--limit", type=int, default=10)
    for name, help_text in [
        ("context", "print the best chunks that fit in a token budget"),
        ("ask", "answer the question with an LLM, using the best chunks"),
    ]:
        command = sub.add_parser(name, parents=[common], help=help_text)
        command.add_argument("query", help="the question to ask")
        command.add_argument(
            "--budget",
            type=int,
            default=4000,
            help="token budget",
        )
    serve = sub.add_parser(
        "serve",
        parents=[common],
        help="serve the web API on localhost",
    )
    serve.add_argument("--port", type=int, default=8000)
    sub.add_parser(
        "mcp",
        parents=[common],
        help="serve the search tools to AI agents over MCP (stdio)",
    )

    args = parser.parse_args(argv)

    if args.command in ("ask", "serve"):
        try:
            client = openai.OpenAI(
                base_url=os.environ["LLM_API_URL"],
                api_key=os.environ["LLM_API_KEY"],
            )
            llm_model = os.environ["LLM_MODEL"]
        except KeyError as exc:
            print(
                f"error: {exc.args[0]} is not set; copy .env.example to .env "
                "and fill it in",
                file=sys.stderr,
            )
            return 2

    mode = SearchMode(args.mode)
    embedder = TransformerEmbedder(
        model_name=os.environ.get("EMBEDDING_MODEL", DEFAULT_MODEL),
    )
    if args.command == "mcp":
        try:
            mcp_server = create_mcp_server(args.repo, embedder, db_path=args.db)
        except NotADirectoryError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

        mcp_server.run("stdio")
        return 0

    try:
        retriever = Retriever.from_repo(args.repo, embedder, db_path=args.db)
        if args.command == "search":
            results = retriever.search(args.query, limit=args.limit, mode=mode)
        elif args.command in ("context", "ask"):
            context = retriever.get_context(
                args.query,
                token_budget=args.budget,
                mode=mode,
            )
            results = context.results
    except (NotADirectoryError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.command == "index":
        print(f"{len(retriever.chunks)} chunks in the index")
        return 0

    if args.command == "serve":
        uvicorn.run(
            create_app(retriever, client, llm_model),
            host="127.0.0.1",
            port=args.port,
        )
        return 0

    if not results:
        print("No results.", file=sys.stderr)
        return 1

    if args.command == "search":
        for result in results:
            chunk = result.chunk
            print(
                f"{result.score:6.3f}  {chunk.file_path}:{chunk.start_line}  "
                f"{chunk.kind.value} {chunk.qualified_name}",
            )
    elif args.command == "context":
        print(
            f"{len(context.results)} chunks, ~{context.tokens} tokens",
            file=sys.stderr,
        )
        print(context.text)
    else:
        print(
            f"{len(context.results)} chunks, ~{context.tokens} tokens",
            file=sys.stderr,
        )
        try:
            for text in generate_answer(args.query, context, client, llm_model):
                print(text, end="", flush=True)
        except openai.APIError as exc:
            print(f"\nerror: LLM request failed: {exc}", file=sys.stderr)
            return 2
        print()

    return 0


if __name__ == "__main__":
    sys.exit(main())

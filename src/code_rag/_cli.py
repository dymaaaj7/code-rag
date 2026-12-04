"""Command-line interface: ``code-rag search|context|ask REPO QUERY``."""

import argparse
import logging
import os
import sys
from collections.abc import Sequence
from pathlib import Path

import openai
from dotenv import load_dotenv

from ._answer import answer
from ._cached_embedder import CachedEmbedder
from ._models import SearchMode
from ._retriever import Retriever
from ._transformer_embedder import TransformerEmbedder


def main(argv: Sequence[str] | None = None) -> int:  # noqa: C901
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
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("repo", type=Path, help="repository root")
    common.add_argument(
        "query",
        help="what to look for, or the question to ask",
    )
    common.add_argument(
        "--mode",
        choices=[m.value for m in SearchMode],
        default=SearchMode.BM25.value,
        help="ranking method (default: %(default)s; the others embed the "
        "repository on first use, which takes minutes on a CPU)",
    )

    parser = argparse.ArgumentParser(
        prog="code-rag",
        description="Find the code relevant to a question, and answer it.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    search = sub.add_parser(
        "search",
        parents=[common],
        help="list matching chunks",
    )
    search.add_argument("-n", "--limit", type=int, default=10)
    for name, help_text in [
        ("context", "print the best chunks that fit in a token budget"),
        ("ask", "answer the question with an LLM, using the best chunks"),
    ]:
        command = sub.add_parser(name, parents=[common], help=help_text)
        command.add_argument(
            "--budget",
            type=int,
            default=4000,
            help="token budget",
        )

    args = parser.parse_args(argv)
    load_dotenv()

    logging.basicConfig(format="%(message)s")
    logging.getLogger("code_rag").setLevel(logging.INFO)
    mode = SearchMode(args.mode)
    if args.command == "ask":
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
    try:
        embedder = (
            None
            if mode == SearchMode.BM25
            else CachedEmbedder(TransformerEmbedder())
        )
        retriever = Retriever.from_repo(args.repo, embedder=embedder)
        if args.command == "search":
            results = retriever.search(args.query, limit=args.limit, mode=mode)
            for result in results:
                chunk = result.chunk
                print(
                    f"{result.score:6.3f}  {chunk.file_path}:{chunk.start_line}  "
                    f"{chunk.kind.value} {chunk.qualified_name}",
                )
            if not results:
                print("No results.", file=sys.stderr)
                return 1
            return 0

        context = retriever.context(
            args.query,
            token_budget=args.budget,
            mode=mode,
        )
        print(
            f"{len(context.results)} chunks, ~{context.tokens} tokens",
            file=sys.stderr,
        )
        if args.command == "context":
            print(context.text)
        else:
            for text in answer(args.query, context, client, llm_model):
                print(text, end="", flush=True)
            print()
    except (NotADirectoryError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except openai.APIError as exc:
        print(f"error: LLM request failed: {exc}", file=sys.stderr)
        return 2
    return 0 if context.results else 1


if __name__ == "__main__":
    sys.exit(main())

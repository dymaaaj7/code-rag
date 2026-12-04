"""Measure how well each search mode finds the right code for a question.

Runs hand-labelled questions against Flask (cloned at a pinned tag) and
reports, for each mode:

* Recall@k: share of questions with a relevant chunk in the top k results.
* MRR@10: mean of 1/rank of the first relevant chunk (0 if not in the top 10).
* Context hit: share of questions whose retrieved context, at the given token
  budget, contains a relevant chunk. This is what an LLM would actually see.

Usage::

    python evals/run_eval.py                  # all modes
    python evals/run_eval.py --modes bm25     # keyword search only
    python evals/run_eval.py --verbose        # also print each question's rank

The first run embeds every chunk; later runs reuse the stored index. Set
``EMBEDDING_MODEL`` to evaluate another embedding model; each model gets its
own index.
"""

import argparse
import json
import os
import subprocess
from pathlib import Path

from code_rag import (
    DEFAULT_MODEL,
    Chunk,
    Retriever,
    SearchMode,
    TransformerEmbedder,
)

HERE = Path(__file__).parent
"""Folder of this script and the labelled questions."""

REPO = HERE / "repos" / "flask"
"""Where Flask is cloned; ignored by git."""

REPO_URL = "https://github.com/pallets/flask.git"
"""Flask repository to clone."""

REPO_TAG = "3.1.0"
"""Flask release the questions were labelled against."""

K_VALUES = (1, 5, 10)
"""Cutoffs for Recall@k; the largest is also the cutoff for MRR."""

BUDGETS = (2000, 4000)
"""Token budgets at which the context hit is measured."""


def main() -> None:
    """Run the evaluation and print the results table."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=[m.value for m in SearchMode],
        default=[m.value for m in SearchMode],
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="per-question ranks",
    )
    args = parser.parse_args()

    if not REPO.exists():
        subprocess.run(  # noqa: S603
            [  # noqa: S607
                "git",
                "clone",
                "--quiet",
                "--depth",
                "1",
                "--branch",
                REPO_TAG,
                REPO_URL,
                str(REPO),
            ],
            check=True,
        )
    questions = json.loads((HERE / "flask_queries.json").read_text())
    modes = [SearchMode(m) for m in args.modes]
    embedder = TransformerEmbedder(
        model_name=os.environ.get("EMBEDDING_MODEL", DEFAULT_MODEL),
    )
    retriever = Retriever.from_repo(REPO, embedder)

    ranks: dict[SearchMode, list[int | None]] = {}
    hits: dict[SearchMode, dict[int, int]] = {}
    for mode in modes:
        ranks[mode] = []
        hits[mode] = dict.fromkeys(BUDGETS, 0)
        for question in questions:
            relevant = set(question["relevant"])
            results = retriever.search(
                question["query"],
                limit=max(K_VALUES),
                mode=mode,
            )
            found = [
                rank
                for rank, result in enumerate(results, start=1)
                if _chunk_id(result.chunk) in relevant
            ]
            ranks[mode].append(found[0] if found else None)
            for budget in BUDGETS:
                context = retriever.get_context(
                    question["query"],
                    token_budget=budget,
                    mode=mode,
                )
                hits[mode][budget] += any(
                    _chunk_id(result.chunk) in relevant
                    for result in context.results
                )

    total = len(questions)
    print(
        f"\nFlask {REPO_TAG}: {len(retriever.chunks)} chunks, "
        f"{total} questions\n",
    )
    recall_cols = " | ".join(f"Recall@{k}" for k in K_VALUES)
    budget_cols = " | ".join(f"Context hit @{b}" for b in BUDGETS)
    print(f"| Mode | {recall_cols} | MRR@10 | {budget_cols} |")
    print("|---" * (2 + len(K_VALUES) + len(BUDGETS)) + "|")
    for mode in modes:
        cells = [
            *(
                sum(rank is not None and rank <= k for rank in ranks[mode])
                / total
                for k in K_VALUES
            ),
            sum(1 / rank for rank in ranks[mode] if rank is not None) / total,
            *(hits[mode][budget] / total for budget in BUDGETS),
        ]
        print(
            f"| {mode.value} | " + " | ".join(f"{c:.2f}" for c in cells) + " |",
        )
    if args.verbose:
        for mode in modes:
            print(f"\n{mode.value}:")
            for question, rank in zip(questions, ranks[mode], strict=True):
                print(f"  {rank or '-':>2}  {question['query']}")


def _chunk_id(chunk: Chunk) -> str:
    return f"{chunk.file_path}::{chunk.qualified_name}"


if __name__ == "__main__":
    main()

"""Measure how well each search mode finds the right code for a question.

Runs hand-labelled questions against Flask (cloned at a pinned tag) and
reports, for each mode:

* Recall@k: share of questions with a relevant chunk in the top k results.
* MRR@10: mean of 1/rank of the first relevant chunk (0 if not in the top 10).
* Context hit: share of questions whose retrieved context, at the given token
  budget, contains a relevant chunk. This is what an LLM would actually see.

Usage::

    python evals/run_eval.py                  # all modes
    python evals/run_eval.py --modes bm25     # skip the embedding model
    python evals/run_eval.py --verbose        # also print each question's rank

The first run with embeddings embeds every chunk, which takes minutes on a
CPU; the vectors are cached for later runs.
"""

import argparse
import json
import subprocess
from pathlib import Path

from code_rag import CachedEmbedder, Retriever, SearchMode, TransformerEmbedder

HERE = Path(__file__).parent
REPO = HERE / "repos" / "flask"
REPO_URL = "https://github.com/pallets/flask.git"
REPO_TAG = "3.1.0"
K_VALUES = (1, 5, 10)
BUDGETS = (2000, 4000)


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
    queries = json.loads((HERE / "flask_queries.json").read_text())
    modes = [SearchMode(m) for m in args.modes]
    embedder = (
        CachedEmbedder(TransformerEmbedder())
        if any(m != SearchMode.BM25 for m in modes)
        else None
    )
    retriever = Retriever.from_repo(REPO, embedder=embedder)

    ranks: dict[SearchMode, list[int | None]] = {}
    hits: dict[SearchMode, dict[int, int]] = {}
    for mode in modes:
        ranks[mode] = []
        hits[mode] = dict.fromkeys(BUDGETS, 0)
        for q in queries:
            relevant = set(q["relevant"])
            results = retriever.search(
                q["query"],
                limit=max(K_VALUES),
                mode=mode,
            )
            ranks[mode].append(
                next(
                    (
                        i
                        for i, r in enumerate(results, 1)
                        if f"{r.chunk.file_path}::{r.chunk.qualified_name}"
                        in relevant
                    ),
                    None,
                ),
            )
            for budget in BUDGETS:
                context = retriever.get_context(
                    q["query"],
                    token_budget=budget,
                    mode=mode,
                )
                hits[mode][budget] += any(
                    f"{r.chunk.file_path}::{r.chunk.qualified_name}" in relevant
                    for r in context.results
                )

    n = len(queries)
    print(
        f"\nFlask {REPO_TAG}: {len(retriever.chunks)} chunks, {n} questions\n",
    )
    recall_cols = " | ".join(f"Recall@{k}" for k in K_VALUES)
    budget_cols = " | ".join(f"Context hit @{b}" for b in BUDGETS)
    print(f"| Mode | {recall_cols} | MRR@10 | {budget_cols} |")
    print("|---" * (2 + len(K_VALUES) + len(BUDGETS)) + "|")
    for mode in modes:
        cells = [
            *(
                sum(r is not None and r <= k for r in ranks[mode]) / n
                for k in K_VALUES
            ),
            sum(1 / r for r in ranks[mode] if r is not None) / n,
            *(hits[mode][b] / n for b in BUDGETS),
        ]
        print(
            f"| {mode.value} | " + " | ".join(f"{c:.2f}" for c in cells) + " |",
        )
    if args.verbose:
        for mode in modes:
            print(f"\n{mode.value}:")
            for q, rank in zip(queries, ranks[mode], strict=True):
                print(f"  {rank or '-':>2}  {q['query']}")


if __name__ == "__main__":
    main()

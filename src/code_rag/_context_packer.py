"""Packing search results into a token budget for an LLM prompt."""

import math
from collections.abc import Sequence

from ._models import RetrievedContext, SearchResult

CHARS_PER_TOKEN = 3.0
"""Characters per token assumed when estimating the size of the context.

Code tokenizes denser than English prose (about 4), so 3 errs on the safe side.
"""


def pack_context(
    results: Sequence[SearchResult],
    token_budget: int,
) -> RetrievedContext:
    """Pack the best results that fit in ``token_budget`` into Markdown.

    A result is skipped if it overlaps an already selected chunk, or does not
    fit in the remaining budget.

    Parameters
    ----------
    results
        Search results, best first.
    token_budget
        Maximum estimated number of tokens in the packed text.

    Returns
    -------
    RetrievedContext
        The selected results and their Markdown text.
    """
    selected: list[SearchResult] = []
    blocks: list[str] = []
    tokens = 0
    for result in results:
        chunk = result.chunk
        if any(
            s.chunk.file_path == chunk.file_path
            and s.chunk.start_line <= chunk.end_line
            and chunk.start_line <= s.chunk.end_line
            for s in selected
        ):
            continue
        block = (
            f"### {chunk.file_path}:{chunk.start_line}-{chunk.end_line} "
            f"({chunk.kind.value} {chunk.qualified_name})\n"
            f"```python\n{chunk.code}\n```\n"
        )
        block_tokens = math.ceil(len(block) / CHARS_PER_TOKEN)
        if tokens + block_tokens > token_budget:
            continue
        selected.append(result)
        blocks.append(block)
        tokens += block_tokens
    return RetrievedContext(
        text="\n".join(blocks),
        results=selected,
        tokens=tokens,
    )

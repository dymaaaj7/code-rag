import math

from code_rag import (
    CHARS_PER_TOKEN,
    Chunk,
    ChunkKind,
    SearchResult,
    pack_context,
)


def _result(
    name: str,
    start: int,
    end: int,
    code_len: int = 30,
) -> SearchResult:
    chunk = Chunk(
        file_path="app.py",
        kind=ChunkKind.FUNCTION,
        qualified_name=name,
        docstring=None,
        start_line=start,
        end_line=end,
        code="x" * code_len,
    )
    return SearchResult(chunk=chunk, score=1.0)


def test_formats_chunks_as_markdown() -> None:
    context = pack_context([_result("load", 3, 5, code_len=4)], 1000)
    assert context.text == (
        "### app.py:3-5 (function load)\n```python\nxxxx\n```\n"
    )
    assert context.tokens == math.ceil(len(context.text) / CHARS_PER_TOKEN)


def test_stays_within_budget_and_skips_what_does_not_fit() -> None:
    big = _result("big", 1, 10, code_len=3000)
    small = _result("small", 20, 22)
    context = pack_context([big, small], token_budget=200)
    assert [r.chunk.qualified_name for r in context.results] == ["small"]
    assert context.tokens <= 200  # noqa: PLR2004


def test_skips_chunks_overlapping_a_selected_one() -> None:
    method = _result("Cart.total", 5, 8)
    cls = _result("Cart", 1, 20)
    other = _result("helper", 30, 31)
    context = pack_context([method, cls, other], 1000)
    assert [r.chunk.qualified_name for r in context.results] == [
        "Cart.total",
        "helper",
    ]


def test_nothing_to_pack() -> None:
    context = pack_context([], 1000)
    assert context.text == ""
    assert context.results == []

from code_rag import Chunk, ChunkKind, CodeParser

PYTHON = b'''\
import functools


def top(a: int, b: "dict[str, int]" = {}) -> list[str]:
    """Do the thing.

    More detail here.
    """
    return []


@functools.lru_cache(maxsize=None)
@staticmethod
def cached(
    x,
    *args,
    **kwargs,
):
    return x


class Child(Base, metaclass=type):
    """A child class."""

    def method(self) -> "Child":
        def inner():
            pass
        return self

    @property
    def value(self):
        # comment before the "docstring"
        x = """not a docstring"""
        return x

    class Nested:
        def deep(self):
            pass


if True:
    def conditional():
        pass

x = lambda: 1
'''


def _parse(source: bytes) -> dict[str, Chunk]:
    chunks = CodeParser().parse(source, "pkg/mod.py")
    return {c.qualified_name: c for c in chunks}


def test_python_chunks_and_kinds() -> None:
    chunks = _parse(PYTHON)
    assert {name: c.kind for name, c in chunks.items()} == {
        "top": ChunkKind.FUNCTION,
        "cached": ChunkKind.FUNCTION,
        "Child": ChunkKind.CLASS,
        "Child.method": ChunkKind.METHOD,
        "Child.method.inner": ChunkKind.FUNCTION,
        "Child.value": ChunkKind.METHOD,
        "Child.Nested": ChunkKind.CLASS,
        "Child.Nested.deep": ChunkKind.METHOD,
        "conditional": ChunkKind.FUNCTION,
    }


def test_python_docstrings() -> None:
    chunks = _parse(PYTHON)
    assert chunks["top"].docstring == "Do the thing.\n\nMore detail here."
    assert chunks["Child"].docstring == "A child class."
    assert chunks["Child.value"].docstring is None, (
        "Late string taken as docstring."
    )


def test_python_lines_include_decorators() -> None:
    chunks = _parse(PYTHON)
    assert (chunks["top"].start_line, chunks["top"].end_line) == (4, 9)
    assert chunks["cached"].start_line == 12, (  # noqa: PLR2004
        "Decorator not included."
    )
    assert chunks["cached"].code.startswith("@functools.lru_cache")


def test_chunks_are_ordered_by_line() -> None:
    chunks = CodeParser().parse(PYTHON, "a.py")
    lines = [c.start_line for c in chunks]
    assert lines == sorted(lines), "Chunks not ordered by line."


def test_tolerates_syntax_errors() -> None:
    source = b"def ok():\n    pass\n\ndef broken(:\n    pass\n"
    names = [c.qualified_name for c in CodeParser().parse(source, "x.py")]
    assert "ok" in names, "Valid code lost after a syntax error."


def test_deeply_nested_code_does_not_hit_recursion_limit() -> None:
    source = (
        b"x = " + b"(" * 3000 + b"1" + b")" * 3000 + b"\ndef after(): pass\n"
    )
    chunks = CodeParser().parse(source, "deep.py")
    assert [c.qualified_name for c in chunks] == ["after"]


def test_empty_file() -> None:
    assert CodeParser().parse(b"", "empty.py") == []

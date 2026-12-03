"""Splitting Python files into functions, methods and classes."""

import inspect

import tree_sitter_python
from tree_sitter import Language, Node, Parser

from ._models import Chunk, ChunkKind


class CodeParser:
    """Splits Python files into functions, methods and classes.

    Nested definitions become separate chunks, with the enclosing names in
    ``qualified_name``. A file with a syntax error still returns the
    definitions that parse.
    """

    def __init__(self) -> None:
        """Initialize the instance."""
        self._parser = Parser(Language(tree_sitter_python.language()))

    def parse(self, source: bytes, file_path: str) -> list[Chunk]:
        """Split ``source`` into chunks.

        Parameters
        ----------
        source
            Content of a Python file.
        file_path
            Path of the file, stored in the chunks.

        Returns
        -------
        list[Chunk]
            Chunks, ordered by start line.
        """
        tree = self._parser.parse(source)
        chunks: list[Chunk] = []

        stack: list[tuple[Node, list[str], ChunkKind | None]] = [
            (child, [], None)
            for child in reversed(tree.root_node.named_children)
        ]
        while stack:
            node, scope, parent_kind = stack.pop()

            definition = node
            if node.type == "decorated_definition":
                definition = node.child_by_field_name("definition") or node
            name_node = definition.child_by_field_name("name")
            kind = None
            if definition.type == "class_definition":
                kind = ChunkKind.CLASS
            elif definition.type == "function_definition":
                kind = (
                    ChunkKind.METHOD
                    if parent_kind == ChunkKind.CLASS
                    else ChunkKind.FUNCTION
                )
            if kind is None or name_node is None:
                stack.extend(
                    (child, scope, parent_kind)
                    for child in reversed(node.named_children)
                )
                continue

            name = _text(name_node)
            body = definition.child_by_field_name("body")

            statements = (
                [c for c in body.named_children if c.type != "comment"]
                if body is not None
                else []
            )
            first = statements[0] if statements else None
            docstring = None
            if (
                first is not None
                and first.type == "expression_statement"
                and first.named_children
                and first.named_children[0].type == "string"
            ):
                parts = first.named_children[0].named_children
                docstring = inspect.cleandoc(
                    "".join(
                        _text(p) for p in parts if p.type == "string_content"
                    ),
                )

            chunks.append(
                Chunk(
                    file_path=file_path,
                    kind=kind,
                    qualified_name=".".join([*scope, name]),
                    docstring=docstring or None,
                    start_line=node.start_point.row + 1,
                    end_line=node.end_point.row + 1,
                    code=source[node.start_byte : node.end_byte].decode(
                        "utf-8",
                        errors="replace",
                    ),
                ),
            )
            if body is not None:
                stack.append((body, [*scope, name], kind))
        chunks.sort(key=lambda c: c.start_line)
        return chunks


def _text(node: Node) -> str:
    if node.text is None:
        return ""
    return node.text.decode("utf-8", errors="replace")

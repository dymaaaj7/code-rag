from pathlib import Path

import pytest

from .conftest import FIXTURE_REPO
from code_rag._cli import main

BM25 = ["--mode", "bm25"]
"""Keyword search, so a query needs no embedding model once indexed."""


def test_search(capsys: pytest.CaptureFixture[str], db_path: Path) -> None:
    code = main(
        [
            "search",
            str(FIXTURE_REPO),
            "hash password",
            "-n",
            "1",
            *BM25,
            "--db",
            str(db_path),
        ],
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "shop/auth.py:6  function hash_password" in out


def test_context(capsys: pytest.CaptureFixture[str], db_path: Path) -> None:
    code = main(
        [
            "context",
            str(FIXTURE_REPO),
            "format price",
            "--budget",
            "200",
            *BM25,
            "--db",
            str(db_path),
        ],
    )
    assert code == 0
    captured = capsys.readouterr()
    assert "def format_price(cents: int) -> str" in captured.out
    assert "tokens" in captured.err


def test_no_results_exits_with_1(
    capsys: pytest.CaptureFixture[str],
    db_path: Path,
) -> None:
    code = main(
        ["search", str(FIXTURE_REPO), "xylophone", *BM25, "--db", str(db_path)],
    )
    assert code == 1
    assert "No results." in capsys.readouterr().err


def test_bad_repo_exits_with_2(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["search", "/does/not/exist", "cart", *BM25]) == 2  # noqa: PLR2004
    assert "Not a directory" in capsys.readouterr().err


def test_ask_without_results_skips_the_llm(
    capsys: pytest.CaptureFixture[str],
    db_path: Path,
) -> None:
    code = main(
        ["ask", str(FIXTURE_REPO), "xylophone", *BM25, "--db", str(db_path)],
    )
    assert code == 1
    captured = capsys.readouterr()
    assert "No results." in captured.err
    assert captured.out == "", "LLM was asked without any code."


def test_ask_answers_with_citations(
    capsys: pytest.CaptureFixture[str],
    db_path: Path,
) -> None:
    question = "How are passwords stored?"
    code = main(
        ["ask", str(FIXTURE_REPO), question, *BM25, "--db", str(db_path)],
    )
    assert code == 0
    assert "shop/auth.py" in capsys.readouterr().out, "Answer cites no code."


def test_index(capsys: pytest.CaptureFixture[str], db_path: Path) -> None:
    assert main(["index", str(FIXTURE_REPO), "--db", str(db_path)]) == 0
    assert capsys.readouterr().out.endswith("chunks in the index\n")

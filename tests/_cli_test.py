import pytest

from .conftest import FIXTURE_REPO
from code_rag._cli import main


def test_search(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["search", str(FIXTURE_REPO), "hash password", "-n", "1"]) == 0
    out = capsys.readouterr().out
    assert "shop/auth.py:6  function hash_password" in out


def test_context(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(
        ["context", str(FIXTURE_REPO), "format price", "--budget", "200"],
    )
    assert code == 0
    captured = capsys.readouterr()
    assert "def format_price(cents: int) -> str" in captured.out
    assert "tokens" in captured.err


def test_no_results_exits_with_1(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["search", str(FIXTURE_REPO), "xylophone"]) == 1
    assert "No results." in capsys.readouterr().err


def test_bad_repo_exits_with_2(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["search", "/does/not/exist", "cart"]) == 2  # noqa: PLR2004
    assert "Not a directory" in capsys.readouterr().err

from http import HTTPStatus

import pytest
from fastapi.testclient import TestClient
from openai import OpenAI

from code_rag import Retriever
from code_rag._server import create_app


@pytest.fixture(scope="module")
def api(
    retriever: Retriever,
    llm_client: OpenAI,
    llm_model: str,
) -> TestClient:
    """Get a client for the web API over the sample repository."""
    return TestClient(create_app(retriever, llm_client, llm_model))


def test_context_returns_the_best_chunks(api: TestClient) -> None:
    response = api.post(
        "/api/context",
        json={"question": "hash a password", "mode": "bm25"},
    )
    assert response.status_code == HTTPStatus.OK
    [first, *_] = response.json()["results"]
    assert first["chunk"]["qualified_name"] == "hash_password"


def test_empty_question_is_rejected(api: TestClient) -> None:
    response = api.post("/api/context", json={"question": "   "})
    assert response.status_code == HTTPStatus.BAD_REQUEST
    assert "empty" in response.json()["detail"]


def test_ask_without_results_skips_the_llm(api: TestClient) -> None:
    response = api.post(
        "/api/ask",
        json={"question": "xylophone", "mode": "bm25"},
    )
    assert response.status_code == HTTPStatus.NOT_FOUND


def test_ask_streams_an_answer_with_citations(api: TestClient) -> None:
    with api.stream(
        "POST",
        "/api/ask",
        json={"question": "How are passwords stored?"},
    ) as response:
        parts = list(response.iter_text())

    assert response.status_code == HTTPStatus.OK
    assert len(parts) > 1, "Answer was not streamed."
    assert "shop/auth.py" in "".join(parts), "Answer cites no code."

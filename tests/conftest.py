"""Shared test fixtures."""

import os
from pathlib import Path

import pytest
from dotenv import load_dotenv
from openai import OpenAI

from code_rag import Retriever, TransformerEmbedder

FIXTURE_REPO = Path(__file__).parent / "fixtures" / "sample_repo"


def pytest_configure(config: pytest.Config) -> None:  # noqa: ARG001
    """Load the LLM settings from ``.env``."""
    load_dotenv()


@pytest.fixture(scope="session")
def embedder() -> TransformerEmbedder:
    """Get the embedding model, loaded once for all tests."""
    return TransformerEmbedder()


@pytest.fixture(scope="session")
def retriever(embedder: TransformerEmbedder) -> Retriever:
    """Index the sample repository with BM25 and the embedding model."""
    return Retriever.from_repo(FIXTURE_REPO, embedder=embedder)


@pytest.fixture(scope="session")
def llm_client() -> OpenAI:
    """Get a client for the LLM configured in ``.env``."""
    return OpenAI(
        base_url=os.environ["LLM_API_URL"],
        api_key=os.environ["LLM_API_KEY"],
    )


@pytest.fixture(scope="session")
def llm_model() -> str:
    """Get the name of the LLM configured in ``.env``."""
    return os.environ["LLM_MODEL"]

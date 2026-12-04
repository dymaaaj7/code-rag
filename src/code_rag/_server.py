"""Web API: the search and the answers over HTTP, for the browser UI."""

from http import HTTPStatus
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from openai import OpenAI
from pydantic import BaseModel

from ._answer import generate_answer
from ._models import RetrievedContext, SearchMode
from ._retriever import Retriever

UI_DIR = Path(__file__).parent / "ui"
"""Web UI built by ``npm run build`` in ``frontend/``, served at ``/``."""


class QuestionRequest(BaseModel):
    """A question sent by the UI."""

    question: str
    """What to look for, or the question to ask."""

    mode: SearchMode = SearchMode.HYBRID
    """How chunks are ranked."""

    token_budget: int = 4000
    """Maximum estimated number of tokens of code given to the LLM."""


def create_app(retriever: Retriever, client: OpenAI, model: str) -> FastAPI:
    """Create the web API over an indexed repository.

    Parameters
    ----------
    retriever
        Retriever over the repository, built once at startup.
    client
        Client pointed at any provider with an OpenAI-compatible chat API.
    model
        Model name, as the provider calls it.

    Returns
    -------
    FastAPI
        Application with the ``/api/context`` and ``/api/ask`` endpoints,
        and the web UI at ``/`` if it is built.
    """
    app = FastAPI(title="code-rag")

    @app.post("/api/context")
    def get_context(request: QuestionRequest) -> RetrievedContext:
        """Get the code chunks the LLM would get for the question.

        Parameters
        ----------
        request
            The question and how to search for it.

        Returns
        -------
        RetrievedContext
            The chunks and the text made from them.

        Raises
        ------
        HTTPException
            If the question is empty (400).
        """
        try:
            return retriever.get_context(
                request.question,
                token_budget=request.token_budget,
                mode=request.mode,
            )
        except ValueError as exc:
            raise HTTPException(HTTPStatus.BAD_REQUEST, str(exc)) from exc

    @app.post("/api/ask")
    def ask(request: QuestionRequest) -> StreamingResponse:
        """Answer the question with the LLM, streamed as it is generated.

        Parameters
        ----------
        request
            The question and how to search for it.

        Returns
        -------
        StreamingResponse
            The answer as plain text, sent as the LLM writes it.

        Raises
        ------
        HTTPException
            If the question is empty (400) or no code matches it (404).
        """
        context = get_context(request)
        if not context.results:
            raise HTTPException(HTTPStatus.NOT_FOUND, "No results.")

        return StreamingResponse(
            generate_answer(request.question, context, client, model),
            media_type="text/plain",
        )

    if UI_DIR.is_dir():
        app.mount("/", StaticFiles(directory=UI_DIR, html=True), name="ui")

    return app

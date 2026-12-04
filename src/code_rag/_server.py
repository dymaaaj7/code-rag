"""Web API: the search and the answers over HTTP, for the browser UI."""

from http import HTTPStatus

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from openai import OpenAI
from pydantic import BaseModel

from ._answer import generate_answer
from ._models import RetrievedContext, SearchMode
from ._retriever import Retriever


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
        Application with the ``/api/context`` and ``/api/ask`` endpoints.
    """
    app = FastAPI(title="code-rag")

    @app.post("/api/context")
    def get_context(request: QuestionRequest) -> RetrievedContext:
        """Get the code chunks the LLM would get for the question."""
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
        """Answer the question with the LLM, streamed as it is generated."""
        context = get_context(request)
        if not context.results:
            raise HTTPException(HTTPStatus.NOT_FOUND, "No results.")

        return StreamingResponse(
            generate_answer(request.question, context, client, model),
            media_type="text/plain",
        )

    return app

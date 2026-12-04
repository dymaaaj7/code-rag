"""Generation step: answer a question with an LLM from retrieved code."""

from collections.abc import Iterator

from openai import OpenAI

from ._models import RetrievedContext

SYSTEM_PROMPT = """\
You answer questions about a code repository. With each question you get the \
code chunks a search engine found most relevant to it, each with its file \
path and line range.

Answer only from these chunks. After each claim, cite the chunk it comes from \
as path:start-end. If the chunks do not contain the answer, say so and say \
what you would look for, instead of guessing."""
"""Instructions for the LLM: answer only from the given code, and cite it."""


def generate_answer(
    question: str,
    context: RetrievedContext,
    client: OpenAI,
    model: str,
) -> Iterator[str]:
    """Answer ``question`` with an LLM, using the code in ``context``.

    Parameters
    ----------
    question
        The user's question.
    context
        Code chunks from :meth:`Retriever.get_context`.
    client
        Client pointed at any provider with an OpenAI-compatible chat API.
    model
        Model name, as the provider calls it.

    Yields
    ------
    str
        Parts of the answer, as the LLM streams them.
    """
    stream = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"<code>\n{context.text}\n</code>\n\nQuestion: {question}"
                ),
            },
        ],
        stream=True,
    )
    for event in stream:
        if event.choices and event.choices[0].delta.content:
            yield event.choices[0].delta.content

from openai import OpenAI

from code_rag import Retriever, generate_answer


def test_answer_streams_and_cites_the_code(
    retriever: Retriever,
    llm_client: OpenAI,
    llm_model: str,
) -> None:
    question = "How are passwords stored?"
    context = retriever.get_context(question, token_budget=1000)
    parts = list(generate_answer(question, context, llm_client, llm_model))

    assert len(parts) > 1, "Answer was not streamed."
    assert "shop/auth.py" in "".join(parts), "Answer does not cite the code."

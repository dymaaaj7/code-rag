import numpy as np

from code_rag import TransformerEmbedder


def test_model_ranks_meaning_over_words(embedder: TransformerEmbedder) -> None:
    texts = [
        "def hash_password(pw): return pbkdf2_hmac('sha256', pw, salt, 100000)",
        "def render_page(template): return jinja.render(template)",
        "short",
    ]
    docs = embedder.embed(texts)
    query = embedder.embed(["securely store user credentials"])[0]

    np.testing.assert_allclose(np.linalg.norm(docs, axis=1), 1.0, rtol=1e-5)
    assert int(np.argmax(docs @ query)) == 0, (
        "Password hashing not ranked first."
    )


def test_model_ignores_padding(embedder: TransformerEmbedder) -> None:
    alone = embedder.embed(["def add(a, b): return a + b"])[0]
    padded = embedder.embed(["def add(a, b): return a + b", "x = 1\n" * 200])[0]
    np.testing.assert_allclose(alone, padded, atol=1e-4)


def test_no_texts_need_no_model() -> None:
    vectors = TransformerEmbedder(model_name="no-such/model").embed([])
    assert vectors.size == 0, "Expected no vectors."

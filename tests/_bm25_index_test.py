from code_rag import BM25Index, tokenize


def test_tokenize_splits_identifiers() -> None:
    assert tokenize("getUserName") == ["get", "user", "name"]
    assert tokenize("get_user_name") == ["get", "user", "name"]
    assert tokenize("HTTPServerError") == ["http", "server", "error"]
    assert tokenize("parse sha256 JSON") == ["parse", "sha", "256", "json"]


def test_tokenize_drops_stop_words_and_single_letters() -> None:
    assert tokenize("how is the self.x returned") == ["returned"]


def test_rare_terms_weigh_more_than_common_ones() -> None:
    index = BM25Index(["get session", "get user", "get config", "get token"])
    [(best, _), *_] = index.search("get session", 4)
    assert best == 0, "The rare term did not decide the ranking."


def test_term_frequency_saturates() -> None:
    once = BM25Index(["cache", "other"]).search("cache", 1)[0][1]
    many = BM25Index([" ".join(["cache"] * 50), "other"]).search("cache", 1)
    assert once < many[0][1] < 3 * once, "Term frequency does not saturate."


def test_longer_documents_are_penalised() -> None:
    index = BM25Index(["token" + " filler" * 40, "token filler"])
    [(best, _), _] = index.search("token", 2)
    assert best == 1, "The long document was not penalised."


def test_only_documents_sharing_a_term_are_returned() -> None:
    index = BM25Index(["alpha", "beta", "alpha beta"])
    assert [doc for doc, _ in index.search("alpha", 10)] == [0, 2]
    assert index.search("missing", 10) == [], "Unknown term matched."
    assert index.search("", 10) == []


def test_ties_are_broken_by_document_order() -> None:
    index = BM25Index(["same"] * 5)
    ranked = [doc for doc, _ in index.search("same", 3)]
    assert ranked == [0, 1, 2], "Ties not broken by document order."


def test_empty_index() -> None:
    assert BM25Index([]).search("anything", 5) == []

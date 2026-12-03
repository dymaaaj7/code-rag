"""Keyword search: tokenizer and BM25 index."""

import heapq
import math
import re
from collections import Counter
from collections.abc import Sequence

STOP_WORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "do", "does", "for",
        "from", "how", "i", "in", "is", "it", "of", "on", "or", "that", "the",
        "to", "what", "when", "where", "which", "with", "this", "new",
        "function",
        "def", "self", "cls", "return", "if", "else", "none", "true", "false",
    },
)  # fmt: skip
"""Tokens that are dropped; they occur everywhere and carry no meaning."""

K1 = 1.2
"""How fast repeated occurrences of a term stop adding to the score."""

B = 0.5
"""How much long documents are penalized, from 0 (not at all) to 1 (fully).

Lower than the usual 0.75, because the relevant chunk is often a long class.
"""

_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9]*")
_CAMEL_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")


def tokenize(text: str) -> list[str]:
    """Split text or code into lowercase search terms.

    Identifiers are split on ``snake_case`` and ``CamelCase``. Stop words and
    single letters are dropped.

    Parameters
    ----------
    text
        Text or code to split.

    Returns
    -------
    list[str]
        Search terms, in order of appearance.
    """
    return [
        part
        for word in _WORD_RE.findall(text)
        for part in (p.lower() for p in _CAMEL_RE.findall(word))
        if len(part) > 1 and part not in STOP_WORDS
    ]


class BM25Index:
    """Okapi BM25 ranking of texts, using an inverted index."""

    def __init__(self, texts: Sequence[str]) -> None:
        """Initialize the instance.

        Parameters
        ----------
        texts
            Texts to index, each split into terms with :func:`tokenize`.
        """
        documents = [tokenize(text) for text in texts]
        self._doc_lengths = [len(doc) for doc in documents]
        self._avg_length = sum(self._doc_lengths) / max(len(documents), 1)
        self._postings: dict[str, list[tuple[int, int]]] = {}
        for doc_id, doc in enumerate(documents):
            for term, count in Counter(doc).items():
                self._postings.setdefault(term, []).append((doc_id, count))
        n = len(documents)
        self._idf = {
            term: math.log(1 + (n - len(docs) + 0.5) / (len(docs) + 0.5))
            for term, docs in self._postings.items()
        }

    def search(self, query: str, limit: int) -> list[tuple[int, float]]:
        """Get the texts that best match ``query``.

        Parameters
        ----------
        query
            What to look for, split into terms with :func:`tokenize`.
        limit
            Maximum number of results.

        Returns
        -------
        list[tuple[int, float]]
            ``(text index, score)`` pairs, best first.
        """
        scores: dict[int, float] = {}
        for term in set(tokenize(query)):
            idf = self._idf.get(term)
            if idf is None:
                continue
            for doc_id, tf in self._postings[term]:
                length_norm = (
                    1 - B + B * self._doc_lengths[doc_id] / self._avg_length
                )
                score = idf * tf * (K1 + 1) / (tf + K1 * length_norm)
                scores[doc_id] = scores.get(doc_id, 0.0) + score

        return heapq.nlargest(
            limit,
            scores.items(),
            key=lambda item: (item[1], -item[0]),
        )

"""
BM25 Retriever built on rank_bm25.
Single Responsibility: BM25 indexing and querying.
Open/Closed: k1/b parameters are injected from outside.
"""
from __future__ import annotations

import re
from typing import List

from rank_bm25 import BM25Okapi

from retrieval.interfaces import IRetriever, RetrievalResult
from utils.logger import get_logger


def _tokenize(text: str) -> List[str]:
    """Lowercase and split into alphanumeric tokens."""
    return re.findall(r"\b\w+\b", text.lower())


class BM25Retriever(IRetriever):
    """
    BM25Okapi retriever.

    Parameters
    ----------
    k1 : float
        Term frequency saturation factor. Higher k1 increases the effect of
        repeated terms. Typical range: 1.2 - 2.0. Default: 1.5.
    b  : float
        Document length normalization factor. b=0 -> no normalization,
        b=1 -> full normalization. Default: 0.75.
    """

    def __init__(
        self,
        articles: List[dict],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self._articles = articles
        self._k1 = k1
        self._b = b
        self._log = get_logger(__name__)

        corpus_tokens = [_tokenize(a["text"]) for a in articles]
        self._bm25 = BM25Okapi(corpus_tokens, k1=k1, b=b)
        self._log.info("BM25 index ready: %d documents (k1=%.2f, b=%.2f)", len(articles), k1, b)

    @property
    def name(self) -> str:
        return f"BM25(k1={self._k1}, b={self._b})"

    def retrieve(self, query: str, top_k: int = 5) -> List[RetrievalResult]:
        tokens = _tokenize(query)
        scores = self._bm25.get_scores(tokens)

        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]

        results = []
        for rank, idx in enumerate(top_indices, start=1):
            a = self._articles[idx]
            results.append(
                RetrievalResult(
                    pmid=a["pmid"],
                    title=a["title"],
                    score=float(scores[idx]),
                    rank=rank,
                    terms=a["terms"],
                    abstract_snippet=a["abstract"][:200],
                )
            )
        return results

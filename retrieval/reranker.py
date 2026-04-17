"""
Cross-Encoder Reranker — BAAI/bge-reranker-v2-m3.
Single Responsibility: reranks first-pass retrieval results with a cross-encoder.

A bi-encoder (semantic retriever) encodes query and document separately,
then matches them with cosine similarity — fast but shallow.
A cross-encoder processes query+document pairs jointly and captures deeper
interactions. Because it is more expensive, it is applied on top-N
first-stage candidates (reranking), not on the full corpus.
"""
from __future__ import annotations

from typing import List

from sentence_transformers import CrossEncoder

from retrieval.interfaces import IRetriever, RetrievalResult
from utils.logger import get_logger


class CrossEncoderReranker(IRetriever):
    """
    Reranks the output of any IRetriever using a cross-encoder.
    Dependency Inversion: depends on base_retriever interface, not a concrete class.
    """

    def __init__(
        self,
        base_retriever: IRetriever,
        articles: List[dict],
        model_name: str = "BAAI/bge-reranker-v2-m3",
        initial_k: int = 20,
    ) -> None:
        self._base = base_retriever
        self._article_map = {a["pmid"]: a for a in articles}
        self._initial_k = initial_k
        self._log = get_logger(__name__)

        self._log.info("Loading cross-encoder: %s", model_name)
        self._model = CrossEncoder(model_name)
        self._model_name = model_name
        self._log.info("Cross-encoder ready")

    @property
    def name(self) -> str:
        return f"Rerank({self._base.name})"

    def retrieve(self, query: str, top_k: int = 5) -> List[RetrievalResult]:
        # 1) Fetch a broader candidate set from the base retriever.
        candidates = self._base.retrieve(query, top_k=self._initial_k)
        if not candidates:
            return []

        # 2) Build query-document pairs (using full abstract when available).
        pairs = []
        for candidate in candidates:
            article = self._article_map.get(candidate.pmid, {})
            text = article.get("text", candidate.title)
            pairs.append((query, text))

        # 3) Score pairs with the cross-encoder.
        scores = self._model.predict(pairs)

        # 4) Sort by reranker score.
        scored = list(zip(candidates, scores))
        scored.sort(key=lambda x: x[1], reverse=True)

        # 5) Return top-k results.
        results = []
        for rank, (candidate, score) in enumerate(scored[:top_k], start=1):
            results.append(
                RetrievalResult(
                    pmid=candidate.pmid,
                    title=candidate.title,
                    score=float(score),
                    rank=rank,
                    terms=candidate.terms,
                    abstract_snippet=candidate.abstract_snippet,
                )
            )
        return results

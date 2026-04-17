"""
Reciprocal Rank Fusion (RRF) Retriever.
Cormack, Clarke & Butt (2009) implementation.

Formula:  RRF_score(d) = Σ_i  1 / (k + rank_i(d))

Single Responsibility: merges multiple ranked lists.
Dependency Inversion: depends on IRetriever abstractions, not concrete retrievers.
"""
from __future__ import annotations

from typing import Dict, List

from retrieval.interfaces import IRetriever, RetrievalResult
from utils.logger import get_logger


class RRFRetriever(IRetriever):
    """
    Parameters
    ----------
    retrievers : list[IRetriever]
        Retrievers to be fused.
    k : int
        Smoothing constant for ranks. Default: 60 (original paper).
        k=0  -> first rank dominates.
        larger k -> rank differences become softer.
    initial_k : int
        Number of candidates fetched from each sub-retriever.
        Should be larger than top_k to increase coverage.
    """

    def __init__(
        self,
        retrievers: List[IRetriever],
        k: int = 60,
        initial_k: int = 20,
    ) -> None:
        self._retrievers = retrievers
        self._k = k
        self._initial_k = initial_k
        self._log = get_logger(__name__)

    @property
    def name(self) -> str:
        parts = "+".join(r.name for r in self._retrievers)
        return f"RRF({parts}, k={self._k})"

    def retrieve(self, query: str, top_k: int = 5) -> List[RetrievalResult]:
        # 1) Fetch a broad candidate list from each retriever.
        pool: Dict[str, RetrievalResult] = {}   # pmid -> result (for metadata)
        rank_lists: List[List[str]] = []         # PMID ranking from each retriever

        for retriever in self._retrievers:
            results = retriever.retrieve(query, top_k=self._initial_k)
            rank_lists.append([r.pmid for r in results])
            for r in results:
                if r.pmid not in pool:
                    pool[r.pmid] = r

        # 2) Compute RRF scores.
        rrf_scores: Dict[str, float] = {}
        for pmid in pool:
            score = 0.0
            for rank_list in rank_lists:
                if pmid in rank_list:
                    rank = rank_list.index(pmid) + 1   # 1-indexed
                    score += 1.0 / (self._k + rank)
            rrf_scores[pmid] = score

        # 3) Sort by score and keep top_k.
        sorted_pmids = sorted(
            rrf_scores, key=lambda p: rrf_scores[p], reverse=True
        )[:top_k]

        results = []
        for rank, pmid in enumerate(sorted_pmids, start=1):
            base = pool[pmid]
            results.append(
                RetrievalResult(
                    pmid=base.pmid,
                    title=base.title,
                    score=rrf_scores[pmid],
                    rank=rank,
                    terms=base.terms,
                    abstract_snippet=base.abstract_snippet,
                )
            )
        return results

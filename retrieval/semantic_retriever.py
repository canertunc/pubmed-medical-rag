"""
Semantic Retriever built on sentence-transformers.
Single Responsibility: embedding-based similarity search.
Open/Closed: model name and prefixes are injected from outside.

Supported models
----------------
intfloat/multilingual-e5-small  (~470 MB)
    -> requires query_prefix="query: ", passage_prefix="passage: "
BAAI/bge-m3                     (~2.3 GB)
    -> no prefix required
"""
from __future__ import annotations

from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer

from retrieval.interfaces import IRetriever, RetrievalResult
from utils.logger import get_logger


class SemanticRetriever(IRetriever):

    def __init__(
        self,
        articles: List[dict],
        model_name: str,
        query_prefix: str = "",
        passage_prefix: str = "",
    ) -> None:
        self._articles = articles
        self._model_name = model_name
        self._query_prefix = query_prefix
        self._log = get_logger(__name__)

        self._log.info("Loading model: %s", model_name)
        self._model = SentenceTransformer(model_name)

        passages = [passage_prefix + a["text"] for a in articles]
        self._log.info("Encoding %d documents...", len(passages))
        self._embeddings: np.ndarray = self._model.encode(
            passages,
            normalize_embeddings=True,
            show_progress_bar=True,
            batch_size=32,
        )
        self._log.info("Embeddings ready: shape=%s", self._embeddings.shape)

    @property
    def name(self) -> str:
        return self._model_name.split("/")[-1]

    def retrieve(self, query: str, top_k: int = 5) -> List[RetrievalResult]:
        q_emb = self._model.encode(
            self._query_prefix + query,
            normalize_embeddings=True,
        )
        # For normalized vectors, dot product equals cosine similarity.
        scores: np.ndarray = self._embeddings @ q_emb
        top_indices = np.argsort(scores)[::-1][:top_k]

        results = []
        for rank, idx in enumerate(top_indices, start=1):
            a = self._articles[int(idx)]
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

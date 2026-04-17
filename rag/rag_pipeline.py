"""
RAG Pipeline orchestrator.
Single Responsibility: manages retrieve -> context_build -> generate flow.
Dependency Inversion: depends on IRetriever and IGenerator abstractions.
"""
from __future__ import annotations

from typing import List

from rag.context_builder import ContextBuilder
from rag.interfaces import IGenerator, RAGResponse
from retrieval.interfaces import IRetriever
from utils.logger import get_logger


class RAGPipeline:

    def __init__(
        self,
        retriever: IRetriever,
        generator: IGenerator,
        articles: List[dict],
        top_k: int = 5,
    ) -> None:
        self._retriever = retriever
        self._generator = generator
        self._context_builder = ContextBuilder(articles)
        self._top_k = top_k
        self._log = get_logger(__name__)

    def query(self, question: str) -> RAGResponse:
        self._log.info("Query: %s", question)

        # 1) Retrieve
        results = self._retriever.retrieve(question, top_k=self._top_k)
        self._log.info("%d documents retrieved", len(results))

        # 2) Build context
        context = self._context_builder.build(results)

        # 3) Generate answer
        answer = self._generator.generate(question, context)

        return RAGResponse(
            query=question,
            answer=answer,
            sources=results,
            model=self._generator.model_name,
            retriever=self._retriever.name,
        )

"""
Judged RAG Pipeline with judge-based validation.
Single Responsibility: manages retrieve -> [retrieval judge] -> generate
-> groundedness judge flow.
Dependency Inversion: all dependencies are injected via interfaces.
"""
from __future__ import annotations

import time
from typing import List, Optional

from config.settings import JudgeSettings
from rag.context_builder import ContextBuilder
from rag.interfaces import IGenerator
from rag.judge_interfaces import (
    IGroundednessJudge,
    IRetrievalJudge,
    JudgeAction,
    JudgedRAGResponse,
)
from retrieval.interfaces import IRetriever
from utils.logger import get_logger


class JudgedRAGPipeline:
    """
    query -> retrieve -> [retrieval judge/filter] -> generate draft
    -> groundedness judge -> accept/revise/reject -> final answer
    """

    def __init__(
        self,
        retriever: IRetriever,
        generator: IGenerator,
        articles: List[dict],
        groundedness_judge: IGroundednessJudge,
        judge_settings: JudgeSettings,
        retrieval_judge: Optional[IRetrievalJudge] = None,
        top_k: int = 5,
    ) -> None:
        self._retriever = retriever
        self._generator = generator
        self._context_builder = ContextBuilder(articles)
        self._groundedness = groundedness_judge
        self._retrieval_judge = retrieval_judge
        self._settings = judge_settings
        self._top_k = top_k
        self._log = get_logger(__name__)

    def query(self, question: str) -> JudgedRAGResponse:
        total_start = time.time()
        self._log.info("Judged query: %s", question)

        # 1. Retrieve
        t0 = time.time()
        results = self._retriever.retrieve(question, top_k=self._top_k)
        retrieval_ms = (time.time() - t0) * 1000
        self._log.info(
            "Retrieve: %d documents (%.0f ms)", len(results), retrieval_ms,
        )

        if not results:
            self._log.warning("Empty retrieval, returning safe fallback")
            return self._empty_retrieval_response(question)

        # 2. Retrieval Judge (optional)
        retrieval_filtered = False
        retrieval_dropped = 0
        if (
            self._retrieval_judge is not None
            and self._settings.retrieval_judge_enabled
        ):
            t0 = time.time()
            rj_result = self._retrieval_judge.filter(question, results)
            rj_ms = (time.time() - t0) * 1000
            self._log.info(
                "RetrievalJudge: score=%.2f action=%s kept=%d dropped=%d (%.0f ms)",
                rj_result.relevance_score, rj_result.action.value,
                len(rj_result.selected_context),
                len(rj_result.dropped_chunks), rj_ms,
            )
            if rj_result.selected_context:
                retrieval_dropped = len(rj_result.dropped_chunks)
                retrieval_filtered = retrieval_dropped > 0
                results = rj_result.selected_context

        # 3. Build context & generate draft
        context = self._context_builder.build(results)

        t0 = time.time()
        draft_answer = self._generator.generate(question, context)
        gen_ms = (time.time() - t0) * 1000
        self._log.info("Generation: %.0f ms", gen_ms)

        # 4. Groundedness Judge
        if not self._settings.enabled:
            self._log.info("Judge disabled, accepting draft answer")
            return JudgedRAGResponse(
                query=question,
                draft_answer=draft_answer,
                final_answer=draft_answer,
                sources=results,
                model=self._generator.model_name,
                retriever=self._retriever.name,
                judge_score=0,
                judge_action=JudgeAction.ACCEPT,
                unsupported_claims=[],
                retrieval_filtered=retrieval_filtered,
                retrieval_dropped_count=retrieval_dropped,
            )

        t0 = time.time()
        judge_result = self._groundedness.evaluate(
            question, context, draft_answer,
        )
        judge_ms = (time.time() - t0) * 1000

        total_ms = (time.time() - total_start) * 1000
        self._log.info(
            "Judge: score=%d action=%s unsupported=%d (%.0f ms) | Total: %.0f ms",
            judge_result.score, judge_result.action.value,
            len(judge_result.unsupported_claims), judge_ms, total_ms,
        )

        final = judge_result.final_answer or draft_answer
        return JudgedRAGResponse(
            query=question,
            draft_answer=draft_answer,
            final_answer=final,
            sources=results,
            model=self._generator.model_name,
            retriever=self._retriever.name,
            judge_score=judge_result.score,
            judge_action=judge_result.action,
            unsupported_claims=judge_result.unsupported_claims,
            retrieval_filtered=retrieval_filtered,
            retrieval_dropped_count=retrieval_dropped,
        )

    def _empty_retrieval_response(self, question: str) -> JudgedRAGResponse:
        fallback = (
            "No sufficient sources were found for this question. "
            "Please review retrieval settings."
        )
        return JudgedRAGResponse(
            query=question,
            draft_answer="",
            final_answer=fallback,
            sources=[],
            model=self._generator.model_name,
            retriever=self._retriever.name,
            judge_score=0,
            judge_action=JudgeAction.REJECT,
            unsupported_claims=[],
        )

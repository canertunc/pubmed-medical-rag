"""
Retrieval Judge for filtering relevance of retrieved documents.
Single Responsibility: evaluates how relevant retrieved chunks are
to the question and removes irrelevant ones.
Dependency Inversion: implements the IRetrievalJudge interface.
"""
from __future__ import annotations

import json
import time
from typing import List, Optional

from google import genai
from google.genai import types

from rag.judge_interfaces import (
    IRetrievalJudge,
    RetrievalAction,
    RetrievalJudgeResult,
)
from retrieval.interfaces import RetrievalResult
from utils.logger import get_logger

RETRIEVAL_JUDGE_SYSTEM = """You are a retrieval relevance judge for a medical RAG system.
Given a question and a list of retrieved documents, evaluate each document's relevance.

Return valid JSON only with this schema:
{
  "relevance_score": 0.0,
  "relevant_indices": [],
  "action": "use_as_is"
}

RULES:
- relevance_score: overall relevance of the retrieved set (0.0 to 1.0)
- relevant_indices: list of 0-based indices of documents that ARE relevant to the question
- action: "use_as_is" if most docs relevant, "filter" if some should be dropped, "retry_retrieval" if almost none relevant

Be strict: a document is relevant only if its content directly helps answer the question.
Do not use outside knowledge."""

RETRIEVAL_JUDGE_USER = """Question:
{question}

Retrieved Documents:
{documents}"""


class RetrievalJudge(IRetrievalJudge):
    """
    Gemini-based retrieval relevance judge.
    Compares retrieved documents to the question and filters irrelevant ones.
    """

    def __init__(self, api_key: str, model_name: str) -> None:
        if not api_key:
            raise ValueError("GEMINI_API_KEY is not set — judge requires an API key")
        self._client = genai.Client(api_key=api_key)
        self._model_name = model_name
        self._log = get_logger(__name__)
        self._log.info("RetrievalJudge ready: %s", model_name)

    def filter(
        self, question: str, results: List[RetrievalResult],
    ) -> RetrievalJudgeResult:
        if not results:
            return RetrievalJudgeResult(
                relevance_score=0.0,
                selected_context=[],
                dropped_chunks=[],
                action=RetrievalAction.RETRY,
            )

        start = time.time()
        try:
            raw = self._call_llm(question, results)
            judge_result = self._parse_response(raw, results)
        except Exception as exc:
            self._log.warning(
                "RetrievalJudge error, continuing without filtering: %s", exc,
            )
            judge_result = RetrievalJudgeResult(
                relevance_score=1.0,
                selected_context=list(results),
                dropped_chunks=[],
                action=RetrievalAction.USE_AS_IS,
            )

        elapsed = time.time() - start
        self._log.info(
            "RetrievalJudge: score=%.2f action=%s kept=%d dropped=%d (%.1fs)",
            judge_result.relevance_score, judge_result.action.value,
            len(judge_result.selected_context),
            len(judge_result.dropped_chunks), elapsed,
        )
        return judge_result

    def _call_llm(self, question: str, results: List[RetrievalResult]) -> str:
        docs_text = self._format_documents(results)
        prompt = RETRIEVAL_JUDGE_USER.format(
            question=question, documents=docs_text,
        )
        response = self._client.models.generate_content(
            model=self._model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=RETRIEVAL_JUDGE_SYSTEM,
                temperature=0.0,
                response_mime_type="application/json",
            ),
        )
        return response.text

    def _parse_response(
        self, raw: str, results: List[RetrievalResult],
    ) -> RetrievalJudgeResult:
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            cleaned = self._extract_json(raw)
            if cleaned is None:
                return RetrievalJudgeResult(
                    relevance_score=1.0,
                    selected_context=list(results),
                    dropped_chunks=[],
                    action=RetrievalAction.USE_AS_IS,
                )
            data = json.loads(cleaned)

        relevance_score = float(data.get("relevance_score", 1.0))
        relevant_indices = set(data.get("relevant_indices", range(len(results))))

        action_str = data.get("action", "use_as_is")
        try:
            action = RetrievalAction(action_str)
        except ValueError:
            action = RetrievalAction.USE_AS_IS

        selected = []
        dropped = []
        for i, result in enumerate(results):
            if i in relevant_indices:
                selected.append(result)
            else:
                dropped.append(result)

        if not selected:
            selected = list(results)
            dropped = []
            action = RetrievalAction.USE_AS_IS

        return RetrievalJudgeResult(
            relevance_score=relevance_score,
            selected_context=selected,
            dropped_chunks=dropped,
            action=action,
        )

    @staticmethod
    def _format_documents(results: List[RetrievalResult]) -> str:
        blocks = []
        for i, result in enumerate(results):
            blocks.append(
                f"[Doc {i}] PMID:{result.pmid} | {result.title}\n"
                f"  Snippet: {result.abstract_snippet[:300]}"
            )
        return "\n\n".join(blocks)

    @staticmethod
    def _extract_json(text: str) -> Optional[str]:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            return text[start : end + 1]
        return None

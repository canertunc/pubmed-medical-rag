"""
Groundedness Judge powered by Gemini.
Single Responsibility: evaluates groundedness of the draft answer against context.
Dependency Inversion: implements the IGroundednessJudge interface.
"""
from __future__ import annotations

import json
import time
from typing import Optional

from google import genai
from google.genai import types

from config.settings import JudgeSettings
from rag.judge_interfaces import (
    GroundednessResult,
    IGroundednessJudge,
    JudgeAction,
)
from utils.logger import get_logger

JUDGE_SYSTEM_PROMPT = """You are a strict RAG groundedness judge.
Your task is to verify whether the draft answer is fully supported by the retrieved context.
Do not use outside knowledge.
Do not guess.
Mark any claim that is not explicitly supported by the context as unsupported.

Return valid JSON only with this schema:
{
  "grounded": true,
  "score": 0,
  "unsupported_claims": [],
  "missing_support_spans": [],
  "action": "accept",
  "final_answer": ""
}

SCORING GUIDE:
- 90-100: Fully grounded, no meaningful unsupported claims
- 70-89: Mostly grounded, minor unsupported or weakly supported claims
- 50-69: Partially grounded, needs revision
- 0-49: Poorly grounded or mostly hallucinated

ACTION RULES:
- accept: if the answer is well supported by context
- revise: if unsupported parts can be removed and the answer can be rewritten using only supported content
- reject: if the answer depends heavily on unsupported claims or context is insufficient

When action is "revise":
- rewrite the answer using only information supported by the context
- keep it concise and faithful
- do not add new facts
- preserve any existing citation format ([Source N], PMID references)

When action is "reject":
- set final_answer to:
  "This answer is not sufficiently supported by the retrieved context."
"""

JUDGE_USER_TEMPLATE = """Question:
{question}

Retrieved Context:
{context}

Draft Answer:
{draft_answer}"""

SAFE_FALLBACK_EN = (
    "This answer is not sufficiently supported by the retrieved context."
)


class GroundednessJudge(IGroundednessJudge):
    """
    Gemini-based groundedness judge.
    Verifies whether claims in the draft answer are supported by
    the retrieved context.
    """

    def __init__(
        self,
        api_key: str,
        model_name: str,
        judge_settings: JudgeSettings,
    ) -> None:
        if not api_key:
            raise ValueError("GEMINI_API_KEY is not set — judge requires an API key")
        self._client = genai.Client(api_key=api_key)
        self._model_name = model_name
        self._settings = judge_settings
        self._log = get_logger(__name__)
        self._log.info("GroundednessJudge ready: %s", model_name)

    def evaluate(
        self, question: str, context: str, draft_answer: str,
    ) -> GroundednessResult:
        start = time.time()
        try:
            raw = self._call_llm(question, context, draft_answer)
            result = self._parse_response(raw, draft_answer)
            result = self._apply_thresholds(result, draft_answer)
        except Exception as exc:
            self._log.warning(
                "Judge error, using fallback: %s", exc,
            )
            result = self._fallback_result(draft_answer)

        elapsed = time.time() - start
        self._log.info(
            "Judge result: score=%d action=%s unsupported=%d (%.1fs)",
            result.score, result.action.value,
            len(result.unsupported_claims), elapsed,
        )
        return result

    def _call_llm(self, question: str, context: str, draft_answer: str) -> str:
        prompt = JUDGE_USER_TEMPLATE.format(
            question=question, context=context, draft_answer=draft_answer,
        )
        response = self._client.models.generate_content(
            model=self._model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=JUDGE_SYSTEM_PROMPT,
                temperature=0.0,
                response_mime_type="application/json",
            ),
        )
        return response.text

    def _parse_response(
        self, raw: str, draft_answer: str,
    ) -> GroundednessResult:
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            cleaned = self._extract_json(raw)
            if cleaned is None:
                self._log.warning("Judge JSON parse error, fallback")
                return self._fallback_result(draft_answer)
            data = json.loads(cleaned)

        action_str = data.get("action", "accept")
        try:
            action = JudgeAction(action_str)
        except ValueError:
            action = JudgeAction.ACCEPT

        return GroundednessResult(
            grounded=bool(data.get("grounded", True)),
            score=int(data.get("score", 100)),
            unsupported_claims=data.get("unsupported_claims", []),
            missing_support_spans=data.get("missing_support_spans", []),
            action=action,
            final_answer=data.get("final_answer", draft_answer),
        )

    def _apply_thresholds(
        self, result: GroundednessResult, draft_answer: str,
    ) -> GroundednessResult:
        score = result.score
        unsupported_count = len(result.unsupported_claims)

        if unsupported_count >= self._settings.max_unsupported_claims:
            if result.action == JudgeAction.ACCEPT:
                result.action = JudgeAction.REVISE

        if score >= self._settings.accept_threshold:
            if result.action == JudgeAction.REJECT:
                result.action = JudgeAction.ACCEPT
            result.grounded = True
            if not result.final_answer:
                result.final_answer = draft_answer
        elif score >= self._settings.revise_threshold:
            if result.action == JudgeAction.ACCEPT:
                result.action = JudgeAction.REVISE
            result.grounded = False
        else:
            result.action = JudgeAction.REJECT
            result.grounded = False
            result.final_answer = SAFE_FALLBACK_EN

        if result.action == JudgeAction.ACCEPT and not result.final_answer:
            result.final_answer = draft_answer

        return result

    def _fallback_result(self, draft_answer: str) -> GroundednessResult:
        return GroundednessResult(
            grounded=True,
            score=0,
            unsupported_claims=[],
            missing_support_spans=[],
            action=JudgeAction.ACCEPT,
            final_answer=draft_answer,
        )

    @staticmethod
    def _extract_json(text: str) -> Optional[str]:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            return text[start : end + 1]
        return None

"""
Judge abstract interfaces and data models.
Interface Segregation: groundedness and retrieval judges have separate interfaces.
Dependency Inversion: the pipeline depends on interfaces, not concrete judges.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import List

from retrieval.interfaces import RetrievalResult


class JudgeAction(str, Enum):
    ACCEPT = "accept"
    REVISE = "revise"
    REJECT = "reject"


class RetrievalAction(str, Enum):
    USE_AS_IS = "use_as_is"
    FILTER = "filter"
    RETRY = "retry_retrieval"


@dataclass
class GroundednessResult:
    grounded: bool
    score: int
    unsupported_claims: List[str]
    missing_support_spans: List[str]
    action: JudgeAction
    final_answer: str


@dataclass
class RetrievalJudgeResult:
    relevance_score: float
    selected_context: List[RetrievalResult]
    dropped_chunks: List[RetrievalResult]
    action: RetrievalAction


@dataclass
class JudgedRAGResponse:
    query: str
    draft_answer: str
    final_answer: str
    sources: List[RetrievalResult]
    model: str
    retriever: str
    judge_score: int
    judge_action: JudgeAction
    unsupported_claims: List[str]
    retrieval_filtered: bool = False
    retrieval_dropped_count: int = 0


class IGroundednessJudge(ABC):

    @abstractmethod
    def evaluate(
        self, question: str, context: str, draft_answer: str,
    ) -> GroundednessResult:
        """Evaluate groundedness of a draft answer against the context."""


class IRetrievalJudge(ABC):

    @abstractmethod
    def filter(
        self, question: str, results: List[RetrievalResult],
    ) -> RetrievalJudgeResult:
        """Filter retrieved documents by relevance."""

"""
Retrieval abstract interfaces.
Interface Segregation + Dependency Inversion: retrievers comply with this
interface so upper layers (evaluator, RRF) do not depend on concrete classes.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List


@dataclass
class RetrievalResult:
    pmid: str
    title: str
    score: float
    rank: int
    terms: List[str]
    abstract_snippet: str = field(default="")  # first 200 characters


class IRetriever(ABC):

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable retriever name."""

    @abstractmethod
    def retrieve(self, query: str, top_k: int = 5) -> List[RetrievalResult]:
        """Return the top_k most relevant articles for the query."""

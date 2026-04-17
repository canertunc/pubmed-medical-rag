"""
RAG generation abstract interfaces.
Dependency Inversion: the pipeline depends on this interface, not a concrete LLM.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List

from retrieval.interfaces import RetrievalResult


@dataclass
class RAGResponse:
    query: str
    answer: str
    sources: List[RetrievalResult]
    model: str
    retriever: str


class IGenerator(ABC):

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Name of the LLM in use."""

    @abstractmethod
    def generate(self, query: str, context: str) -> str:
        """Generate an answer from context and query."""

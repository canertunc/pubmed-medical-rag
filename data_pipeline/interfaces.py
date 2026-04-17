"""
Abstract interfaces for the data pipeline.
Interface Segregation + Dependency Inversion: pipeline depends on these
abstractions, not on concrete implementations.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List

from models.article import Article


class ISearchClient(ABC):
    """Knows how to search a literature database and return IDs."""

    @abstractmethod
    def search(self, term: str, max_results: int) -> List[str]:
        """Return a list of document IDs matching *term*."""


class IFetchClient(ABC):
    """Knows how to retrieve raw document data by ID."""

    @abstractmethod
    def fetch(self, ids: List[str]) -> str:
        """Return raw (XML / JSON) payload for the given IDs."""


class IArticleParser(ABC):
    """Knows how to turn a raw API payload into Article objects."""

    @abstractmethod
    def parse(self, raw_data: str, term: str) -> List[Article]:
        """Parse *raw_data* and return articles tagged with *term*."""


class IDeduplicator(ABC):
    """Knows how to remove duplicate articles from a list."""

    @abstractmethod
    def deduplicate(self, articles: List[Article]) -> List[Article]:
        """Return deduplicated list; merge term lists on duplicates."""


class ICorpusExporter(ABC):
    """Knows how to persist the corpus to a storage medium."""

    @abstractmethod
    def export(self, articles: List[Article], metadata: dict) -> None:
        """Write *articles* + *metadata* to the target destination."""

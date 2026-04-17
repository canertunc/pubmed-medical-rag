"""
Article domain model.
Single Responsibility: represents one PubMed article, nothing else.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class Article:
    pmid: str
    title: str
    abstract: str
    first_author: str
    journal: str
    year: str
    doi: Optional[str]
    terms: List[str] = field(default_factory=list)

    # ------------------------------------------------------------------ #
    # Derived helpers                                                      #
    # ------------------------------------------------------------------ #

    @property
    def full_text(self) -> str:
        """Combined title + abstract used as the retrieval document."""
        return f"Title: {self.title}\n\nAbstract: {self.abstract}"

    def add_term(self, term: str) -> None:
        if term not in self.terms:
            self.terms.append(term)

    def to_dict(self) -> dict:
        return {
            "pmid": self.pmid,
            "title": self.title,
            "abstract": self.abstract,
            "first_author": self.first_author,
            "journal": self.journal,
            "year": self.year,
            "doi": self.doi,
            "terms": self.terms,
            "text": self.full_text,  # pre-built for Phase 2 retrieval
        }

    # ------------------------------------------------------------------ #
    # Equality — based on PMID only                                        #
    # ------------------------------------------------------------------ #

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Article):
            return NotImplemented
        return self.pmid == other.pmid

    def __hash__(self) -> int:
        return hash(self.pmid)

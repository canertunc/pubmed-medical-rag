"""
Article deduplicator.
Single Responsibility: removes duplicate articles and merges their term lists.
"""
from __future__ import annotations

from typing import Dict, List

from data_pipeline.interfaces import IDeduplicator
from models.article import Article
from utils.logger import get_logger


class PMIDDeduplicator(IDeduplicator):
    """
    Deduplicates articles by PMID.
    When a duplicate is found, its query terms are merged into the
    first-seen instance — preserving the cross-term relationship.
    """

    def __init__(self) -> None:
        self._log = get_logger(__name__)

    def deduplicate(self, articles: List[Article]) -> List[Article]:
        seen: Dict[str, Article] = {}
        duplicates = 0

        for article in articles:
            if article.pmid in seen:
                # Merge terms from the duplicate into the kept article
                for term in article.terms:
                    seen[article.pmid].add_term(term)
                duplicates += 1
            else:
                seen[article.pmid] = article

        self._log.info(
            "Deduplication: %d total → %d unique (%d removed)",
            len(articles),
            len(seen),
            duplicates,
        )
        return list(seen.values())

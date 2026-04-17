"""
Context Builder that converts retrieval results into LLM-ready context text.
Single Responsibility: build prompt context only.
"""
from __future__ import annotations

from typing import List

from retrieval.interfaces import RetrievalResult


class ContextBuilder:
    """
    Converts retrieved articles into a numbered and structured context block.
    Each block includes PMID, title, and full abstract.
    """

    def __init__(self, articles: List[dict]) -> None:
        # PMID -> full article map (for full abstract access)
        self._article_map: dict = {a["pmid"]: a for a in articles}

    def build(self, results: List[RetrievalResult]) -> str:
        blocks = []
        for i, r in enumerate(results, start=1):
            article = self._article_map.get(r.pmid, {})
            abstract = article.get("abstract", r.abstract_snippet)
            doi = article.get("doi") or "N/A"
            journal = article.get("journal", "")
            year = article.get("year", "")

            block = (
                f"[Source {i}]\n"
                f"PMID: {r.pmid}\n"
                f"Title: {r.title}\n"
                f"Journal: {journal} ({year})\n"
                f"DOI: {doi}\n"
                f"Abstract: {abstract}"
            )
            blocks.append(block)

        return "\n\n" + ("\n\n" + "─" * 60 + "\n\n").join(blocks) + "\n"

"""
Data pipeline orchestrator.
Single Responsibility: coordinates the fetch → parse → deduplicate → export
  flow; delegates every real concern to injected collaborators.
Dependency Inversion: depends only on interfaces, never on concrete classes.
"""
from __future__ import annotations

import csv
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import List

from data_pipeline.interfaces import (
    IArticleParser,
    ICorpusExporter,
    IDeduplicator,
    IFetchClient,
    ISearchClient,
)
from models.article import Article
from utils.logger import get_logger


@dataclass
class PipelineStats:
    terms_processed: int = 0
    unique_articles: int = 0
    duplicates_removed: int = 0
    errors: int = 0
    terms: List[str] = field(default_factory=list)


class DataPipeline:
    """
    Orchestrates Phase 1: fetch → parse → deduplicate → export.

    All real work is delegated to injected collaborators so each
    component remains independently testable and replaceable.
    """

    def __init__(
        self,
        search_client: ISearchClient,
        fetch_client: IFetchClient,
        parser: IArticleParser,
        deduplicator: IDeduplicator,
        exporter: ICorpusExporter,
        max_results_per_term: int = 5,
    ) -> None:
        self._search = search_client
        self._fetch = fetch_client
        self._parser = parser
        self._deduplicator = deduplicator
        self._exporter = exporter
        self._max_results = max_results_per_term
        self._log = get_logger(__name__)

    # ------------------------------------------------------------------ #
    # Public API                                                           #
    # ------------------------------------------------------------------ #

    def run(self, terms_file: str) -> PipelineStats:
        """
        Full pipeline run.

        1. Load terms from CSV.
        2. For each term: search → fetch → parse.
        3. Deduplicate across all terms.
        4. Export corpus JSON.
        5. Return summary stats.
        """
        terms = self._load_terms(terms_file)
        if not terms:
            self._log.error("No terms loaded from '%s' — aborting", terms_file)
            return PipelineStats()

        self._log.info("Starting pipeline for %d terms", len(terms))
        stats = PipelineStats(terms=terms)

        all_articles: List[Article] = []

        for i, term in enumerate(terms, start=1):
            self._log.info("[%d/%d] Processing: '%s'", i, len(terms), term)
            fetched = self._fetch_for_term(term)
            all_articles.extend(fetched)
            if fetched:
                stats.terms_processed += 1
            else:
                stats.errors += 1

        before_dedup = len(all_articles)
        unique_articles = self._deduplicator.deduplicate(all_articles)
        stats.unique_articles = len(unique_articles)
        stats.duplicates_removed = before_dedup - len(unique_articles)

        metadata = self._build_metadata(stats)
        self._exporter.export(unique_articles, metadata)

        self._print_summary(stats)
        return stats

    # ------------------------------------------------------------------ #
    # Private helpers                                                      #
    # ------------------------------------------------------------------ #

    def _fetch_for_term(self, term: str) -> List[Article]:
        try:
            pmids = self._search.search(term, self._max_results)
            if not pmids:
                self._log.warning("No PMIDs found for '%s'", term)
                return []

            self._log.debug("Fetching %d articles for '%s'", len(pmids), term)
            raw_xml = self._fetch.fetch(pmids)
            articles = self._parser.parse(raw_xml, term)
            self._log.info(
                "  → %d articles fetched (with abstract) for '%s'", len(articles), term
            )
            return articles

        except Exception as exc:
            self._log.error("Unexpected error for term '%s': %s", term, exc)
            return []

    def _load_terms(self, path: str) -> List[str]:
        try:
            with open(path, newline="", encoding="utf-8") as fh:
                reader = csv.DictReader(fh)
                terms = [row["term"].strip() for row in reader if row.get("term")]
            self._log.info("Loaded %d terms from '%s'", len(terms), path)
            return terms
        except FileNotFoundError:
            self._log.error("Terms file not found: '%s'", path)
            return []
        except KeyError:
            self._log.error(
                "CSV must have a 'term' column — check '%s'", path
            )
            return []

    @staticmethod
    def _build_metadata(stats: PipelineStats) -> dict:
        return {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "total_terms_processed": stats.terms_processed,
            "unique_articles": stats.unique_articles,
            "duplicates_removed": stats.duplicates_removed,
            "errors": stats.errors,
            "terms": stats.terms,
        }

    def _print_summary(self, stats: PipelineStats) -> None:
        separator = "=" * 50
        self._log.info(separator)
        self._log.info("PIPELINE SUMMARY")
        self._log.info(separator)
        self._log.info("Terms processed   : %d / %d", stats.terms_processed, len(stats.terms))
        self._log.info("Unique articles   : %d", stats.unique_articles)
        self._log.info("Duplicates removed: %d", stats.duplicates_removed)
        self._log.info("Errors            : %d", stats.errors)
        self._log.info(separator)

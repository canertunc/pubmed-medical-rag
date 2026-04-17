"""
Corpus JSON exporter.
Single Responsibility: persists corpus to disk, nothing else.
"""
from __future__ import annotations

import json
import os
from typing import List

from data_pipeline.interfaces import ICorpusExporter
from models.article import Article
from utils.logger import get_logger


class JSONCorpusExporter(ICorpusExporter):
    """Writes the final corpus to a pretty-printed JSON file."""

    def __init__(self, output_path: str) -> None:
        self._path = output_path
        self._log = get_logger(__name__)

    def export(self, articles: List[Article], metadata: dict) -> None:
        os.makedirs(os.path.dirname(self._path), exist_ok=True)

        payload = {
            "metadata": metadata,
            "articles": [a.to_dict() for a in articles],
        }

        with open(self._path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)

        self._log.info("Corpus written → %s (%d articles)", self._path, len(articles))

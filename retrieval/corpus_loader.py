"""
Corpus JSON loader.
Single Responsibility: reads corpus data from disk only.
"""
from __future__ import annotations

import json
from typing import List

from utils.logger import get_logger


class CorpusLoader:

    def __init__(self, path: str) -> None:
        self._path = path
        self._log = get_logger(__name__)

    def load(self) -> List[dict]:
        with open(self._path, encoding="utf-8") as fh:
            data = json.load(fh)
        articles = data["articles"]
        self._log.info("Corpus loaded: %d articles <- %s", len(articles), self._path)
        return articles

"""
PubMed E-utilities client.
Single Responsibility: HTTP communication with PubMed API only.
Open/Closed: implements ISearchClient + IFetchClient; extend by subclassing.
"""
from __future__ import annotations

import time
from typing import List, Optional

import requests

from config.settings import PubMedSettings
from data_pipeline.interfaces import IFetchClient, ISearchClient
from utils.logger import get_logger
from utils.rate_limiter import RateLimiter

_RETRY_DELAYS = (1, 2, 4)  # seconds between retries


class PubMedClient(ISearchClient, IFetchClient):
    """Concrete client for PubMed esearch + efetch endpoints."""

    def __init__(self, settings: PubMedSettings) -> None:
        self._settings = settings
        self._limiter = RateLimiter(settings.rate_limit)
        self._session = requests.Session()
        self._session.headers.update({"User-Agent": "MedicalRAG/1.0"})
        self._log = get_logger(__name__)

    # ------------------------------------------------------------------ #
    # ISearchClient                                                        #
    # ------------------------------------------------------------------ #

    def search(self, term: str, max_results: int) -> List[str]:
        """
        Use esearch to retrieve up to *max_results* PMIDs for *term*.
        Sorts by publication date (most recent first).
        """
        params = {
            "db": "pubmed",
            "term": term,
            "retmax": max_results,
            "sort": "date",
            "retmode": "json",
        }
        if self._settings.api_key:
            params["api_key"] = self._settings.api_key

        url = f"{self._settings.base_url}/esearch.fcgi"
        response = self._get(url, params)
        if response is None:
            return []

        try:
            data = response.json()
            pmids: List[str] = data["esearchresult"]["idlist"]
            self._log.debug("esearch '%s' → %d PMIDs", term, len(pmids))
            return pmids
        except (KeyError, ValueError) as exc:
            self._log.error("Failed to parse esearch response for '%s': %s", term, exc)
            return []

    # ------------------------------------------------------------------ #
    # IFetchClient                                                         #
    # ------------------------------------------------------------------ #

    def fetch(self, ids: List[str]) -> str:
        """
        Use efetch to retrieve full PubMed XML records for *ids*.
        Returns raw XML string; empty string on failure.
        """
        if not ids:
            return ""

        params = {
            "db": "pubmed",
            "id": ",".join(ids),
            "retmode": "xml",
            "rettype": "abstract",
        }
        if self._settings.api_key:
            params["api_key"] = self._settings.api_key

        url = f"{self._settings.base_url}/efetch.fcgi"
        response = self._get(url, params)
        return response.text if response is not None else ""

    # ------------------------------------------------------------------ #
    # Internal helpers                                                     #
    # ------------------------------------------------------------------ #

    def _get(
        self, url: str, params: dict, timeout: int = 15
    ) -> Optional[requests.Response]:
        """Rate-limited GET with exponential-backoff retries."""
        for attempt, delay in enumerate((*_RETRY_DELAYS, None), start=1):
            self._limiter.acquire()
            try:
                resp = self._session.get(url, params=params, timeout=timeout)
                resp.raise_for_status()
                return resp
            except requests.exceptions.HTTPError as exc:
                status = exc.response.status_code if exc.response else "?"
                self._log.warning(
                    "HTTP %s on attempt %d for %s", status, attempt, url
                )
                if status == 429 and delay is not None:
                    self._log.info("Rate-limited by server — sleeping %ds", delay * 2)
                    time.sleep(delay * 2)
                elif delay is None:
                    self._log.error("Giving up after %d attempts: %s", attempt, url)
                    return None
            except requests.exceptions.RequestException as exc:
                self._log.warning("Network error on attempt %d: %s", attempt, exc)
                if delay is None:
                    self._log.error("Giving up after %d attempts: %s", attempt, url)
                    return None
                time.sleep(delay)

        return None

"""
PubMed XML → Article parser.
Single Responsibility: transforms raw PubMed XML into Article objects only.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from typing import List, Optional

from data_pipeline.interfaces import IArticleParser
from models.article import Article
from utils.logger import get_logger


class PubMedXMLParser(IArticleParser):
    """Parses the XML returned by efetch into Article domain objects."""

    def __init__(self) -> None:
        self._log = get_logger(__name__)

    # ------------------------------------------------------------------ #
    # IArticleParser                                                       #
    # ------------------------------------------------------------------ #

    def parse(self, raw_data: str, term: str) -> List[Article]:
        if not raw_data.strip():
            return []

        try:
            root = ET.fromstring(raw_data)
        except ET.ParseError as exc:
            self._log.error("XML parse error for term '%s': %s", term, exc)
            return []

        articles: List[Article] = []
        for pubmed_article in root.findall(".//PubmedArticle"):
            article = self._parse_single(pubmed_article, term)
            if article:
                articles.append(article)

        return articles

    # ------------------------------------------------------------------ #
    # Private helpers                                                      #
    # ------------------------------------------------------------------ #

    def _parse_single(
        self, node: ET.Element, term: str
    ) -> Optional[Article]:
        medline = node.find("MedlineCitation")
        if medline is None:
            return None

        pmid = self._text(medline, "PMID")
        if not pmid:
            return None

        article_node = medline.find("Article")
        if article_node is None:
            return None

        title = self._text(article_node, "ArticleTitle") or ""
        abstract = self._extract_abstract(article_node)
        first_author = self._extract_first_author(article_node)
        journal = self._text(article_node, "Journal/Title") or ""
        year = self._extract_year(article_node)
        doi = self._extract_doi(node)

        if not abstract:
            self._log.debug("PMID %s has no abstract — skipping", pmid)
            return None

        return Article(
            pmid=pmid,
            title=title,
            abstract=abstract,
            first_author=first_author,
            journal=journal,
            year=year,
            doi=doi,
            terms=[term],
        )

    @staticmethod
    def _text(node: ET.Element, path: str) -> Optional[str]:
        found = node.find(path)
        return (found.text or "").strip() if found is not None else None

    @staticmethod
    def _extract_abstract(article_node: ET.Element) -> str:
        """
        Handle both simple abstracts and structured ones
        (multiple <AbstractText Label="..."> elements).
        """
        texts: List[str] = []
        for at in article_node.findall(".//AbstractText"):
            label = at.get("Label")
            content = "".join(at.itertext()).strip()
            if not content:
                continue
            texts.append(f"{label}: {content}" if label else content)
        return " ".join(texts)

    @staticmethod
    def _extract_first_author(article_node: ET.Element) -> str:
        author = article_node.find(".//AuthorList/Author")
        if author is None:
            return ""
        last = (author.findtext("LastName") or "").strip()
        fore = (author.findtext("ForeName") or "").strip()
        initials = (author.findtext("Initials") or "").strip()
        given = fore or initials
        return f"{last} {given}".strip() if last else given

    @staticmethod
    def _extract_year(article_node: ET.Element) -> str:
        pub_date = article_node.find(".//Journal/JournalIssue/PubDate")
        if pub_date is None:
            pub_date = article_node.find(".//PubDate")
        if pub_date is None:
            return ""
        year = pub_date.findtext("Year") or ""
        if not year:
            medline_date = pub_date.findtext("MedlineDate") or ""
            year = medline_date[:4]
        return year.strip()

    @staticmethod
    def _extract_doi(pubmed_article: ET.Element) -> Optional[str]:
        for aid in pubmed_article.findall(".//ArticleIdList/ArticleId"):
            if aid.get("IdType") == "doi":
                return (aid.text or "").strip() or None
        return None

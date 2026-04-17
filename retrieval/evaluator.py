"""
Retrieval Evaluator.
Single Responsibility: computes metrics, reports, and saves results.

Metrics
-------
Precision@5  : ratio of relevant articles in top-5
Recall@5     : how many relevant articles were retrieved in top-5
MRR@5        : reciprocal rank of the first relevant hit
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Dict, List, Set

from retrieval.interfaces import IRetriever, RetrievalResult
from retrieval.queries import EvalQuery
from utils.logger import get_logger


class Evaluator:

    def __init__(self, articles: List[dict], top_k: int = 5) -> None:
        self._articles = articles
        self._top_k = top_k
        self._log = get_logger(__name__)

    # ------------------------------------------------------------------ #
    # Metric helpers                                                      #
    # ------------------------------------------------------------------ #

    def _relevant_pmids(self, relevant_terms: List[str]) -> Set[str]:
        return {
            article["pmid"]
            for article in self._articles
            if any(term in article["terms"] for term in relevant_terms)
        }

    def _precision(self, results: List[RetrievalResult], relevant: Set[str]) -> float:
        hits = sum(1 for result in results[: self._top_k] if result.pmid in relevant)
        return hits / self._top_k

    def _recall(self, results: List[RetrievalResult], relevant: Set[str]) -> float:
        if not relevant:
            return 0.0
        hits = sum(1 for result in results[: self._top_k] if result.pmid in relevant)
        return hits / len(relevant)

    def _mrr(self, results: List[RetrievalResult], relevant: Set[str]) -> float:
        for i, result in enumerate(results[: self._top_k], start=1):
            if result.pmid in relevant:
                return 1.0 / i
        return 0.0

    # ------------------------------------------------------------------ #
    # Main evaluation                                                     #
    # ------------------------------------------------------------------ #

    def evaluate_all(
        self,
        retrievers: Dict[str, IRetriever],
        queries: List[EvalQuery],
    ) -> dict:
        """
        Compute metrics for each retriever x query combination.
        Returned dictionary is consumed by print_summary / save.
        """
        query_results = []

        for eval_query in queries:
            relevant = self._relevant_pmids(eval_query.relevant_terms)
            self._log.debug(
                "Query '%s' -> %d relevant articles", eval_query.label, len(relevant)
            )

            per_retriever = {}
            for retriever_name, retriever in retrievers.items():
                results = retriever.retrieve(eval_query.query, top_k=self._top_k)
                per_retriever[retriever_name] = {
                    "results": [
                        {
                            "rank": result.rank,
                            "pmid": result.pmid,
                            "title": result.title,
                            "score": round(result.score, 6),
                            "terms": result.terms,
                            "relevant": result.pmid in relevant,
                            "abstract_snippet": result.abstract_snippet,
                        }
                        for result in results
                    ],
                    "metrics": {
                        "precision_at_5": round(self._precision(results, relevant), 4),
                        "recall_at_5": round(self._recall(results, relevant), 4),
                        "mrr_at_5": round(self._mrr(results, relevant), 4),
                    },
                }

            query_results.append(
                {
                    "label": eval_query.label,
                    "query": eval_query.query,
                    "relevant_terms": eval_query.relevant_terms,
                    "num_relevant_in_corpus": len(relevant),
                    "retrievers": per_retriever,
                }
            )

        metrics_summary = self._aggregate(query_results, list(retrievers.keys()))

        return {
            "metadata": {
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "top_k": self._top_k,
                "num_queries": len(queries),
                "retriever_names": list(retrievers.keys()),
            },
            "metrics_summary": metrics_summary,
            "query_results": query_results,
        }

    @staticmethod
    def _aggregate(query_results: list, retriever_names: List[str]) -> dict:
        summary = {}
        for name in retriever_names:
            p_vals, r_vals, mrr_vals = [], [], []
            for query_result in query_results:
                metrics = query_result["retrievers"][name]["metrics"]
                p_vals.append(metrics["precision_at_5"])
                r_vals.append(metrics["recall_at_5"])
                mrr_vals.append(metrics["mrr_at_5"])
            summary[name] = {
                "avg_precision_at_5": round(sum(p_vals) / len(p_vals), 4),
                "avg_recall_at_5": round(sum(r_vals) / len(r_vals), 4),
                "avg_mrr_at_5": round(sum(mrr_vals) / len(mrr_vals), 4),
            }
        return summary

    # ------------------------------------------------------------------ #
    # Reporting                                                           #
    # ------------------------------------------------------------------ #

    def print_summary(self, eval_data: dict) -> None:
        sep = "=" * 70
        print(f"\n{sep}")
        print("RETRIEVAL EVALUATION — AVERAGE METRICS (5 queries)")
        print(sep)
        header = f"{'Retriever':<30} {'P@5':>8} {'R@5':>8} {'MRR@5':>8}"
        print(header)
        print("-" * 70)
        for name, metrics in eval_data["metrics_summary"].items():
            print(
                f"{name:<30} "
                f"{metrics['avg_precision_at_5']:>8.4f} "
                f"{metrics['avg_recall_at_5']:>8.4f} "
                f"{metrics['avg_mrr_at_5']:>8.4f}"
            )
        print(sep)

        print(f"\n{'='*70}")
        print("PER-QUERY DETAILS")
        print("=" * 70)
        for query_result in eval_data["query_results"]:
            print(f"\n[{query_result['label']}] {query_result['query']}")
            print(f"  Relevant terms : {query_result['relevant_terms']}")
            print(f"  Count in corpus: {query_result['num_relevant_in_corpus']}")
            for retriever_name, retriever_data in query_result["retrievers"].items():
                metrics = retriever_data["metrics"]
                hits = [
                    f"#{row['rank']}✓" if row["relevant"] else f"#{row['rank']}✗"
                    for row in retriever_data["results"]
                ]
                print(
                    f"  {retriever_name:<30} P@5={metrics['precision_at_5']:.2f} "
                    f"R@5={metrics['recall_at_5']:.2f} "
                    f"MRR={metrics['mrr_at_5']:.2f}  "
                    f"[{' '.join(hits)}]"
                )

    def save(self, eval_data: dict, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(eval_data, fh, ensure_ascii=False, indent=2)
        self._log.info("Evaluation results saved -> %s", path)

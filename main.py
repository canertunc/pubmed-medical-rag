"""
Medical RAG System — single entry point.

Usage:
  python main.py pipeline    # Part 1: Data Pipeline
  python main.py retrieval   # Part 2: Retrieval System
  python main.py rag         # Part 3: Integrated RAG (rerank + judge)
  python main.py all         # Run all parts sequentially
"""
from __future__ import annotations

import argparse
import sys

from config.settings import get_settings
from utils.logger import get_logger

# ------------------------------------------------------------------------------
# Part 1 — Data Pipeline
# ------------------------------------------------------------------------------

def run_pipeline(settings=None) -> int:
    if settings is None:
        settings = get_settings()
    log = get_logger("pipeline", settings.log_level)
    log.info("══════════════════════════════════════")
    log.info("Part 1 — Data Pipeline")
    log.info("══════════════════════════════════════")

    from data_pipeline.article_parser import PubMedXMLParser
    from data_pipeline.corpus_exporter import JSONCorpusExporter
    from data_pipeline.deduplicator import PMIDDeduplicator
    from data_pipeline.pipeline import DataPipeline
    from data_pipeline.pubmed_client import PubMedClient

    pipeline = DataPipeline(
        search_client=PubMedClient(settings.pubmed),
        fetch_client=PubMedClient(settings.pubmed),
        parser=PubMedXMLParser(),
        deduplicator=PMIDDeduplicator(),
        exporter=JSONCorpusExporter(settings.output_path),
        max_results_per_term=settings.pubmed.max_results_per_term,
    )
    stats = pipeline.run(settings.terms_file)
    return 0 if stats.unique_articles > 0 else 1


# ------------------------------------------------------------------------------
# Part 2 — Retrieval System
# ------------------------------------------------------------------------------

def run_retrieval(settings=None) -> int:
    if settings is None:
        settings = get_settings()
    log = get_logger("retrieval_main", settings.log_level)
    log.info("══════════════════════════════════════")
    log.info("Part 2 — Retrieval System")
    log.info("══════════════════════════════════════")

    from retrieval.bm25_retriever import BM25Retriever
    from retrieval.corpus_loader import CorpusLoader
    from retrieval.evaluator import Evaluator
    from retrieval.queries import EVAL_QUERIES
    from retrieval.rrf_retriever import RRFRetriever
    from retrieval.semantic_retriever import SemanticRetriever

    articles = CorpusLoader(settings.output_path).load()
    if not articles:
        log.error("Corpus is empty — run `python main.py pipeline` first.")
        return 1

    bm25 = BM25Retriever(articles, k1=1.5, b=0.75)
    e5 = SemanticRetriever(
        articles,
        model_name="intfloat/multilingual-e5-small",
        query_prefix="query: ",
        passage_prefix="passage: ",
    )
    bge = SemanticRetriever(articles, model_name="BAAI/bge-m3")
    rrf_e5 = RRFRetriever([bm25, e5], k=60, initial_k=20)
    rrf_bge = RRFRetriever([bm25, bge], k=60, initial_k=20)

    retrievers = {
        "BM25": bm25,
        "E5-small": e5,
        "BGE-M3": bge,
        "RRF (BM25+E5)": rrf_e5,
        "RRF (BM25+BGE)": rrf_bge,
    }

    evaluator = Evaluator(articles, top_k=5)
    eval_data = evaluator.evaluate_all(retrievers, EVAL_QUERIES)
    evaluator.print_summary(eval_data)
    evaluator.save(eval_data, "output/evaluation_results.json")
    return 0


# ------------------------------------------------------------------------------
# Part 3 — RAG Generation (Integrated Reranking + Judge Validation)
# ------------------------------------------------------------------------------

DEMO_QUERIES = [
    "What are the latest treatment guidelines for managing type 2 diabetes mellitus?",
    "How is acute otitis media treated in children?",
    "What are the antibiotic resistance patterns in community acquired pneumonia?",
]


def run_rag(settings=None) -> int:
    if settings is None:
        settings = get_settings()
    log = get_logger("rag_main", settings.log_level)
    log.info("══════════════════════════════════════")
    log.info("Part 3 — RAG Generation (Integrated)")
    log.info("══════════════════════════════════════")

    import json
    import os

    from rag.gemini_generator import GeminiGenerator
    from rag.groundedness_judge import GroundednessJudge
    from rag.judge_interfaces import JudgeAction
    from rag.judged_rag_pipeline import JudgedRAGPipeline
    from rag.retrieval_judge import RetrievalJudge
    from retrieval.bm25_retriever import BM25Retriever
    from retrieval.corpus_loader import CorpusLoader
    from retrieval.reranker import CrossEncoderReranker
    from retrieval.rrf_retriever import RRFRetriever
    from retrieval.semantic_retriever import SemanticRetriever

    articles = CorpusLoader(settings.output_path).load()
    if not articles:
        log.error("Corpus is empty — run `python main.py pipeline` first.")
        return 1

    # Retriever chain: BM25 + BGE -> RRF -> Cross-encoder rerank
    bm25 = BM25Retriever(articles, k1=1.5, b=0.75)
    bge = SemanticRetriever(articles, model_name="BAAI/bge-m3")
    rrf_retriever = RRFRetriever([bm25, bge], k=60, initial_k=20)
    retriever = CrossEncoderReranker(rrf_retriever, articles, initial_k=20)

    generator = GeminiGenerator(
        api_key=settings.rag.api_key,
        model_name=settings.rag.model_name,
    )

    judge_settings = settings.judge
    log.info(
        "Judge config: enabled=%s retrieval_judge=%s accept=%d revise=%d max_unsupported=%d",
        judge_settings.enabled,
        judge_settings.retrieval_judge_enabled,
        judge_settings.accept_threshold,
        judge_settings.revise_threshold,
        judge_settings.max_unsupported_claims,
    )
    groundedness_judge = GroundednessJudge(
        api_key=settings.rag.api_key,
        model_name=settings.rag.model_name,
        judge_settings=judge_settings,
    )
    retrieval_judge = None
    if judge_settings.retrieval_judge_enabled:
        retrieval_judge = RetrievalJudge(
            api_key=settings.rag.api_key,
            model_name=settings.rag.model_name,
        )

    pipeline = JudgedRAGPipeline(
        retriever=retriever,
        generator=generator,
        articles=articles,
        groundedness_judge=groundedness_judge,
        judge_settings=judge_settings,
        retrieval_judge=retrieval_judge,
        top_k=settings.rag.top_k,
    )

    sep = "=" * 70
    results = []
    for i, question in enumerate(DEMO_QUERIES, start=1):
        log.info("Query %d/%d", i, len(DEMO_QUERIES))
        response = pipeline.query(question)

        action_label = {
            JudgeAction.ACCEPT: "ACCEPT",
            JudgeAction.REVISE: "REVISE",
            JudgeAction.REJECT: "REJECT",
        }[response.judge_action]

        print(f"\n{sep}")
        print(f"INTEGRATED QUERY {i}: {response.query}")
        print(sep)
        print("\n-- Retrieved Documents --")
        for source in response.sources:
            print(f"  #{source.rank} [PMID:{source.pmid}] {source.title[:70]}...")
        if response.retrieval_filtered:
            print(f"  (RetrievalJudge: {response.retrieval_dropped_count} documents removed)")

        print(f"\n-- Judge Decision: {action_label} (score: {response.judge_score}/100) --")
        if response.unsupported_claims:
            print("  Unsupported claims:")
            for claim in response.unsupported_claims:
                print(f"    - {claim}")

        if response.judge_action == JudgeAction.REVISE:
            print("\n-- Draft Answer --")
            print(response.draft_answer[:500])
            print("\n-- Revised Answer --")
        else:
            print("\n-- Answer --")
        print(response.final_answer)
        print(sep)

        results.append(
            {
                "query": response.query,
                "retriever": response.retriever,
                "model": response.model,
                "retrieved_docs": [
                    {
                        "rank": source.rank,
                        "pmid": source.pmid,
                        "title": source.title,
                        "score": round(source.score, 6),
                        "terms": source.terms,
                    }
                    for source in response.sources
                ],
                "draft_answer": response.draft_answer,
                "final_answer": response.final_answer,
                "answer": response.final_answer,
                "judge": {
                    "score": response.judge_score,
                    "action": response.judge_action.value,
                    "unsupported_claims": response.unsupported_claims,
                    "retrieval_filtered": response.retrieval_filtered,
                    "retrieval_dropped_count": response.retrieval_dropped_count,
                },
            }
        )

    os.makedirs("output", exist_ok=True)
    with open("output/rag_results.json", "w", encoding="utf-8") as fh:
        json.dump(
            {
                "metadata": {
                    "retriever": retriever.name,
                    "model": generator.model_name,
                    "top_k": settings.rag.top_k,
                    "improvements": [
                        "cross-encoder reranking (BAAI/bge-reranker-v2-m3)",
                        "groundedness judge validation",
                    ],
                    "judge_config": {
                        "enabled": judge_settings.enabled,
                        "retrieval_judge_enabled": judge_settings.retrieval_judge_enabled,
                        "accept_threshold": judge_settings.accept_threshold,
                        "revise_threshold": judge_settings.revise_threshold,
                        "max_unsupported_claims": judge_settings.max_unsupported_claims,
                    },
                },
                "results": results,
            },
            fh,
            ensure_ascii=False,
            indent=2,
        )
    log.info("Integrated results saved -> output/rag_results.json")
    return 0


# ------------------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Medical RAG System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python main.py pipeline    # Part 1: Fetch PubMed data\n"
            "  python main.py retrieval   # Part 2: Evaluate retrieval\n"
            "  python main.py rag         # Part 3: Integrated RAG demo\n"
            "  python main.py all         # Run all parts\n"
        ),
    )
    parser.add_argument(
        "command",
        choices=["pipeline", "retrieval", "rag", "all"],
        help="Part to run",
    )
    return parser


def main() -> int:
    parser = build_parser()
    if len(sys.argv) == 1:
        parser.print_help()
        return 0

    args = parser.parse_args()
    settings = get_settings()

    runners = {
        "pipeline": lambda: run_pipeline(settings),
        "retrieval": lambda: run_retrieval(settings),
        "rag": lambda: run_rag(settings),
    }

    if args.command == "all":
        for name, fn in runners.items():
            code = fn()
            if code != 0:
                get_logger("main").error("'%s' failed, stopping.", name)
                return code
        return 0

    return runners[args.command]()


if __name__ == "__main__":
    sys.exit(main())

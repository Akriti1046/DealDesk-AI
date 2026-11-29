#!/usr/bin/env python3
"""Run the DealDesk AI evaluation suite.

Executes the RAG chain over the 40-question evaluation set and produces
a JSON report with keyword coverage, citation rate, and latency metrics.

Usage:
    python scripts/evaluate.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import settings
from src.evaluation.evaluator import DealDeskEvaluator
from src.ingestion.vectorstore import DealDeskVectorStore
from structlog import get_logger

logger = get_logger(__name__)


def main() -> None:
    """Run evaluation and print summary metrics."""
    logger.info("Starting DealDesk evaluation")

    vector_store = DealDeskVectorStore(
        persist_directory=str(settings.vector_db_path),
        index_name=settings.vector_db_index_name,
        embedding_model=settings.openai_embedding_model,
        openai_api_key=settings.openai_api_key,
    )

    evaluator = DealDeskEvaluator(
        eval_set_path="./src/evaluation/eval_set.json",
        vector_store=vector_store,
    )

    report = evaluator.evaluate_all()
    summary = report["summary"]

    print("\n" + "=" * 50)
    print("📊 DealDesk AI Evaluation Report")
    print("=" * 50)
    print(f"Total Questions:     {summary['total_questions']}")
    print(f"Avg Keyword Coverage: {summary['avg_keyword_coverage'] * 100:.1f}%")
    print(f"Citation Rate:       {summary['citation_rate'] * 100:.1f}%")
    print(f"Avg Latency:         {summary['avg_latency_seconds']}s")
    print(f"Median Latency:      {summary['median_latency_seconds']}s")
    print("\nPer-Category Breakdown:")
    for cat, metrics in summary["category_metrics"].items():
        print(
            f"  {cat:15s} | Qs: {metrics['question_count']:2d} | "
            f"Coverage: {metrics['avg_keyword_coverage']*100:5.1f}% | "
            f"Citation: {metrics['citation_rate']*100:5.1f}%"
        )
    print(f"\nReport saved to: {evaluator.output_dir / 'evaluation_report.json'}")
    print("=" * 50 + "\n")


if __name__ == "__main__":
    main()
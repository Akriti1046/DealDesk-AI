"""Evaluation framework for DealDesk AI RAG answers.

Runs the RAG chain over an evaluation set and computes keyword coverage,
source citation presence, and per-category metrics to guide prompt and
retrieval iteration.
"""

from __future__ import annotations

import json
import statistics
from datetime import datetime
from pathlib import Path
from typing import Any

from src.config import settings
from src.retrieval.chain import DealDeskRAGChain
from src.retrieval.citations import extract_sources
from src.ingestion.vectorstore import DealDeskVectorStore
from structlog import get_logger

logger = get_logger(__name__)


class DealDeskEvaluator:
    """Evaluates RAG answer quality on a labeled question set."""

    def __init__(
        self,
        eval_set_path: str | Path,
        vector_store: DealDeskVectorStore,
        output_dir: str | Path = "./evaluation_results",
    ):
        self.eval_set_path = Path(eval_set_path)
        self.vector_store = vector_store
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.rag_chain = DealDeskRAGChain(vector_store=vector_store)

    def load_eval_set(self) -> list[dict[str, Any]]:
        """Load the evaluation set from JSON."""
        with open(self.eval_set_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data["evaluation_set"]

    def evaluate_single(self, item: dict[str, Any]) -> dict[str, Any]:
        """Evaluate a single question-answer pair.

        Computes:
        - Keyword coverage: percentage of expected keywords found in the answer.
        - Citation presence: whether at least one source is cited.
        - Latency: time to generate the answer.
        """
        question = item["question"]
        expected_keywords = item.get("expected_keywords", [])
        category = item.get("category", "uncategorized")

        import time

        start = time.time()
        result = self.rag_chain.invoke(question)
        latency = time.time() - start

        answer = result.get("answer", "")
        sources = result.get("sources", [])

        # Keyword coverage
        answer_lower = answer.lower()
        matched_keywords = [
            kw for kw in expected_keywords if kw.lower() in answer_lower
        ]
        keyword_coverage = (
            len(matched_keywords) / len(expected_keywords) if expected_keywords else 0.0
        )

        # Citation check
        has_citation = len(sources) > 0

        return {
            "id": item.get("id", "unknown"),
            "question": question,
            "category": category,
            "expected_keywords": expected_keywords,
            "matched_keywords": matched_keywords,
            "keyword_coverage": round(keyword_coverage, 3),
            "has_citation": has_citation,
            "sources_count": len(sources),
            "sources": sources,
            "answer": answer,
            "latency_seconds": round(latency, 3),
        }

    def evaluate_all(self) -> dict[str, Any]:
        """Run evaluation over the full question set.

        Returns:
            A dictionary with per-question results and aggregate metrics.
        """
        questions = self.load_eval_set()
        results: list[dict[str, Any]] = []

        logger.info("Starting evaluation", question_count=len(questions))

        for item in questions:
            result = self.evaluate_single(item)
            results.append(result)
            logger.info(
                "Evaluated question",
                id=result["id"],
                keyword_coverage=result["keyword_coverage"],
                has_citation=result["has_citation"],
            )

        # Aggregate metrics
        keyword_scores = [r["keyword_coverage"] for r in results]
        citation_rate = sum(1 for r in results if r["has_citation"]) / len(results)
        avg_latency = statistics.mean([r["latency_seconds"] for r in results])
        median_latency = statistics.median([r["latency_seconds"] for r in results])

        # Per-category breakdown
        categories: dict[str, list[dict[str, Any]]] = {}
        for r in results:
            cat = r["category"]
            categories.setdefault(cat, []).append(r)

        category_metrics = {}
        for cat, cat_results in categories.items():
            cat_scores = [r["keyword_coverage"] for r in cat_results]
            cat_citation = sum(1 for r in cat_results if r["has_citation"]) / len(cat_results)
            category_metrics[cat] = {
                "question_count": len(cat_results),
                "avg_keyword_coverage": round(statistics.mean(cat_scores), 3),
                "citation_rate": round(cat_citation, 3),
            }

        summary = {
            "total_questions": len(results),
            "avg_keyword_coverage": round(statistics.mean(keyword_scores), 3),
            "median_keyword_coverage": round(statistics.median(keyword_scores), 3),
            "citation_rate": round(citation_rate, 3),
            "avg_latency_seconds": round(avg_latency, 3),
            "median_latency_seconds": round(median_latency, 3),
            "category_metrics": category_metrics,
            "evaluated_at": datetime.utcnow().isoformat(),
        }

        report = {
            "summary": summary,
            "results": results,
        }

        # Save report
        report_path = self.output_dir / "evaluation_report.json"
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

        logger.info(
            "Evaluation complete",
            avg_keyword_coverage=summary["avg_keyword_coverage"],
            citation_rate=summary["citation_rate"],
            median_latency=summary["median_latency_seconds"],
            report_path=str(report_path),
        )

        return report
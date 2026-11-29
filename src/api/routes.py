"""FastAPI route handlers for DealDesk AI."""

from __future__ import annotations

import time
from typing import Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from sse_starlette.sse import EventSourceResponse

from src.api.schemas import (
    AnswerResponse,
    EvalRequest,
    EvalResponse,
    HealthResponse,
    QuestionRequest,
    SourceInfo,
)
from src.config import settings
from src.evaluation.evaluator import DealDeskEvaluator
from src.ingestion.vectorstore import DealDeskVectorStore
from src.retrieval.chain import DealDeskRAGChain
from structlog import get_logger

logger = get_logger(__name__)

router = APIRouter()

# Global application state (initialized in main.py)
rag_chain: Optional[DealDeskRAGChain] = None
vector_store: Optional[DealDeskVectorStore] = None


def init_app_state(vs: DealDeskVectorStore, chain: DealDeskRAGChain) -> None:
    """Initialize global route dependencies."""
    global vector_store, rag_chain
    vector_store = vs
    rag_chain = chain


@router.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Check API and vector store health."""
    return HealthResponse(
        status="healthy",
        version=settings.app_version,
        vector_store_loaded=vector_store is not None,
    )


@router.post("/ask", response_model=AnswerResponse, tags=["Query"])
async def ask_question(request: QuestionRequest, http_request: Request):
    """Ask a question and receive a grounded answer with citations.

    If `stream=true`, returns a Server-Sent Events stream of tokens.
    """
    if rag_chain is None:
        raise HTTPException(status_code=503, detail="RAG chain not initialized")

    start = time.time()

    if request.stream:
        return EventSourceResponse(
            _stream_answer(request.question, request.top_k or settings.top_k_documents)
        )

    # Override top_k if provided
    if request.top_k:
        rag_chain.top_k = request.top_k

    result = rag_chain.invoke(request.question)

    latency = time.time() - start

    sources = [
        SourceInfo(
            source=s.get("source", ""),
            filename=s.get("filename", ""),
            file_type=s.get("file_type", ""),
            chunk_index=s.get("chunk_index"),
            similarity_score=s.get("similarity_score"),
        )
        for s in result.get("sources", [])
    ]

    return AnswerResponse(
        answer=result.get("answer", ""),
        sources=sources,
        latency_seconds=round(latency, 3),
    )


async def _stream_answer(query: str, top_k: int):
    """Stream answer tokens as Server-Sent Events."""
    if rag_chain is None:
        yield {"event": "error", "data": "RAG chain not initialized"}
        return

    # Retrieve documents for context
    source_docs = vector_store.similarity_search(query, k=top_k) if vector_store else []
    from src.retrieval.citations import extract_sources
    sources = extract_sources(source_docs)

    # Stream tokens
    async for event_type, data in rag_chain.astream(query):
        if event_type == "token":
            yield {"event": "token", "data": data}
        elif event_type == "sources":
            yield {
                "event": "sources",
                "data": {
                    "sources": [
                        {
                            "source": s.get("source", ""),
                            "filename": s.get("filename", ""),
                            "file_type": s.get("file_type", ""),
                            "chunk_index": s.get("chunk_index"),
                            "similarity_score": s.get("similarity_score"),
                        }
                        for s in data
                    ]
                },
            }
        elif event_type == "done":
            yield {"event": "done", "data": data}


@router.post("/evaluate", response_model=EvalResponse, tags=["Evaluation"])
async def run_evaluation(request: EvalRequest):
    """Run the RAG evaluation suite on the question set."""
    if vector_store is None:
        raise HTTPException(status_code=503, detail="Vector store not initialized")

    evaluator = DealDeskEvaluator(
        eval_set_path=request.eval_set_path,
        vector_store=vector_store,
    )
    report = evaluator.evaluate_all()

    return EvalResponse(
        summary=report["summary"],
        report_path=str(evaluator.output_dir / "evaluation_report.json"),
    )


@router.get("/documents", tags=["Documents"])
async def list_indexed_documents():
    """List documents currently in the vector store (metadata only)."""
    if vector_store is None:
        raise HTTPException(status_code=503, detail="Vector store not initialized")

    # Return index info
    return {
        "index_path": str(vector_store.index_path),
        "index_exists": vector_store.index_path.exists(),
        "embedding_model": vector_store.embedding_model,
    }
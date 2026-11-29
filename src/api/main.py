"""DealDesk AI FastAPI application entry point.

Initializes the vector store, RAG chain, and route handlers, then serves
the application via Uvicorn.
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from structlog import get_logger

from src.api.routes import init_app_state, router
from src.config import settings
from src.ingestion.vectorstore import DealDeskVectorStore
from src.retrieval.chain import DealDeskRAGChain

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan: initialize resources on startup, cleanup on shutdown."""
    logger.info("Starting DealDesk AI API", version=settings.app_version)

    # Initialize vector store
    vs = DealDeskVectorStore(
        persist_directory=str(settings.vector_db_path),
        index_name=settings.vector_db_index_name,
        embedding_model=settings.openai_embedding_model,
        openai_api_key=settings.openai_api_key,
    )

    # Try to load existing index; if not found, log a warning
    try:
        vs.load()
        logger.info("Vector store index loaded")
    except FileNotFoundError:
        logger.warning(
            "No existing vector store index found. "
            "Run `python scripts/ingest.py` to create one before querying."
        )

    # Initialize RAG chain
    chain = DealDeskRAGChain(
        vector_store=vs,
        model_name=settings.openai_model_name,
        temperature=settings.openai_temperature,
        max_tokens=settings.openai_max_tokens,
        top_k=settings.top_k_documents,
    )

    # Inject into routes
    init_app_state(vs, chain)

    logger.info("DealDesk AI API ready")
    yield

    logger.info("Shutting down DealDesk AI API")


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="DealDesk AI",
        description="RAG Copilot for Sales Teams - Product, Pricing & Case Study QA",
        version=settings.app_version,
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    # CORS middleware for Streamlit frontend
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(router, prefix="/api/v1")

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "src.api.main:app",
        host=settings.fapi_host,
        port=settings.fapi_port,
        reload=settings.environment == "development",
        workers=settings.fapi_workers,
    )
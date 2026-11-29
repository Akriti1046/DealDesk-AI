#!/usr/bin/env python3
"""Document ingestion script for DealDesk AI.

Loads sales documents from the data directory, splits them into chunks,
embeds them with OpenAI, and indexes them into FAISS for retrieval.

Usage:
    python scripts/ingest.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure src is importable
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import settings
from src.ingestion.loader import DealDeskDocumentLoader
from src.ingestion.splitter import DealDeskTextSplitter
from src.ingestion.vectorstore import DealDeskVectorStore
from structlog import get_logger

logger = get_logger(__name__)


def main() -> None:
    """Run the full ingestion pipeline."""
    logger.info("Starting DealDesk ingestion pipeline")

    # 1. Load documents
    loader = DealDeskDocumentLoader(data_dir="./data")
    documents = loader.load()
    logger.info("Documents loaded", count=len(documents))

    # 2. Split into chunks
    splitter = DealDeskTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    chunks = splitter.split_documents(documents)
    logger.info("Documents split into chunks", chunk_count=len(chunks))

    # 3. Create vector store index
    vector_store = DealDeskVectorStore(
        persist_directory=str(settings.vector_db_path),
        index_name=settings.vector_db_index_name,
        embedding_model=settings.openai_embedding_model,
        openai_api_key=settings.openai_api_key,
    )
    vector_store.create_from_documents(chunks)

    logger.info(
        "Ingestion complete",
        index_path=str(vector_store.index_path),
        chunks_indexed=len(chunks),
    )
    print(f"\n✅ Ingestion complete! Indexed {len(chunks)} chunks to {vector_store.index_path}")


if __name__ == "__main__":
    main()
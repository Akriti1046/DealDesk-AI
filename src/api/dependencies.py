"""FastAPI dependency injection for DealDesk AI.

Provides reusable dependencies for route handlers.
"""

from __future__ import annotations

from typing import Optional

from src.api.routes import rag_chain, vector_store


def get_rag_chain():
    """Return the global RAG chain instance."""
    if rag_chain is None:
        raise RuntimeError("RAG chain not initialized")
    return rag_chain


def get_vector_store():
    """Return the global vector store instance."""
    if vector_store is None:
        raise RuntimeError("Vector store not initialized")
    return vector_store
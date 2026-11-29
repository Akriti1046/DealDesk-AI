"""DealDesk AI - RAG Copilot for Sales Teams.

A production-ready Retrieval-Augmented Generation (RAG) assistant that answers
product, pricing, and case-study questions over sales documents with source
citations for every answer.

Modules:
    config: Application configuration and settings.
    ingestion: Document loading, splitting, and vector indexing.
    retrieval: RAG chain, citation extraction, and prompt templates.
    evaluation: Evaluation framework for answer quality.
    api: FastAPI backend with streaming responses.
    ui: Streamlit frontend for user interaction.
"""

__version__ = "1.0.0"
__author__ = "DealDesk AI Team"
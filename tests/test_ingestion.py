"""Unit tests for the DealDesk ingestion pipeline."""

from __future__ import annotations

from langchain_core.documents import Document

from src.ingestion.splitter import DealDeskTextSplitter


def test_split_preserves_metadata():
    """Chunking should preserve source metadata on each chunk."""
    docs = [
        Document(
            page_content="This is a test document about sales pricing. " * 20,
            metadata={"source": "test.pdf", "file_type": "pdf"},
        )
    ]

    splitter = DealDeskTextSplitter(chunk_size=100, chunk_overlap=10)
    chunks = splitter.split_documents(docs)

    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.metadata.get("source") == "test.pdf"
        assert "chunk_index" in chunk.metadata
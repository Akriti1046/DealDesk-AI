"""Unit tests for the DealDesk RAG retrieval chain."""

from __future__ import annotations

from typing import List

from langchain_core.documents import Document

from src.retrieval.citations import extract_sources, format_citation


def test_extract_sources_deduplicates():
    """Sources should be deduplicated by source+chunk_index."""
    docs: List[Document] = [
        Document(
            page_content="content A",
            metadata={"source": "file1.pdf", "file_type": "pdf", "chunk_index": 0},
        ),
        Document(
            page_content="content B",
            metadata={"source": "file1.pdf", "file_type": "pdf", "chunk_index": 0},
        ),
        Document(
            page_content="content C",
            metadata={"source": "file2.pdf", "file_type": "pdf", "chunk_index": 1},
        ),
    ]

    sources = extract_sources(docs)
    assert len(sources) == 2
    assert sources[0]["filename"] == "file1.pdf"
    assert sources[1]["filename"] == "file2.pdf"


def test_format_citation():
    """Citation should format as [Source: filename]."""
    src = {"filename": "pricing_guide.pdf", "source": "/path/to/pricing_guide.pdf"}
    assert format_citation(src) == "[Source: pricing_guide.pdf]"
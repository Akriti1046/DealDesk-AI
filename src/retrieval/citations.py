"""Source citation extraction for DealDesk AI.

Extracts and formats source metadata from retrieved documents so every answer
can be traced back to the original sales collateral.
"""

from __future__ import annotations

from typing import List

from langchain_core.documents import Document


def extract_sources(documents: List[Document]) -> List[dict]:
    """Extract unique source metadata from a list of documents.

    Args:
        documents: Retrieved documents with source metadata.

    Returns:
        A list of dictionaries containing source filename, file type, and
        an optional chunk index for precise citation.
    """
    sources: list[dict] = []
    seen: set[str] = set()

    for doc in documents:
        source = doc.metadata.get("source", "unknown")
        file_type = doc.metadata.get("file_type", "unknown")
        chunk_index = doc.metadata.get("chunk_index", None)

        # Create a unique key to deduplicate sources
        unique_key = f"{source}#{chunk_index}" if chunk_index is not None else source

        if unique_key in seen:
            continue
        seen.add(unique_key)

        sources.append(
            {
                "source": source,
                "filename": source.split("/")[-1] if "/" in source else source,
                "file_type": file_type,
                "chunk_index": chunk_index,
                "similarity_score": doc.metadata.get("similarity_score"),
            }
        )

    return sources


def format_citation(source: dict) -> str:
    """Format a single source dictionary into a citation string.

    Args:
        source: Source metadata dictionary.

    Returns:
        A formatted citation string like [Source: product_sheet.pdf].
    """
    filename = source.get("filename", source.get("source", "unknown"))
    return f"[Source: {filename}]"


def format_all_citations(sources: List[dict]) -> str:
    """Format all sources into a markdown 'Sources' section.

    Args:
        sources: List of source metadata dictionaries.

    Returns:
        A markdown-formatted sources section.
    """
    if not sources:
        return ""

    lines = ["", "---", "**Sources:**"]
    for src in sources:
        citation = format_citation(src)
        lines.append(f"- {citation}")
    return "\n".join(lines)
"""Document text splitter for DealDesk AI.

Splits loaded documents into overlapping chunks optimized for semantic
retrieval and LLM context windows.
"""

from __future__ import annotations

from typing import List

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from structlog import get_logger

logger = get_logger(__name__)


class DealDeskTextSplitter:
    """Splits documents into chunks using recursive character splitting."""

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        separators: List[str] | None = None,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or ["\n\n", "\n", " ", ""]
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=self.separators,
            length_function=len,
        )

    def split_documents(self, documents: List[Document]) -> List[Document]:
        """Split documents into overlapping chunks.

        Preserves source metadata on each chunk so citations can point back
        to the original document.

        Args:
            documents: List of LangChain Document objects to split.

        Returns:
            List of chunked Document objects with preserved metadata.
        """
        logger.info(
            "Splitting documents",
            input_count=len(documents),
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )

        chunks = self._splitter.split_documents(documents)

        # Enrich chunk metadata with chunk index for citation precision
        for idx, chunk in enumerate(chunks):
            chunk.metadata["chunk_index"] = idx
            # Ensure source is always present
            if "source" not in chunk.metadata:
                chunk.metadata["source"] = "unknown"

        logger.info("Documents split", output_count=len(chunks))
        return chunks
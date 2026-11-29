"""Document loader for DealDesk AI.

Supports loading text, markdown, PDF, and DOCX files from a directory.
Each document is tagged with metadata (source file, file type) for citation
traceability in the RAG pipeline.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from langchain_community.document_loaders import (
    DirectoryLoader,
    TextLoader,
    UnstructuredMarkdownLoader,
    UnstructuredPDFLoader,
    UnstructuredWordDocumentLoader,
)
from langchain_core.documents import Document
from structlog import get_logger

logger = get_logger(__name__)


class DealDeskDocumentLoader:
    """Loads sales documents from a directory into LangChain Document objects."""

    # Mapping of file extensions to LangChain loader classes
    LOADER_MAP: dict[str, type] = {
        ".txt": TextLoader,
        ".md": UnstructuredMarkdownLoader,
        ".markdown": UnstructuredMarkdownLoader,
        ".pdf": UnstructuredPDFLoader,
        ".docx": UnstructuredWordDocumentLoader,
        ".doc": UnstructuredWordDocumentLoader,
    }

    def __init__(self, data_dir: str | Path):
        self.data_dir = Path(data_dir)
        if not self.data_dir.exists():
            raise FileNotFoundError(f"Data directory not found: {self.data_dir}")

    def load(self) -> List[Document]:
        """Load all supported documents from the data directory.

        Returns:
            List of LangChain Document objects with source metadata attached.

        Raises:
            ValueError: If no supported documents are found.
        """
        documents: List[Document] = []
        supported_extensions = ", ".join(self.LOADER_MAP.keys())
        logger.info(
            "Loading documents",
            data_dir=str(self.data_dir),
            supported_extensions=supported_extensions,
        )

        for ext, loader_cls in self.LOADER_MAP.items():
            try:
                loader = DirectoryLoader(
                    str(self.data_dir),
                    glob=f"**/*{ext}",
                    loader_cls=loader_cls,
                    show_progress=True,
                    use_multithreading=True,
                )
                docs = loader.load()
                for doc in docs:
                    # Ensure source metadata is present for citations
                    if "source" not in doc.metadata:
                        doc.metadata["source"] = doc.metadata.get(
                            "file_path", str(self.data_dir)
                    )
                    doc.metadata["file_type"] = ext.lstrip(".")
                documents.extend(docs)
                logger.info("Loaded documents", extension=ext, count=len(docs))
            except Exception as exc:
                # Log but continue—one file type failing shouldn't block ingestion
                logger.warning(
                    "Failed to load documents",
                    extension=ext,
                    error=str(exc),
                )

        if not documents:
            raise ValueError(
                f"No supported documents found in {self.data_dir}. "
                f"Supported extensions: {supported_extensions}"
            )

        logger.info("Total documents loaded", count=len(documents))
        return documents

    def load_single_file(self, file_path: str | Path) -> Document:
        """Load a single document file.

        Args:
            file_path: Path to the document file.

        Returns:
            A LangChain Document object with source metadata.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the file extension is not supported.
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        ext = path.suffix.lower()
        if ext not in self.LOADER_MAP:
            raise ValueError(
                f"Unsupported file extension: {ext}. "
                f"Supported: {list(self.LOADER_MAP.keys())}"
            )

        loader_cls = self.LOADER_MAP[ext]
        loader = loader_cls(str(path))
        docs = loader.load()
        if not docs:
            raise ValueError(f"No content extracted from {path}")

        doc = docs[0]
        doc.metadata["source"] = str(path)
        doc.metadata["file_type"] = ext.lstrip(".")
        logger.info("Loaded single file", file=str(path), file_type=ext)
        return doc
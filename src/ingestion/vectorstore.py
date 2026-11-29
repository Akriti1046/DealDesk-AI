"""FAISS vector store management for DealDesk AI.

Handles creating, persisting, loading, and querying a FAISS vector index
over embedded document chunks.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from structlog import get_logger

logger = get_logger(__name__)


class DealDeskVectorStore:
    """Wrapper around FAISS for document embedding and similarity search."""

    def __init__(
        self,
        persist_directory: str | Path,
        index_name: str = "dealdesk_index",
        embedding_model: str = "text-embedding-ada-002",
        openai_api_key: str | None = None,
    ):
        self.persist_directory = Path(persist_directory)
        self.index_name = index_name
        self.embedding_model = embedding_model
        self.openai_api_key = openai_api_key
        self._embeddings: Optional[OpenAIEmbeddings] = None
        self._vectorstore: Optional[FAISS] = None

        # Ensure persist directory exists
        self.persist_directory.mkdir(parents=True, exist_ok=True)

    @property
    def embeddings(self) -> OpenAIEmbeddings:
        """Lazily initialize the OpenAI embeddings model."""
        if self._embeddings is None:
            self._embeddings = OpenAIEmbeddings(
                model=self.embedding_model,
                openai_api_key=self.openai_api_key,
            )
            logger.info("Initialized embeddings", model=self.embedding_model)
        return self._embeddings

    @property
    def index_path(self) -> Path:
        """Return the path to the FAISS index file."""
        return self.persist_directory / f"{self.index_name}.faiss"

    @property
    def pkl_path(self) -> Path:
        """Return the path to the FAISS pickle metadata file."""
        return self.persist_directory / f"{self.index_name}.pkl"

    def create_from_documents(self, documents: List[Document]) -> FAISS:
        """Build a FAISS index from a list of Document objects.

        Args:
            documents: List of chunked Document objects to index.

        Returns:
            The created FAISS vector store.
        """
        if not documents:
            raise ValueError("Cannot create vector store from empty document list")

        logger.info(
            "Creating FAISS index",
            document_count=len(documents),
            index_path=str(self.index_path),
        )

        self._vectorstore = FAISS.from_documents(
            documents=documents,
            embedding=self.embeddings,
        )
        self.persist()
        logger.info("FAISS index created and persisted")
        return self._vectorstore

    def load(self) -> FAISS:
        """Load an existing FAISS index from disk.

        Returns:
            The loaded FAISS vector store.

        Raises:
            FileNotFoundError: If the index files do not exist.
        """
        if not self.index_path.exists() or not self.pkl_path.exists():
            raise FileNotFoundError(
                f"FAISS index not found at {self.persist_directory}. "
                "Run ingestion first to create the index."
            )

        logger.info("Loading FAISS index", index_path=str(self.index_path))
        self._vectorstore = FAISS.load_local(
            folder_path=str(self.persist_directory),
            index_name=self.index_name,
            embeddings=self.embeddings,
            allow_dangerous_deserialization=True,
        )
        logger.info("FAISS index loaded successfully")
        return self._vectorstore

    def persist(self) -> None:
        """Persist the current FAISS index to disk."""
        if self._vectorstore is None:
            raise RuntimeError("No vector store to persist. Create or load one first.")
        self._vectorstore.save_local(
            folder_path=str(self.persist_directory),
            index_name=self.index_name,
        )
        logger.info("FAISS index persisted", path=str(self.persist_directory))

    def similarity_search(
        self, query: str, k: int = 5
    ) -> List[Document]:
        """Perform similarity search for a query string.

        Args:
            query: The user's natural language query.
            k: Number of top documents to retrieve.

        Returns:
            List of Document objects most relevant to the query, with scores
            stored in metadata under 'similarity_score'.
        """
        if self._vectorstore is None:
            self.load()

        docs_with_scores = self._vectorstore.similarity_search_with_score(
            query=query, k=k
        )

        results: List[Document] = []
        for doc, score in docs_with_scores:
            doc.metadata["similarity_score"] = float(score)
            results.append(doc)

        logger.info(
            "Similarity search performed",
            query=query[:100],
            k=k,
            results_count=len(results),
        )
        return results

    def as_retriever(self, k: int = 5):
        """Return the vector store as a LangChain retriever object.

        Useful for integration with LangChain retrieval chains.

        Args:
            k: Number of documents to retrieve.

        Returns:
            A LangChain VectorStoreRetriever.
        """
        if self._vectorstore is None:
            self.load()
        return self._vectorstore.as_retriever(search_kwargs={"k": k})
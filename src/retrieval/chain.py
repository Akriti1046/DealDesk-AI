"""RAG chain for DealDesk AI.

Combines the FAISS vector store, LLM, and prompt templates to generate
grounded answers with source citations. Supports both synchronous and
streaming response modes.
"""

from __future__ import annotations

from typing import List, Optional

from langchain.chains import RetrievalQA
from langchain.callbacks.streaming_stdout import StreamingStdOutCallbackHandler
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from structlog import get_logger

from src.config import settings
from src.citations import extract_sources, format_all_citations
from src.ingestion.vectorstore import DealDeskVectorStore
from src.prompts import RAG_SYSTEM_PROMPT

logger = get_logger(__name__)


class DealDeskRAGChain:
    """RAG chain that retrieves documents and generates cited answers.

    Attributes:
        vector_store: The FAISS vector store for document retrieval.
        llm: The chat model for answer generation.
        retriever: LangChain retriever built from the vector store.
    """

    def __init__(
        self,
        vector_store: DealDeskVectorStore,
        model_name: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        top_k: int | None = None,
    ):
        self.vector_store = vector_store
        self.model_name = model_name or settings.openai_model_name
        self.temperature = temperature if temperature is not None else settings.openai_temperature
        self.max_tokens = max_tokens or settings.openai_max_tokens
        self.top_k = top_k or settings.top_k_documents
        self._llm: Optional[ChatOpenAI] = None
        self._chain: Optional[RetrievalQA] = None

        self._initialize_chain()

    @property
    def llm(self) -> ChatOpenAI:
        """Lazily initialize the ChatOpenAI model."""
        if self._llm is None:
            self._llm = ChatOpenAI(
                model_name=self.model_name,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                openai_api_key=settings.openai_api_key,
                openai_api_base=settings.openai_api_base,
                streaming=True,
            )
            logger.info(
                "Initialized LLM",
                model=self.model_name,
                temperature=self.temperature,
            )
        return self._llm

    def _initialize_chain(self) -> None:
        """Build the LangChain RetrievalQA chain."""
        prompt = PromptTemplate(
            input_variables=["context", "question"],
            template=RAG_SYSTEM_PROMPT,
        )

        retriever = self.vector_store.as_retriever(k=self.top_k)

        self._chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=retriever,
            chain_type_kwargs={"prompt": prompt},
            return_source_documents=True,
        )
        logger.info("RAG chain initialized", top_k=self.top_k)

    def invoke(self, query: str) -> dict:
        """Generate a grounded answer for a query (synchronous).

        Args:
            query: The user's natural language question.

        Returns:
            A dictionary with keys:
                - answer: The generated answer text with citations.
                - sources: List of source metadata dictionaries.
                - source_documents: Raw retrieved Document objects.
        """
        logger.info("Processing query", query=query[:100])

        result = self._chain.invoke({"query": query})

        answer = result.get("result", "")
        source_docs: List[Document] = result.get("source_documents", [])

        # Ensure citations are appended if not already present
        sources = extract_sources(source_docs)
        citation_section = format_all_citations(sources)

        if citation_section and citation_section not in answer:
            answer = f"{answer}\n{citation_section}"

        logger.info(
            "Query processed",
            answer_length=len(answer),
            sources_count=len(sources),
        )

        return {
            "answer": answer,
            "sources": sources,
            "source_documents": source_docs,
        }

    async def astream(self, query: str):
        """Generate a grounded answer with token streaming (async).

        Yields:
            Tuples of (event_type, data) where event_type is one of:
            - "token": A streamed text token.
            - "sources": Final source metadata.
            - "done": Completion signal.
        """
        logger.info("Streaming query", query=query[:100])

        # Retrieve documents first
        source_docs = self.vector_store.similarity_search(query, k=self.top_k)
        sources = extract_sources(source_docs)

        # Build context string from retrieved documents
        context_parts = []
        for doc in source_docs:
            src = doc.metadata.get("source", "unknown").split("/")[-1]
            context_parts.append(f"[Source: {src}]\n{doc.page_content}")
        context = "\n\n---\n\n".join(context_parts)

        # Format the prompt
        prompt_value = RAG_SYSTEM_PROMPT.format(context=context, question=query)

        # Stream tokens from the LLM
        full_answer = ""
        async for chunk in self.llm.astream(prompt_value):
            token = chunk.content
            full_answer += token
            yield ("token", token)

        # Append citation section
        citation_section = format_all_citations(sources)
        if citation_section:
            full_answer += f"\n{citation_section}"
            yield ("sources", sources)

        yield ("done", {"answer": full_answer, "sources": sources})
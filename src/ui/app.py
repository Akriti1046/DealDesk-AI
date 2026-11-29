"""Streamlit frontend for DealDesk AI.

A chat-style interface for sales teams to ask product, pricing, and
case-study questions. Displays answers with source citations and response
latency.
"""

from __future__ import annotations

import os
import sys
import time
from typing import List, Dict, Any

import streamlit as st

# Ensure src is on the path so we can import DealDesk modules
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.config import settings
from src.ingestion.vectorstore import DealDeskVectorStore
from src.retrieval.chain import DealDeskRAGChain


# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="DealDesk AI",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1f2937;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #6b7280;
        margin-bottom: 2rem;
    }
    .chat-message {
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
        border: 1px solid #e5e7eb;
    }
    .user-message {
        background-color: #eff6ff;
        border-left: 4px solid #3b82f6;
    }
    .assistant-message {
        background-color: #f0fdf4;
        border-left: 4px solid #10b981;
    }
    .source-box {
        font-size: 0.85rem;
        color: #6b7280;
        margin-top: 0.5rem;
        padding: 0.5rem;
        background-color: #f9fafb;
        border-radius: 0.25rem;
    }
    .metric-card {
        background-color: #ffffff;
        border: 1px solid #e5e7eb;
        border-radius: 0.5rem;
        padding: 1rem;
        text-align: center;
    }
    .metric-value {
        font-size: 1.5rem;
        font-weight: 700;
        color: #1f2937;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #6b7280;
    }
# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    top_k = st.slider(
        "Documents to retrieve",
        min_value=1,
        max_value=20,
        value=settings.top_k_documents,
        help="Number of document chunks to retrieve per question",
    )
    temperature = st.slider(
        "LLM temperature",
        min_value=0.0,
        max_value=1.0,
        value=settings.openai_temperature,
        step=0.1,
        help="Controls randomness in answer generation",
    )
    st.divider()
    st.markdown("## 📊 Stats")
    if st.session_state.initialized and st.session_state.rag_chain:
        st.metric("Model", settings.openai_model_name)
        st.metric("Embeddings", settings.openai_embedding_model)
        st.metric("Top-K", top_k)
    st.divider()
    st.markdown("## 🔗 Links")
    st.markdown("- [API Docs](/docs)")
    st.markdown("- [GitHub Repository](https://github.com/yourusername/dealdesk-ai)")

# ---------------------------------------------------------------------------
# Main header
# ---------------------------------------------------------------------------
st.markdown('<div class="main-header">🤖 DealDesk AI</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">RAG Copilot for Sales Teams — Product, Pricing & Case Study QA</div>',
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Initialize backend
# ---------------------------------------------------------------------------
if not initialize_backend():
    st.stop()

# ---------------------------------------------------------------------------
# Display chat history
# ---------------------------------------------------------------------------
for message in st.session_state.messages:
    role = message["role"]
    with st.chat_message(role):
        st.markdown(message["content"], unsafe_allow_html=True)
        if role == "assistant" and "sources" in message:
            st.markdown(
                format_sources(message["sources"]),
                unsafe_allow_html=True,
            )
        if role == "assistant" and "latency" in message:
            st.caption(f"⏱️ Latency: {message['latency']}s")

# ---------------------------------------------------------------------------
# Chat input
# ---------------------------------------------------------------------------
if prompt := st.chat_input("Ask about products, pricing, or case studies..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        full_response = ""

        try:
            start_time = time.time()
            st.session_state.rag_chain.top_k = top_k
            st.session_state.rag_chain.temperature = temperature

            for event_type, data in st.session_state.rag_chain.astream(prompt):
                if event_type == "token":
                    full_response += data
                    message_placeholder.markdown(full_response + "▌")
                elif event_type == "sources":
                    sources = data
                elif event_type == "done":
                    full_response = data.get("answer", full_response)
                    sources = data.get("sources", [])

            latency = round(time.time() - start_time, 2)
            message_placeholder.markdown(full_response)
            st.markdown(format_sources(sources), unsafe_allow_html=True)
            st.caption(f"⏱️ Latency: {latency}s")

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": full_response,
                    "sources": sources,
                    "latency": latency,
                }
            )

        except Exception as exc:
            st.error(f"Error generating answer: {exc}")
            st.session_state.messages.append(
                {"role": "assistant", "content": f"Error: {exc}"}
            )

# ---------------------------------------------------------------------------
# Clear chat button
# ---------------------------------------------------------------------------
if st.session_state.messages:
    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.rerun()
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Session state initialization
# ---------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages: List[Dict[str, Any]] = []

if "rag_chain" not in st.session_state:
    st.session_state.rag_chain: DealDeskRAGChain | None = None

if "vector_store" not in st.session_state:
    st.session_state.vector_store: DealDeskVectorStore | None = None

if "initialized" not in st.session_state:
    st.session_state.initialized = False


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def initialize_backend() -> bool:
    """Initialize the vector store and RAG chain once per session."""
    if st.session_state.initialized:
        return True

    try:
        with st.spinner("Initializing DealDesk AI backend..."):
            vs = DealDeskVectorStore(
                persist_directory=str(settings.vector_db_path),
                index_name=settings.vector_db_index_name,
                embedding_model=settings.openai_embedding_model,
                openai_api_key=settings.openai_api_key,
            )
            vs.load()

            chain = DealDeskRAGChain(
                vector_store=vs,
                model_name=settings.openai_model_name,
                temperature=settings.openai_temperature,
                max_tokens=settings.openai_max_tokens,
                top_k=settings.top_k_documents,
            )

        st.session_state.vector_store = vs
        st.session_state.rag_chain = chain
        st.session_state.initialized = True
        return True
    except FileNotFoundError:
        st.error(
            "Vector store index not found. Please run the ingestion script first:\n"
            "`python scripts/ingest.py`"
        )
        return False
    except Exception as exc:
        st.error(f"Failed to initialize backend: {exc}")
        return False


def format_sources(sources: List[dict]) -> str:
    """Format source list into markdown."""
    if not sources:
        return ""
    lines = ["", "---", "**Sources:**"]
    for src in sources:
        filename = src.get("filename", src.get("source", "unknown"))
        lines.append(f"- [Source: {filename}]")
    return "\n".join(lines)
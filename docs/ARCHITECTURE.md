# DealDesk AI Architecture

## Overview

DealDesk AI is a Retrieval-Augmented Generation (RAG) copilot for B2B sales teams.
It answers product, pricing, and case-study questions over sales documents with
source citations for every answer.

## High-Level Architecture

```
┌─────────────┐      ┌──────────────┐      ┌─────────────┐
│  Streamlit  │─────▶│   FastAPI    │─────▶│  LangChain  │
│     UI      │      │   Backend    │      │   RAG       │
└─────────────┘      └──────────────┘      └──────┬──────┘
                                                   │
                            ┌──────────────────────┴──────────────────────┐
                            ▼                                             ▼
                    ┌──────────────┐                              ┌──────────────┐
                    │   FAISS      │                              │   OpenAI     │
                    │ Vector Store │◀────────────────────────────▶│   GPT-3.5    │
                    │   (Embedding)│        Chat Completion       │  Embeddings  │
                    └──────────────┘                              └──────────────┘
```

## Components

### 1. Data Ingestion Pipeline (`src/ingestion/`)
- **Loader**: Loads `.txt`, `.md`, `.pdf`, `.docx` files from `./data`
- **Splitter**: Recursive character splitting into overlapping chunks (500 chars, 50 overlap)
- **Vector Store**: FAISS index with OpenAI `text-embedding-ada-002` embeddings

### 2. Retrieval Layer (`src/retrieval/`)
- **RAG Chain**: LangChain `RetrievalQA` with `stuff` chain type
- **Prompts**: System prompt enforces grounding and citation format
- **Citations**: Extracts source metadata from retrieved documents for traceability

### 3. API Layer (`src/api/`)
- **FastAPI**: REST endpoints with automatic OpenAPI docs
- **Streaming**: Server-Sent Events for real-time token streaming
- **Schemas**: Pydantic models for request/response validation

### 4. Frontend (`src/ui/`)
- **Streamlit**: Chat-style interface with message history
- **Configuration**: Sidebar sliders for top-K and temperature

### 5. Evaluation (`src/evaluation/`)
- **Eval Set**: 40 questions across pricing, product, and case-study categories
- **Metrics**: Keyword coverage, citation rate, latency, per-category breakdown

## Data Flow

1. **Ingestion**: Documents → Loader → Splitter → Embeddings → FAISS Index
2. **Query**: User Question → FAISS Similarity Search → Top-K Documents
3. **Generation**: Context + Question → LLM Prompt → Answer with Citations
4. **Streaming**: Tokens streamed via SSE to Streamlit UI

## Configuration

All settings are managed via `src/config.py` using Pydantic Settings and
loaded from `.env` file. See `.env.example` for required variables.

## Deployment

- **Local**: `docker-compose up`
- **Azure**: Container Apps with Bicep infrastructure (`azure/`)
- **CI/CD**: Build Docker images, push to ACR, deploy to Container Apps
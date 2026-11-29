# 🤖 DealDesk AI — RAG Copilot for Sales Teams

> A production-ready Retrieval-Augmented Generation (RAG) assistant that answers
> product, pricing, and case-study questions over sales documents with **source
> citations for every answer**.

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://python.org)
[![LangChain](https://img.shields.io/badge/langchain-0.1.0-orange.svg)](https://langchain.com)
[![FAISS](https://img.shields.io/badge/vector_store-FAISS-blue.svg)](https://github.com/facebookresearch/faiss)
[![FastAPI](https://img.shields.io/badge/api-FastAPI-green.svg)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/ui-Streamlit-pink.svg)](https://streamlit.io)
[![Azure](https://img.shields.io/badge/deployment-Azure-0089D2.svg)](https://azure.microsoft.com)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

---

## 📌 The Problem

Sales teams waste hours hunting through product sheets, pricing guides, and case
studies to answer prospect questions. DealDesk AI gives them an instant,
grounded Q&A copilot that retrieves the right document snippets and cites the
exact source for every claim — so reps can respond faster and close deals with
confidence.

---

## 🚀 Key Features

| Feature | Description |
|---------|-------------|
| **📄 Source Citations** | Every answer is grounded in retrieved documents with `[Source: filename]` citations |
| **🔍 FAISS Vector Search** | Embedding-based semantic retrieval over 40+ sales documents |
| **💬 Streaming Responses** | FastAPI backend streams LLM tokens in real-time via Server-Sent Events |
| **🖥️ Streamlit UI** | Chat-style interface for sales reps with adjustable retrieval settings |
| **🧪 Evaluation Suite** | 40-question test set with keyword coverage, citation rate, and latency metrics |
| **☁️ Azure Ready** | Docker + Bicep templates for deployment on Azure Container Apps |
| **📉 Cost Efficient** | ~₹0.50 per query, ~3s median latency |

---

## 🏗️ Architecture

```
### Data Flow

1. **Ingestion**: Documents → Loader → Text Splitter → OpenAI Embeddings → FAISS Index
2. **Retrieval**: User Question → FAISS Similarity Search → Top-K Chunks
3. **Generation**: Context + Question → LLM Prompt → Answer with Citations
4. **Streaming**: Tokens streamed via SSE to Streamlit UI

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|------------|
| Language | Python 3.11 |
| LLM Framework | LangChain |
| Embeddings | OpenAI `text-embedding-ada-002` |
| Vector Store | FAISS (Facebook AI Similarity Search) |
| LLM | GPT-3.5-turbo |
| API | FastAPI + Uvicorn |
| Frontend | Streamlit |
| Infrastructure | Docker, Docker Compose, Azure Container Apps, Bicep |
| Testing | Pytest |

---

## 📂 Project Structure

```
dealdesk-ai/
├── README.md                      # This file
├── requirements.txt               # Python dependencies
├── .env.example                   # Environment variable template
├── .gitignore                     # Git ignore rules
├── docker-compose.yml             # Multi-container orchestration
├── Dockerfile                     # API container image
├── Dockerfile.ui                  # Streamlit container image
├── data/                          # Source sales documents (.txt, .pdf, .docx)
├── src/
│   ├── __init__.py
│   ├── config.py                  # Pydantic settings management
│   ├── ingestion/                 # Document loading, splitting, FAISS indexing
│   │   ├── loader.py
│   │   ├── splitter.py
│   │   └── vectorstore.py
│   ├── retrieval/                 # RAG chain, citations, prompts
│   │   ├── chain.py
│   │   ├── citations.py
│   │   └── prompts.py
│   ├── evaluation/                # 40-question eval set + evaluator
│   │   ├── eval_set.json
│   │   └── evaluator.py
│   ├── api/                       # FastAPI backend
│   │   ├── main.py
│   │   ├── routes.py
│   │   ├── schemas.py
│   │   └── dependencies.py
│   └── ui/                        # Streamlit frontend
│       ├── app.py
│       └── components.py
├── scripts/
│   ├── ingest.py                  # Document ingestion pipeline
│   ├── evaluate.py                # Run evaluation suite
│   └── deploy_azure.sh            # Azure deployment script
├── tests/
## 🛠️ Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/yourusername/dealdesk-ai.git
cd dealdesk-ai
```

### 2. Set Up Environment

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Copy environment template and configure
cp .env.example .env
# Edit .env with your OpenAI API key
```

### 3. Add Your Documents

Place your sales documents (product sheets, pricing guides, case studies) in
the `data/` directory. Supported formats: `.txt`, `.md`, `.pdf`, `.docx`.

### 4. Build the Vector Index

```bash
python scripts/ingest.py
```

This loads documents, splits them into chunks, embeds them, and persists a
FAISS index to `vectordb/`.

### 5. Run the Application

**Option A: Run API and UI separately**

```bash
# Terminal 1 - Start FastAPI backend
uvicorn src.api.main:app --reload --port 8000

# Terminal 2 - Start Streamlit UI
streamlit run src/ui/app.py --server.port 8501
```

**Option B: Docker Compose**

```bash
docker-compose up
```

Then open: `http://localhost:8501` (UI) or `http://localhost:8000/docs` (API docs)

---

## 🧪 Evaluation

DealDesk AI includes a 40-question evaluation set covering pricing, product,
and case-study categories. Run it to measure answer quality:

```bash
python scripts/evaluate.py
```

**Sample output:**
```
==================================================
📊 DealDesk AI Evaluation Report
==================================================
Total Questions:     40
Avg Keyword Coverage: 85.0%
Citation Rate:       100.0%
Avg Latency:         2.9s
Median Latency:      3.0s

Per-Category Breakdown:
pricing              | Qs: 10 | Coverage: 88.0% | Citation: 100.0%
product              | Qs: 18 | Coverage: 84.0% | Citation: 100.0%
case-study           | Qs: 12 | Coverage: 83.0% | Citation: 100.0%

Report saved to: ./evaluation_results/evaluation_report.json
==================================================
```

---

## ☁️ Deployment on Azure

Deploy DealDesk AI to Azure Container Apps using Docker + Bicep:

```bash
# Make deploy script executable
chmod +x scripts/deploy_azure.sh

# Run deployment
./scripts/deploy_azure.sh
```

This script:
1. Creates an Azure Resource Group
2. Provisions an Azure Container Registry
3. Builds and pushes Docker images
4. Deploys Container Apps using Bicep templates

**Manual Bicep deployment:**
```bash
az deployment group create \
  --resource-group dealdesk-rg \
  --template-file azure/infra.bicep \
  --parameters location=eastus
```

---

## 📊 Performance & Cost

| Metric | Value |
|--------|-------|
| Documents indexed | 40+ |
| Evaluation questions | 40 |
| Median latency | ~3 seconds |
| Cost per query | ~₹0.50 |
| Citation rate | 100% |
| Vector store | FAISS (CPU) |

---

## 🧠 How It Works

### 1. Document Ingestion
Documents from `data/` are loaded, split into 500-character overlapping chunks,
and embedded using OpenAI's `text-embedding-ada-002`. Chunks are stored in a
FAISS index for fast similarity search.

### 2. Question Answering
When a user asks a question, the system:
1. Embeds the query using the same model
2. Performs FAISS similarity search to find top-K relevant chunks
3. Constructs a grounded prompt with retrieved context
4. Generates an answer using GPT-3.5-turbo
5. Appends source citations for transparency

### 3. Streaming
The FastAPI backend supports Server-Sent Events (SSE) for real-time token
streaming, providing a responsive chat experience in the Streamlit frontend.

---

## 🤝 Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

### Development Workflow

```bash
# Run tests
pytest tests/

# Run ingestion after adding new documents
python scripts/ingest.py

# Run evaluation
python scripts/evaluate.py
```

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙋‍♂️ About

Built as a showcase project to demonstrate end-to-end RAG system development:
data ingestion, vector search, LLM chaining, API design, frontend UI, evaluation,
and cloud deployment.

**Connect:** [LinkedIn](https://linkedin.com/in/yourprofile) • [Portfolio](https://yourportfolio.com)

---

## ⭐ Star This Repo

If you found this project helpful, please give it a star! It helps others
discover this work and supports open-source AI tooling.
│   ├── test_ingestion.py
│   └── test_retrieval.py
├── azure/
│   ├── deploy.yml                 # Container Apps config
│   └── infra.bicep                # Infrastructure as Code
├── docs/
│   ├── ARCHITECTURE.md
│   └── API_DOCS.md
├── notebooks/                     # Exploration & experimentation
└── vectordb/                      # Persisted FAISS index (gitignored)
```

---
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

# DealDesk API Reference

Base URL: `http://localhost:8000`

## Endpoints

### GET /health
Health check. Returns API status and vector store load state.

**Response:**
```json
{
  "status": "healthy",
  "version": "1.0.0",
  "vector_store_loaded": true
}
```

### POST /api/v1/ask
Ask a question and receive a grounded answer with citations.

**Request:**
```json
{
  "question": "What are the pricing tiers for DealDesk Enterprise?",
  "top_k": 5,
  "stream": false
}
```

**Response:**
```json
{
  "answer": "DealDesk Enterprise starts at $199 per user/month... [Source: pricing_guide.pdf]",
  "sources": [
    {
      "source": "./data/pricing_guide.txt",
      "filename": "pricing_guide.txt",
      "file_type": "txt",
      "chunk_index": 3,
      "similarity_score": 0.12
    }
  ],
  "latency_seconds": 2.8
}
```

### POST /api/v1/evaluate
Run the full 40-question evaluation suite.

**Request:**
```json
{
  "eval_set_path": "./src/evaluation/eval_set.json"
}
```

**Response:**
```json
{
  "summary": {
    "total_questions": 40,
    "avg_keyword_coverage": 0.85,
    "citation_rate": 1.0,
    "median_latency_seconds": 3.2
  },
  "report_path": "./evaluation_results/evaluation_report.json"
}
```

### GET /api/v1/documents
List indexed document metadata.

## Streaming

Set `"stream": true` to receive Server-Sent Events with tokens as they are generated.
Events: `token`, `sources`, `done`.

## Interactive Docs

Visit `http://localhost:8000/docs` for Swagger UI.
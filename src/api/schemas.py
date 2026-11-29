"""Pydantic schemas for DealDesk API request/response validation."""

from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field


class QuestionRequest(BaseModel):
    """Request body for asking a question."""

    question: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="The user's natural language question",
        example="What are the pricing tiers for DealDesk Enterprise?",
    )
    top_k: Optional[int] = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of documents to retrieve",
    )
    stream: bool = Field(
        default=False,
        description="Whether to stream the response (Server-Sent Events)",
    )


class SourceInfo(BaseModel):
    """Metadata about a cited source document."""

    source: str = Field(..., description="Original file path")
    filename: str = Field(..., description="File name")
    file_type: str = Field(..., description="File extension")
    chunk_index: Optional[int] = Field(
        default=None, description="Chunk index within the document"
    )
    similarity_score: Optional[float] = Field(
        default=None, description="Vector similarity score"
    )


class AnswerResponse(BaseModel):
    """Response body for a question-answer interaction."""

    answer: str = Field(..., description="Generated answer with citations")
    sources: List[SourceInfo] = Field(
        default_factory=list, description="List of cited source documents"
    )
    latency_seconds: Optional[float] = Field(
        default=None, description="Time taken to generate the answer"
    )


class HealthResponse(BaseModel):
    """Health check response."""

    status: str = Field(default="healthy")
    version: str = Field(default="1.0.0")
    vector_store_loaded: bool = Field(default=False)


class EvalRequest(BaseModel):
    """Request to run the evaluation suite."""

    eval_set_path: str = Field(
        default="./src/evaluation/eval_set.json",
        description="Path to the evaluation set JSON",
    )


class EvalResponse(BaseModel):
    """Evaluation run response."""

    summary: dict = Field(..., description="Aggregate evaluation metrics")
    report_path: str = Field(..., description="Path to the saved evaluation report")
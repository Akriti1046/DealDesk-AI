"""Application configuration for DealDesk AI.

Loads environment variables and provides typed settings for the RAG pipeline,
vector store, LLM, FastAPI backend, and Streamlit UI.
"""

from functools import lru_cache
from pathlib import Path
from typing import List, Optional

from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # --- LLM Configuration ---
    openai_api_key: str = Field(..., description="OpenAI API key")
    openai_api_base: str = Field(
        default="https://api.openai.com/v1",
        description="OpenAI API base URL (use Azure endpoint if applicable)",
    )
    openai_model_name: str = Field(
        default="gpt-3.5-turbo", description="Chat model for answer generation"
    )
    openai_embedding_model: str = Field(
        default="text-embedding-ada-002", description="Embedding model name"
    )
    openai_temperature: float = Field(
        default=0.3, ge=0.0, le=1.0, description="LLM sampling temperature"
    )
    openai_max_tokens: int = Field(
        default=500, gt=0, description="Maximum tokens in generated answer"
    )

    # --- Vector Store Configuration ---
    vector_db_path: Path = Field(
        default=Path("./vectordb"), description="Directory to persist FAISS index"
    )
    vector_db_index_name: str = Field(
        default="dealdesk_index", description="FAISS index file name"
    )
    chunk_size: int = Field(default=500, gt=0, description="Document chunk size")
    chunk_overlap: int = Field(
        default=50, ge=0, description="Overlap between adjacent chunks"
    )
    top_k_documents: int = Field(
        default=5, gt=0, description="Number of documents to retrieve per query"
    )

    # --- Application Configuration ---
    app_name: str = Field(default="DealDesk AI", description="Application name")
    app_version: str = Field(default="1.0.0", description="Application version")
    log_level: str = Field(default="INFO", description="Logging level")
    environment: str = Field(default="development", description="Deployment environment")

    # --- FastAPI Configuration ---
    fapi_host: str = Field(default="0.0.0.0", description="FastAPI host")
    fapi_port: int = Field(default=8000, gt=0, description="FastAPI port")
    fapi_workers: int = Field(default=1, gt=0, description="FastAPI worker count")

    # --- Streamlit Configuration ---
    streamlit_server_port: int = Field(
        default=8501, gt=0, description="Streamlit server port"
    )
    streamlit_server_address: str = Field(
        default="0.0.0.0", description="Streamlit server address"
    )
    api_base_url: str = Field(
        default="http://localhost:8000", description="Backend API base URL"
    )

    # --- Azure Configuration (Optional) ---
    azure_subscription_id: Optional[str] = Field(
        default=None, description="Azure subscription ID"
    )
    azure_resource_group: Optional[str] = Field(
        default=None, description="Azure resource group name"
    )
    azure_location: str = Field(default="eastus", description="Azure region")
    azure_container_app_name: str = Field(
        default="dealdesk-ai", description="Azure Container App name"
    )
    azure_acr_name: Optional[str] = Field(
        default=None, description="Azure Container Registry name"
    )

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False
        extra = "ignore"


@lru_cache()
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()


# Export a singleton instance for convenience
settings = get_settings()
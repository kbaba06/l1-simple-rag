"""Application configuration via environment variables / .env."""

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    groq_api_key: str
    groq_model: str = "openai/gpt-oss-120b"

    jina_api_key: str
    jina_embedding_model: str = "jina-embeddings-v3"
    jina_embedding_url: str = "https://api.jina.ai/v1/embeddings"

    qdrant_url: str
    qdrant_api_key: str
    qdrant_collection_name: str = "documents"

    chunk_size: int = 300  # words
    chunk_overlap: int = 50
    top_k: int = 6

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8", "extra": "ignore"}


settings = Settings()

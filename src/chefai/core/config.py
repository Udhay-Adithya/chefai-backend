from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CHEFAI_", env_file=".env", extra="ignore")

    app_name: str = "ChefAI"
    environment: str = "local"

    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    qdrant_collection: str = "recipes"

    dense_model: str = "nomic-ai/nomic-embed-text-v1.5"
    sparse_model: str = "Qdrant/minicoil-v1"
    ingredients_sparse_model: str = "Qdrant/bm25"
    rerank_model: str = "Udhay-Adithya/chefai-pantry-reranker-150m"
    dense_vector_size: int = 768

    hybrid_candidate_limit: int = 60
    default_limit: int = 10
    max_limit: int = 50

    # Domain-trained ModernBERT/Ettin cross-encoder scored on pantry feasibility.
    rerank_enabled: bool = True
    rerank_top_k: int = 20

    # Retrieval and rerank scores complement the deterministic domain score.
    hybrid_weight: float = 0.15
    rerank_weight: float = 0.20


@lru_cache
def get_settings() -> Settings:
    return Settings()

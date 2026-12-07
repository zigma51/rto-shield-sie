# OWNER: A
"""Application settings loaded from environment variables."""
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All runtime configuration. Defaults are safe for local memory-mode runs."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    gemini_api_key: str = ""
    gemini_text_model: str = "gemini-3.8-flash"
    gemini_text_models: str = "gemini-3.5-flash,gemini-3.1-flash-lite,gemini-3.5-flash-lite"
    gemini_live_model: str = "gemini-3.8-live"
    gcp_project: str = ""
    repo_backend: str = "memory"  # "memory" | "firestore"
    bq_dataset: str = "rto_shield"
    use_bqml: bool = False
    webhook_secret: str = "dev-secret"
    payment_webhook_secret: str = "dev-pay-secret"
    public_base_url: str = "http://localhost:8000"
    sie_api_key: str = ""
    sie_base_url: str = ""
    sie_embed_model: str = "BAAI/bge-m3"
    sie_rerank_model: str = "Qwen/Qwen3-Reranker-0.6B"
    sie_extract_model: str = "urchade/gliner_multi-v2.1"
    sie_guard_model: str = "Qwen/Qwen3Guard-Gen-4B"
    sie_asr_model: str = "openai/whisper-large-v3-turbo"
    maps_api_key: str = ""
    demo_mode: bool = True
    default_merchant_id: str = "kesar-demo"


@lru_cache
def get_settings() -> Settings:
    """Return the cached settings instance."""
    return Settings()

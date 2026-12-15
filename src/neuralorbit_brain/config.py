from functools import lru_cache
from pydantic import Field, HttpUrl, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class BrainSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="", extra="ignore")

    brain_env: str = "development"
    model_base_url: str = "http://127.0.0.1:8000/v1"
    model_api_key: str | None = None
    model_name: str = "your-open-weight-model-id"
    model_timeout_seconds: float = Field(default=90, gt=0, le=600)
    model_max_output_tokens: int = Field(default=1200, ge=64, le=8192)

    embedding_base_url: str = "http://127.0.0.1:8001/v1"
    embedding_api_key: str | None = None
    embedding_model: str = "your-self-hosted-embedding-model-id"
    embedding_dimensions: int = Field(default=1024, ge=1, le=65536)

    database_url: str | None = None
    database_pool_min_size: int = Field(default=1, ge=1)
    database_pool_max_size: int = Field(default=5, ge=1)

    rag_top_k: int = Field(default=6, ge=1, le=30)
    rag_chunk_size: int = Field(default=1200, ge=200, le=10000)
    rag_chunk_overlap: int = Field(default=180, ge=0, le=3000)
    max_ingest_text_chars: int = Field(default=2_000_000, ge=1000)
    max_query_chars: int = Field(default=12_000, ge=100, le=100_000)

    @field_validator("model_base_url", "embedding_base_url")
    @classmethod
    def validate_service_url(cls, value: str) -> str:
        # Only HTTP(S) URLs are accepted. Production should use private networking/TLS.
        if not value.startswith(("http://", "https://")):
            raise ValueError("Service URL must start with http:// or https://")
        return value.rstrip("/")

    @field_validator("database_pool_max_size")
    @classmethod
    def validate_pool_sizes(cls, value: int, info):
        minimum = info.data.get("database_pool_min_size", 1)
        if value < minimum:
            raise ValueError("database_pool_max_size cannot be lower than the minimum")
        return value


@lru_cache(maxsize=1)
def get_settings() -> BrainSettings:
    return BrainSettings()

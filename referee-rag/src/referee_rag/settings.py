"""Environment-backed application settings and pricing configuration."""

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import SecretStr


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables."""

    google_api_key: SecretStr = SecretStr("")
    langsmith_tracing: bool = False
    langsmith_api_key: str = ""
    langsmith_project: str = "referee-rag"
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "ifab_2026_27"
    api_cors_origins: str = "http://localhost:3000"
    input_cost_per_million: float = Field(default=3.0)
    output_cost_per_million: float = Field(default=15.0)

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()

import os
from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=Path(__file__).resolve().parents[3] / ".env")

    app_name: str = "EvoTwin"
    api_prefix: str = "/api"
    environment: str = "development"
    jwt_secret_key: str = Field(default_factory=lambda: os.getenv("JWT_SECRET_KEY", "dev-secret-key"))
    jwt_algorithm: str = "HS256"
    jwt_expiry_minutes: int = 60 * 24 * 7
    mongo_uri: str = Field(default_factory=lambda: os.getenv("MONGO_URI", "mongodb://localhost:27017"))
    mongo_db_name: str = Field(default_factory=lambda: os.getenv("MONGO_DB_NAME", "vitatwin"))
    chroma_persist_directory: str = Field(
        default_factory=lambda: os.getenv("CHROMA_PERSIST_DIR", "/tmp/vitatwin_chroma"),
        validation_alias="CHROMA_PERSIST_DIR",
    )
    gemini_api_key: str = Field(default_factory=lambda: os.getenv("GEMINI_API_KEY", ""))
    gemini_model: str = Field(default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"))
    gemini_timeout_seconds: float = Field(default_factory=lambda: float(os.getenv("GEMINI_TIMEOUT_SECONDS", "30")), gt=0)
    # "embedded" stores vectors on disk in CHROMA_PERSIST_DIR; any other value is a Chroma server host.
    chroma_host: str = Field(default_factory=lambda: os.getenv("CHROMA_HOST", "embedded"))
    chroma_port: int = Field(default_factory=lambda: int(os.getenv("CHROMA_PORT", "8000")))
    allowed_origins: str = Field(default_factory=lambda: os.getenv("ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"))
    log_level: str = Field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))
    # "chroma" (default): ACCM also uses embedding similarity from the ChromaDB memory index,
    # falling back to lexical scoring if it is unavailable. "lexical": no embeddings.
    semantic_backend: str = Field(default_factory=lambda: os.getenv("SEMANTIC_BACKEND", "chroma"))
    # Fernet key for encrypting sensitive health fields at rest (see app/core/crypto.py).
    field_encryption_key: str = Field(default_factory=lambda: os.getenv("FIELD_ENCRYPTION_KEY", ""))
    # Comma-separated emails that are made administrators on register/login.
    admin_emails: str = Field(default_factory=lambda: os.getenv("ADMIN_EMAILS", ""))
    # Secret for pseudonymous user ids in research exports (derived from JWT_SECRET_KEY if unset).
    research_pseudonym_secret: str = Field(default_factory=lambda: os.getenv("RESEARCH_PSEUDONYM_SECRET", ""))
    demo_mode: bool = Field(default_factory=lambda: os.getenv("DEMO_MODE", "true").lower() == "true")

    @property
    def admin_email_set(self) -> set[str]:
        return {item.strip().lower() for item in self.admin_emails.split(",") if item.strip()}

    @property
    def allowed_origins_list(self) -> List[str]:
        return [item.strip() for item in self.allowed_origins.split(",") if item.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()

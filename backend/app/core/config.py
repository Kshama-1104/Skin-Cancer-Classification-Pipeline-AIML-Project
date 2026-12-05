"""Environment-driven configuration for Skin Cancer AI Platform API."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import secrets
from typing import List, Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """Typed runtime settings loaded cleanly from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "Skin Cancer AI Platform API"
    app_version: str = "1.1.0"
    app_env: str = Field(default="development", pattern="^(development|test|staging|production)$")
    api_v1_prefix: str = "/api/v1"
    debug: bool = False
    log_level: str = "INFO"

    cors_origins: str = "http://localhost:3000,http://127.0.0.1:8000"
    allowed_hosts: str = "localhost,127.0.0.1,testserver"

    # Never hardcoded in production; ephemeral process secret generated only outside production if omitted.
    jwt_secret_key: str = Field(default_factory=lambda: secrets.token_urlsafe(48))
    api_key_pepper: str = Field(default_factory=lambda: secrets.token_urlsafe(48))
    payment_webhook_secret: str = ""
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 30
    refresh_token_expire_days: int = 7
    api_key_prefix: str = "skc_live_"

    database_url: str = "sqlite:///./backend_dev.db"
    redis_url: Optional[str] = None
    celery_broker_url: Optional[str] = None
    celery_result_backend: Optional[str] = None
    optimization_use_celery: bool = False

    repo_root: Path = DEFAULT_REPO_ROOT
    model_registry_path: Optional[Path] = None
    artifact_storage_dir: Path = Path("backend_artifacts")
    checkpoint_verify_sha256: bool = True
    torch_device: str = "auto"

    max_upload_bytes: int = 16 * 1024 * 1024
    max_image_pixels: int = 25_000_000
    max_image_dimension: int = 8192
    inference_timeout_seconds: int = 30
    optimization_max_time_seconds: int = 60
    optimization_max_images: int = 20
    optimization_max_iter: int = 15
    optimization_max_pop: int = 12
    max_concurrent_requests_per_principal: int = 8
    rate_limit_enabled: bool = True

    @field_validator("repo_root", mode="before")
    @classmethod
    def _resolve_repo_root(cls, value: str | Path) -> Path:
        return Path(value).resolve()

    @property
    def cors_origin_list(self) -> List[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def resolved_registry_path(self) -> Path:
        if self.model_registry_path is not None:
            p = Path(self.model_registry_path)
            return p if p.is_absolute() else (self.repo_root / p).resolve()
        return (self.repo_root / "models" / "registry.json").resolve()

    def validate_production_security(self) -> None:
        """Fail closed if production starts without explicit high-entropy secrets."""
        if self.app_env == "production":
            for env_name, val in (
                ("JWT_SECRET_KEY", self.jwt_secret_key),
                ("API_KEY_PEPPER", self.api_key_pepper),
            ):
                if not val or "REPLACE_WITH" in val or len(val) < 32:
                    raise RuntimeError(
                        f"{env_name} must be explicitly configured with >= 32 characters in production."
                    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached runtime Settings instance."""
    settings = Settings()
    settings.validate_production_security()
    return settings

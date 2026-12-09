"""Configuration for the fallback router.

Providers can be supplied inline with ``ROUTER_PROVIDERS`` (JSON) or through a
JSON file referenced by ``ROUTER_PROVIDERS_FILE``. Explicit providers always win
over the file.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class ProviderConfig(BaseModel):
    """A single OpenAI-compatible upstream."""

    name: str = Field(min_length=1, max_length=64)
    base_url: str = Field(min_length=1)
    api_key: str | None = Field(default=None, repr=False)
    api_key_env: str | None = None
    models: dict[str, str] = Field(default_factory=dict)
    priority: int = Field(default=100, ge=0)
    timeout: float = Field(default=60.0, gt=0)
    max_attempts: int = Field(default=2, ge=1, le=5)
    cooldown_seconds: float = Field(default=30.0, ge=0, le=3600)
    extra_headers: dict[str, str] = Field(default_factory=dict)

    @field_validator("base_url")
    @classmethod
    def _validate_base_url(cls, value: str) -> str:
        value = value.strip().rstrip("/")
        if not value.startswith(("http://", "https://")):
            raise ValueError("base_url must start with http:// or https://")
        return value

    @field_validator("api_key", "api_key_env", mode="before")
    @classmethod
    def _blank_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @model_validator(mode="after")
    def _resolve_api_key(self) -> ProviderConfig:
        if self.api_key is None and self.api_key_env:
            candidate = os.environ.get(self.api_key_env, "").strip()
            if candidate:
                self.api_key = candidate
        return self


class Settings(BaseSettings):
    """Runtime settings loaded from ``ROUTER_*`` environment variables."""

    model_config = SettingsConfigDict(
        env_prefix="ROUTER_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    providers: list[ProviderConfig] = Field(default_factory=list)
    providers_file: Path | None = None
    api_key: str | None = Field(default=None, repr=False)
    request_timeout: float = Field(default=120.0, gt=0)
    retry_backoff: float = Field(default=0.25, ge=0, le=30)
    max_body_bytes: int = Field(default=2_000_000, gt=0)
    host: str = "0.0.0.0"
    port: int = Field(default=8080, ge=1, le=65535)
    log_level: str = "info"

    @field_validator("api_key", mode="before")
    @classmethod
    def _blank_proxy_key(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @model_validator(mode="after")
    def _load_and_validate_providers(self) -> Settings:
        if not self.providers and self.providers_file is not None:
            path = Path(self.providers_file).expanduser()
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data = data.get("providers", [])
            if not isinstance(data, list):
                raise ValueError("providers file must contain a list or {'providers': [...]}")
            self.providers = [ProviderConfig.model_validate(item) for item in data]

        names = [provider.name for provider in self.providers]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(f"duplicate provider names: {', '.join(duplicates)}")
        return self

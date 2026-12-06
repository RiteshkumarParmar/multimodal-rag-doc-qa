"""Typed, environment-driven application settings."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All runtime configuration. Secrets are environment-only."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="DOCQA_",
        extra="ignore",
        case_sensitive=False,
        populate_by_name=True,
    )

    env: str = "development"
    data_dir: Path = Path("./data")
    db_path: Path = Path("./data/docqa.sqlite3")

    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    qdrant_collection: str = "docqa_chunks"
    qdrant_path: Path | None = None

    openai_api_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices("DOCQA_OPENAI_API_KEY", "OPENAI_API_KEY"),
    )
    llm_model: str = "gpt-4.1-mini"
    embedding_model: str = "text-embedding-3-small"

    top_k: int = 8
    prefetch_k: int = 40
    rrf_k: int = 60
    max_context_chars: int = 12_000
    max_context_tokens: int = 3_000
    max_chunks_per_file: int = 4
    # Starting point only. Calibrate with evals/calibrate.py before production use.
    min_evidence_score: float = 0.15
    enable_risky_claim_block: bool = True
    enable_reranker: bool = True
    reranker_model: str = "BAAI/bge-reranker-base"
    reranker_timeout_s: float = 8.0
    enable_query_rewrite: bool = False
    enable_triage: bool = True
    triage_mode: str = "cheap"  # cheap | llm
    triage_injection_block: float = 0.7
    triage_out_of_scope: float = 0.2
    triage_low_confidence: float = 0.45
    enable_multi_query: bool = False
    enable_coverage_check: bool = False
    enable_contextual_enrichment: bool = False
    enable_virus_scan_hook: bool = False

    enable_claim_check: bool = True
    redaction_provider: str = "auto"
    log_level: str = "INFO"

    max_upload_mb: int = 50
    allowed_extensions: str = ".pdf,.docx,.png,.jpg,.jpeg,.mp4,.mov,.webm"
    max_video_seconds: int = 900
    video_frame_interval_s: int = 60
    video_frame_mode: str = "interval"  # interval | scene
    video_scene_threshold: float = 0.35
    ocr_low_confidence: float = 0.6
    asr_low_confidence: float = 0.55
    enable_vision_fallback: bool = False
    vision_model: str | None = None

    tasks_inline: bool = False
    worker_concurrency: int = 2
    session_token_ttl_hours: int = 24
    cors_origins: str = ""

    @field_validator("data_dir", "db_path", "qdrant_path", mode="before")
    @classmethod
    def _empty_path_to_none(cls, value: object) -> object:
        if value in ("", None):
            return None
        return value

    @property
    def allowed_extensions_set(self) -> set[str]:
        return {x.strip().lower() for x in self.allowed_extensions.split(",") if x.strip()}

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def cors_origin_list(self) -> list[str]:
        return [x.strip() for x in self.cors_origins.split(",") if x.strip()]

    def ensure_directories(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def reset_settings_cache() -> None:
    get_settings.cache_clear()

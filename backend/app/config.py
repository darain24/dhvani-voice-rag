from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = BACKEND_DIR.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=("../.env", ".env"), extra="ignore")

    app_mode: str = "offline"
    llm_provider: str = "cerebras"
    llm_fallback_enabled: bool = False
    cerebras_api_key: str = ""
    cerebras_model: str = "gpt-oss-120b"
    groq_api_key: str = ""
    groq_model: str = "qwen/qwen3.6-27b"
    groq_stt_model: str = "whisper-large-v3-turbo"
    sarvam_api_key: str = ""
    sarvam_stt_model: str = "saaras:v3"
    request_timeout_seconds: float = 20.0
    retrieval_language_fallback: str = "en"
    grounding_threshold: float = 0.10
    postcheck_threshold: float = 0.12
    corpus_path: Path = Path("data/sample_corpus.jsonl")
    full_corpus_path: Path | None = None
    trace_db_path: Path = Path("data/runs.db")
    cors_origins: str = "http://localhost:3000"
    top_k: int = 5
    rerank_candidates: int = 10
    full_rerank_candidates: int = 50
    generation_top_k: int = 3
    max_completion_tokens: int = 220
    reranker_device: str = ""

    @property
    def is_offline(self) -> bool:
        return self.app_mode.lower() != "live"

    @property
    def allowed_origins(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def resolved_corpus_path(self) -> Path:
        return _resolve_existing_path(self.corpus_path)

    @property
    def resolved_trace_db_path(self) -> Path:
        path = self.trace_db_path
        if path.is_absolute():
            return path
        # Respect explicit root-prefixed paths from older .env files.
        if path.parts and path.parts[0] == "backend":
            return PROJECT_DIR / path
        return BACKEND_DIR / path

    @property
    def resolved_full_corpus_path(self) -> Path | None:
        if self.full_corpus_path is None:
            return None
        return _resolve_existing_path(self.full_corpus_path)


@lru_cache
def get_settings() -> Settings:
    return Settings()


def _resolve_existing_path(path: Path) -> Path:
    if path.is_absolute():
        return path
    candidates = [Path.cwd() / path, BACKEND_DIR / path, PROJECT_DIR / path]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    # Return the backend-relative interpretation so any resulting error is clear.
    return (BACKEND_DIR / path).resolve()

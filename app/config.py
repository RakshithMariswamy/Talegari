from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RAG_", env_file=".env")

    data_dir: Path = Path("data")
    ollama_url: str = "http://localhost:11434"
    llm_model: str = "llama3.1:8b"
    embed_model: str = "nomic-embed-text"
    chunk_tokens: int = 350  # approx words; keeps within embed model context
    chunk_overlap: int = 50
    top_k_candidates: int = 20
    top_k_final: int = 6
    max_upload_mb: int = 50
    allowed_ext: tuple[str, ...] = (".pdf", ".txt", ".md", ".docx")
    # Auth stays a stub locally; production swaps get_current_user for OIDC/JWT.
    default_user: str = "local-user"


settings = Settings()
settings.data_dir.mkdir(parents=True, exist_ok=True)
(settings.data_dir / "uploads").mkdir(exist_ok=True)

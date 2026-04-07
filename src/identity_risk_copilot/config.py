from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="IDENTITY_COPILOT_",
        extra="ignore",
    )

    provider: str = "ollama"
    chat_model: str = "qwen2.5:7b-instruct"
    embedding_model: str = "text-embedding-3-small"
    ollama_base_url: str = "http://localhost:11434"
    provider_timeout_seconds: float = 20.0
    top_k_policies: int = 3
    top_k_cases: int = 2
    hybrid_rule_weight: float = 0.65
    hybrid_ml_weight: float = 0.35
    ml_training_data_path: Path = Field(default=Path("data/synthetic/synthetic_logins.csv"))
    vector_index_path: Path = Field(default=Path("data/vector/policy_index_expanded"))
    policy_kb_jsonl_path: Path = Field(
        default=Path("data/policy_kb_expanded/policy_kb_expanded.jsonl")
    )


def get_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def get_settings() -> Settings:
    return Settings()

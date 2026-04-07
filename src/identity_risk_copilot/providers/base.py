from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


class EmbeddingProvider(Protocol):
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        ...


class ChatProvider(Protocol):
    def generate_text(self, system_prompt: str, user_prompt: str) -> str:
        ...


@dataclass
class ProviderBundle:
    embedding: EmbeddingProvider
    chat: ChatProvider


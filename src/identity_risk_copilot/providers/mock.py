from __future__ import annotations

import hashlib
import math


class MockEmbeddingProvider:
    def __init__(self, dimensions: int = 32) -> None:
        self.dimensions = dimensions

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_single(text) for text in texts]

    def _embed_single(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        tokens = text.lower().split()
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = digest[0] % self.dimensions
            magnitude = (digest[1] / 255.0) + 0.1
            vector[index] += magnitude
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]


class MockChatProvider:
    def generate_text(self, system_prompt: str, user_prompt: str) -> str:
        del system_prompt
        return (
            "Mock explanation draft: "
            + user_prompt.strip().replace("\n", " ")[:900]
        )


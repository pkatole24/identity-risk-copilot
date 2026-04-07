from __future__ import annotations

from typing import Any


class OpenAIEmbeddingProvider:
    def __init__(self, model: str) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("openai package is required for hosted embeddings") from exc
        self._client = OpenAI()
        self._model = model

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        response = self._client.embeddings.create(model=self._model, input=texts)
        return [item.embedding for item in response.data]


class OpenAIChatProvider:
    def __init__(self, model: str) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("openai package is required for hosted chat") from exc
        self._client = OpenAI()
        self._model = model

    def generate_text(self, system_prompt: str, user_prompt: str) -> str:
        response: Any = self._client.responses.create(
            model=self._model,
            instructions=system_prompt,
            input=user_prompt,
        )
        return response.output_text


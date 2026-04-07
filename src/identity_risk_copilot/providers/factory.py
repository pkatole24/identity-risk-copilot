from __future__ import annotations

from identity_risk_copilot.config import Settings
from identity_risk_copilot.providers.base import ProviderBundle
from identity_risk_copilot.providers.mock import MockChatProvider, MockEmbeddingProvider
from identity_risk_copilot.providers.ollama_provider import OllamaChatProvider
from identity_risk_copilot.providers.openai_provider import (
    OpenAIChatProvider,
    OpenAIEmbeddingProvider,
)


def build_providers(settings: Settings) -> ProviderBundle:
    provider = settings.provider.lower()
    if provider == "openai":
        return ProviderBundle(
            embedding=OpenAIEmbeddingProvider(settings.embedding_model),
            chat=OpenAIChatProvider(settings.chat_model),
        )
    if provider == "ollama":
        return ProviderBundle(
            embedding=MockEmbeddingProvider(),
            chat=OllamaChatProvider(
                settings.chat_model,
                base_url=settings.ollama_base_url,
                timeout_seconds=settings.provider_timeout_seconds,
            ),
        )

    return ProviderBundle(
        embedding=MockEmbeddingProvider(),
        chat=MockChatProvider(),
    )

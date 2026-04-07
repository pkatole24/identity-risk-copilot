from identity_risk_copilot.config import get_settings
from identity_risk_copilot.providers.mock import MockEmbeddingProvider
from identity_risk_copilot.rag.retriever import build_default_retriever


def test_retriever_returns_policy_and_case_matches():
    retriever = build_default_retriever(get_settings(), MockEmbeddingProvider())
    result = retriever.retrieve(["impossible travel vpn suspicious login"])
    assert result.policy_chunks
    assert result.case_matches


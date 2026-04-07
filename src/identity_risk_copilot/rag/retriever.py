from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from identity_risk_copilot.config import Settings, get_project_root
from identity_risk_copilot.logging_utils import get_logger
from identity_risk_copilot.rag.embed import build_vector_store
from identity_risk_copilot.schemas import DocumentChunk, DocumentType, RetrievedContext, RiskAssessment

logger = get_logger(__name__)


@dataclass
class Retriever:
    vector_store: object
    embedding_provider: object
    top_k_policies: int
    top_k_cases: int

    def retrieve(self, queries: list[str], assessment: RiskAssessment | None = None) -> RetrievedContext:
        query_text = " ".join(queries)
        query_vector = self.embedding_provider.embed_texts([query_text])[0]
        candidates = self.vector_store.search_with_scores(
            query_vector,
            max(24, self.top_k_policies + self.top_k_cases + 8),
        )
        policy_candidates = [
            self._score_policy_chunk(chunk, score, query_text, assessment)
            for chunk, score in candidates
            if chunk.doc_type in {DocumentType.POLICY, DocumentType.PLAYBOOK}
        ]
        policy_candidates.sort(
            key=lambda item: (item[2], item[1]),
            reverse=True,
        )
        policy_chunks = [item[0] for item in policy_candidates[: self.top_k_policies]]
        case_matches = [
            chunk
            for chunk, _score in candidates
            if chunk.doc_type == DocumentType.CASE
        ][: self.top_k_cases]
        logger.warning(
            "Policy retrieval runtime: query_count=%s sample_policy_chunk_id=%s sample_case_chunk_id=%s",
            len(queries),
            policy_chunks[0].chunk_id if policy_chunks else "none",
            case_matches[0].chunk_id if case_matches else "none",
        )
        return RetrievedContext(policy_chunks=policy_chunks, case_matches=case_matches)

    def _score_policy_chunk(
        self,
        chunk: DocumentChunk,
        similarity: float,
        query_text: str,
        assessment: RiskAssessment | None,
    ) -> tuple[DocumentChunk, float, int]:
        query_tokens = set(query_text.lower().split())
        signal_tokens = {signal.name.value for signal in assessment.triggered_signals} if assessment else set()

        score = float(similarity)

        if signal_tokens:
            chunk_signals = {item.lower() for item in chunk.signals} | {
                item.value for item in chunk.signal_tags
            }
            overlap = len(signal_tokens.intersection(chunk_signals))
            score += min(0.18, overlap * 0.06)

        if chunk.retrieval_tags:
            tag_overlap = len(query_tokens.intersection({tag.lower() for tag in chunk.retrieval_tags}))
            score += min(0.12, tag_overlap * 0.04)

        hint = (chunk.risk_level_hint or "").lower()
        if assessment and hint:
            tier = assessment.risk_tier.value
            if tier in hint:
                score += 0.05
            if tier in {"high", "critical"} and any(token in hint for token in {"high", "critical"}):
                score += 0.03

        is_internal = 1 if (chunk.source_type or "").lower() == "internal_policy" else 0
        if is_internal:
            score += 0.08
        return chunk, score, is_internal


def build_default_retriever(
    settings: Settings,
    embedding_provider,
    project_root: Path | None = None,
) -> Retriever:
    root = project_root or get_project_root()
    vector_store = build_vector_store(settings, embedding_provider, root)
    return Retriever(
        vector_store=vector_store,
        embedding_provider=embedding_provider,
        top_k_policies=settings.top_k_policies,
        top_k_cases=settings.top_k_cases,
    )

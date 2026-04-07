from __future__ import annotations

from identity_risk_copilot.rag.retriever import Retriever
from identity_risk_copilot.schemas import RetrievedContext, RiskAssessment


class RetrievalAgent:
    def __init__(self, retriever: Retriever) -> None:
        self.retriever = retriever

    def run(self, assessment: RiskAssessment) -> RetrievedContext:
        return self.retriever.retrieve(assessment.retrieval_queries, assessment)

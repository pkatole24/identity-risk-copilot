from __future__ import annotations

from pathlib import Path
from typing import TypedDict

from identity_risk_copilot.agents.decision_agent import DecisionAgent
from identity_risk_copilot.agents.explanation_agent import ExplanationAgent
from identity_risk_copilot.agents.retrieval_agent import RetrievalAgent
from identity_risk_copilot.agents.risk_agent import RiskAgent
from identity_risk_copilot.config import get_project_root, get_settings
from identity_risk_copilot.providers import build_providers
from identity_risk_copilot.rag import build_default_retriever
from identity_risk_copilot.schemas import CopilotRequest, CopilotResponse, DecisionResult, RetrievedContext, RiskAssessment

try:  # pragma: no cover
    from langgraph.graph import END, START, StateGraph
except ImportError:  # pragma: no cover
    END = START = StateGraph = None


class WorkflowState(TypedDict, total=False):
    request: CopilotRequest
    assessment: RiskAssessment
    retrieved: RetrievedContext
    decision: DecisionResult
    response: CopilotResponse


class IdentityRiskCopilot:
    def __init__(
        self,
        risk_agent: RiskAgent,
        retrieval_agent: RetrievalAgent,
        decision_agent: DecisionAgent,
        explanation_agent: ExplanationAgent,
    ) -> None:
        self.risk_agent = risk_agent
        self.retrieval_agent = retrieval_agent
        self.decision_agent = decision_agent
        self.explanation_agent = explanation_agent
        self.graph = self._build_graph()

    def evaluate(self, request: CopilotRequest) -> CopilotResponse:
        if self.graph is None:
            return self._evaluate_sequential(request)
        state = self.graph.invoke({"request": request})
        return state["response"]

    def _evaluate_sequential(self, request: CopilotRequest) -> CopilotResponse:
        assessment = self.risk_agent.run(request)
        retrieved = self.retrieval_agent.run(assessment)
        decision = self.decision_agent.run(request, assessment, retrieved)
        return self.explanation_agent.run(request, assessment, retrieved, decision)

    def _build_graph(self):
        if StateGraph is None:
            return None

        graph = StateGraph(WorkflowState)
        graph.add_node("risk_assessment", self._risk_node)
        graph.add_node("retrieval", self._retrieval_node)
        graph.add_node("decision", self._decision_node)
        graph.add_node("explanation", self._explanation_node)
        graph.add_edge(START, "risk_assessment")
        graph.add_edge("risk_assessment", "retrieval")
        graph.add_edge("retrieval", "decision")
        graph.add_edge("decision", "explanation")
        graph.add_edge("explanation", END)
        return graph.compile()

    def _risk_node(self, state: WorkflowState) -> WorkflowState:
        request = state["request"]
        return {"assessment": self.risk_agent.run(request)}

    def _retrieval_node(self, state: WorkflowState) -> WorkflowState:
        return {"retrieved": self.retrieval_agent.run(state["assessment"])}

    def _decision_node(self, state: WorkflowState) -> WorkflowState:
        return {
            "decision": self.decision_agent.run(
                state["request"],
                state["assessment"],
                state["retrieved"],
            )
        }

    def _explanation_node(self, state: WorkflowState) -> WorkflowState:
        return {
            "response": self.explanation_agent.run(
                state["request"],
                state["assessment"],
                state["retrieved"],
                state["decision"],
            )
        }


def build_default_copilot(project_root: Path | None = None) -> IdentityRiskCopilot:
    root = project_root or get_project_root()
    settings = get_settings()
    providers = build_providers(settings)
    retriever = build_default_retriever(settings, providers.embedding, root)
    return IdentityRiskCopilot(
        risk_agent=RiskAgent(settings=settings, project_root=root),
        retrieval_agent=RetrievalAgent(retriever),
        decision_agent=DecisionAgent(chat_provider=providers.chat),
        explanation_agent=ExplanationAgent(providers.chat),
    )

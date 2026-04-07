import json

from identity_risk_copilot.agents.explanation_agent import ExplanationAgent
from identity_risk_copilot.schemas import (
    Action,
    AccountContext,
    CopilotRequest,
    DecisionResult,
    DocumentChunk,
    DocumentType,
    LoginEvent,
    RetrievedContext,
    RiskAssessment,
    RiskTier,
    SignalName,
    TriggeredSignal,
)


class ValidJsonChatProvider:
    def generate_text(self, system_prompt: str, user_prompt: str) -> str:
        del system_prompt
        del user_prompt
        return json.dumps(
            {
                "risk_assessment_summary": "High risk login with containment posture.",
                "evidence_for": ["Signals and policy context support escalation."],
                "evidence_against": ["No direct device ownership confirmation yet."],
                "missing_information": ["User travel verification."],
                "policy_references": ["policy-1"],
                "similar_cases": ["case-1"],
            }
        )


class InvalidChatProvider:
    def generate_text(self, system_prompt: str, user_prompt: str) -> str:
        del system_prompt
        del user_prompt
        return "not-json"


def _build_request() -> CopilotRequest:
    return CopilotRequest(
        login_event=LoginEvent(
            user_id="test-user",
            timestamp="2026-03-21T01:00:00Z",
            device_id="device-1",
            device_type="laptop",
            browser="Chrome",
            os="Windows",
            ip_country="US",
            city="Seattle",
            login_success=True,
            failed_attempts_before_success=4,
            is_new_device=True,
            is_new_location=False,
            vpn_or_tor_flag=False,
            impossible_travel_flag=False,
            hour_of_day=1,
        ),
        account_context=AccountContext(
            user_id="test-user",
            account_age_days=365,
            trusted_devices=2,
            avg_login_hour=9,
            prior_password_resets=0,
            prior_mfa_changes=0,
        ),
    )


def _build_assessment() -> RiskAssessment:
    return RiskAssessment(
        triggered_signals=[
            TriggeredSignal(
                name=SignalName.NEW_DEVICE,
                weight=0.25,
                reason="Login came from a new device.",
            )
        ],
        rule_score=0.65,
        ml_score=0.62,
        hybrid_score=0.64,
        risk_score=0.64,
        risk_tier=RiskTier.HIGH,
        retrieval_queries=["high suspicious login response"],
        deterministic_overrides=[],
    )


def _build_decision() -> DecisionResult:
    return DecisionResult(
        recommended_action=Action.ESCALATE,
        confidence=0.85,
        reasoning_points=["High-risk event with suspicious context."],
        policy_constraints_applied=["High-risk tiers cannot silently allow access."],
        candidate_actions=[Action.FORCE_PASSWORD_RESET, Action.ESCALATE],
    )


def _build_retrieved() -> RetrievedContext:
    return RetrievedContext(
        policy_chunks=[
            DocumentChunk(
                chunk_id="policy-1",
                text="High-risk sign-ins require containment and analyst review.",
                doc_type=DocumentType.POLICY,
                source="internal_policy",
                title="Internal high-risk policy",
            )
        ],
        case_matches=[
            DocumentChunk(
                chunk_id="case-1",
                text="Case summary: suspicious login. Decision: escalate.",
                doc_type=DocumentType.CASE,
                source="synthetic_case_memory",
            )
        ],
    )


def test_explanation_agent_uses_llm_when_output_is_valid_and_grounded():
    response = ExplanationAgent(ValidJsonChatProvider()).run(
        _build_request(),
        _build_assessment(),
        _build_retrieved(),
        _build_decision(),
    )
    assert "High risk login with containment posture." in response.risk_assessment_summary
    assert response.risk_assessment_summary.count(".") >= 2
    assert response.evidence_for
    assert response.evidence_against
    assert response.missing_information
    assert "Policy references: policy-1" in response.explanation
    assert "Similar cases: case-1" in response.explanation


def test_explanation_agent_falls_back_to_template_on_malformed_llm_output():
    response = ExplanationAgent(InvalidChatProvider()).run(
        _build_request(),
        _build_assessment(),
        _build_retrieved(),
        _build_decision(),
    )
    assert response.risk_assessment_summary
    assert response.explanation.startswith("Risk summary:")

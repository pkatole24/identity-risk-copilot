import json

from identity_risk_copilot.agents.decision_agent import DecisionAgent
from identity_risk_copilot.schemas import (
    AccountContext,
    CopilotRequest,
    DocumentChunk,
    DocumentType,
    LoginEvent,
    PostLoginActions,
    RetrievedContext,
    RiskAssessment,
    RiskTier,
    SignalName,
    TriggeredSignal,
)


class ValidRanker:
    def generate_text(self, system_prompt: str, user_prompt: str) -> str:
        del system_prompt
        del user_prompt
        return json.dumps(
            {
                "ranked_actions": [
                    {
                        "action": "allow",
                        "confidence": 0.91,
                        "rationale": "Try lowest friction first.",
                        "uncertainty": "May be unsafe.",
                    },
                    {
                        "action": "escalate",
                        "confidence": 0.78,
                        "rationale": "Severe signal cluster and policy evidence support escalation.",
                        "uncertainty": "User may be legitimate traveler.",
                    },
                ]
            }
        )


class InvalidRanker:
    def generate_text(self, system_prompt: str, user_prompt: str) -> str:
        del system_prompt
        del user_prompt
        return "not-json"


def _build_request() -> CopilotRequest:
    return CopilotRequest(
        login_event=LoginEvent(
            user_id="u-1",
            timestamp="2026-03-21T01:00:00Z",
            device_id="d-1",
            device_type="laptop",
            browser="Chrome",
            os="Windows",
            ip_country="US",
            city="Seattle",
            login_success=True,
            failed_attempts_before_success=2,
            is_new_device=True,
            is_new_location=True,
            vpn_or_tor_flag=True,
            impossible_travel_flag=True,
            hour_of_day=1,
        ),
        account_context=AccountContext(
            user_id="u-1",
            account_age_days=365,
            trusted_devices=2,
            avg_login_hour=9,
            prior_password_resets=0,
            prior_mfa_changes=0,
        ),
        post_login_actions=PostLoginActions(),
    )


def _build_assessment() -> RiskAssessment:
    return RiskAssessment(
        triggered_signals=[
            TriggeredSignal(name=SignalName.IMPOSSIBLE_TRAVEL, weight=0.55, reason="Impossible travel"),
            TriggeredSignal(name=SignalName.VPN_OR_TOR, weight=0.35, reason="VPN/Tor"),
        ],
        rule_score=0.9,
        ml_score=0.88,
        hybrid_score=0.89,
        risk_score=0.89,
        risk_tier=RiskTier.CRITICAL,
        retrieval_queries=["critical suspicious login response"],
        deterministic_overrides=[],
    )


def _build_retrieved() -> RetrievedContext:
    return RetrievedContext(
        policy_chunks=[
            DocumentChunk(
                chunk_id="p-1",
                text="Critical combinations require containment or escalation.",
                doc_type=DocumentType.POLICY,
                source="internal_policy",
            )
        ],
        case_matches=[],
    )


def test_llm_ranked_actions_are_post_validated_against_allowed_actions():
    result = DecisionAgent(chat_provider=ValidRanker()).run(
        _build_request(),
        _build_assessment(),
        _build_retrieved(),
    )
    assert result.decision_source == "llm+policy"
    assert result.recommended_action.value == "escalate"
    assert all(item["action"] != "allow" for item in result.ranked_action_proposals)


def test_invalid_llm_output_falls_back_to_deterministic_decision():
    result = DecisionAgent(chat_provider=InvalidRanker()).run(
        _build_request(),
        _build_assessment(),
        _build_retrieved(),
    )
    assert result.decision_source == "deterministic"
    assert result.ranked_action_proposals

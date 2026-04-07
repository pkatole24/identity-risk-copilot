from identity_risk_copilot.agents.risk_agent import RiskAgent
from identity_risk_copilot.schemas import CopilotRequest


def test_risk_agent_returns_hybrid_scores():
    request = CopilotRequest.model_validate(
        {
            "login_event": {
                "user_id": "test-user",
                "timestamp": "2026-03-21T01:00:00Z",
                "device_id": "device-1",
                "device_type": "laptop",
                "browser": "Chrome",
                "os": "Windows",
                "ip_country": "US",
                "city": "Seattle",
                "login_success": True,
                "failed_attempts_before_success": 4,
                "is_new_device": True,
                "is_new_location": True,
                "vpn_or_tor_flag": True,
                "impossible_travel_flag": True,
                "hour_of_day": 2,
            },
            "account_context": {
                "user_id": "test-user",
                "account_age_days": 365,
                "trusted_devices": 2,
                "avg_login_hour": 9,
                "prior_password_resets": 0,
                "prior_mfa_changes": 0,
            },
            "post_login_actions": {
                "password_change": False,
                "mfa_disable_attempt": True,
                "email_change": False,
                "sensitive_action_attempt": False,
                "password_reset_before_login": False,
            },
        }
    )
    assessment = RiskAgent().run(request)
    assert 0.0 <= assessment.rule_score <= 1.0
    assert 0.0 <= assessment.ml_score <= 1.0
    assert 0.0 <= assessment.hybrid_score <= 1.0
    assert assessment.risk_score == assessment.hybrid_score
    assert assessment.deterministic_overrides

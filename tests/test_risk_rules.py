from identity_risk_copilot.models.risk_rules import PolicyConstraintEngine, RiskEngine
from identity_risk_copilot.schemas import Action, CopilotRequest, RiskTier


def build_request(**overrides):
    payload = {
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
            "failed_attempts_before_success": 0,
            "is_new_device": False,
            "is_new_location": False,
            "vpn_or_tor_flag": False,
            "impossible_travel_flag": False,
            "hour_of_day": 9,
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
            "mfa_disable_attempt": False,
            "email_change": False,
            "sensitive_action_attempt": False,
            "password_reset_before_login": False,
        },
    }
    for section, values in overrides.items():
        payload[section].update(values)
    return CopilotRequest.model_validate(payload)


def test_signal_extraction_and_tier_mapping():
    engine = RiskEngine()
    request = build_request(
        login_event={
            "is_new_device": True,
            "failed_attempts_before_success": 4,
            "hour_of_day": 2,
        }
    )
    assessment = engine.assess(request)
    assert {signal.name.value for signal in assessment.triggered_signals} == {
        "new_device",
        "failed_attempts",
        "unusual_login_time",
    }
    assert assessment.risk_tier == RiskTier.HIGH
    assert assessment.rule_score == assessment.risk_score
    assert assessment.hybrid_score == assessment.risk_score


def test_policy_constraints_block_allow_for_impossible_travel():
    engine = RiskEngine()
    constraints = PolicyConstraintEngine()
    request = build_request(
        login_event={
            "is_new_device": True,
            "is_new_location": True,
            "vpn_or_tor_flag": True,
            "impossible_travel_flag": True,
        }
    )
    assessment = engine.assess(request)
    allowed_actions, applied = constraints.allowed_actions(request, assessment)
    assert Action.ALLOW not in allowed_actions
    assert Action.TEMPORARY_LOCK in allowed_actions
    assert applied


def test_hard_overrides_escalate_critical_combinations():
    engine = RiskEngine()
    request = build_request(
        login_event={"vpn_or_tor_flag": True, "impossible_travel_flag": True},
        post_login_actions={"mfa_disable_attempt": True},
    )
    triggered = engine.extract_signals(request)
    overridden_score, overrides = engine.apply_hard_overrides(request, triggered, proposed_score=0.4)
    assert overridden_score >= 0.9
    assert overrides

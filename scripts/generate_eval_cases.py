from __future__ import annotations

import json
from pathlib import Path


def build_case(
    *,
    case_id: str,
    description: str,
    expected_risk_tier: str,
    expected_action: str,
    failed_attempts: int = 0,
    is_new_device: bool = False,
    is_new_location: bool = False,
    vpn_or_tor_flag: bool = False,
    impossible_travel_flag: bool = False,
    hour_of_day: int = 9,
    avg_login_hour: int = 9,
    password_reset_before_login: bool = False,
    mfa_disable_attempt: bool = False,
    email_change: bool = False,
    sensitive_action_attempt: bool = False,
) -> dict:
    return {
        "case_id": case_id,
        "description": description,
        "expected_risk_tier": expected_risk_tier,
        "expected_action": expected_action,
        "login_event": {
            "user_id": case_id,
            "timestamp": "2026-03-21T12:00:00Z",
            "device_id": f"{case_id}-device",
            "device_type": "laptop",
            "browser": "Chrome",
            "os": "Windows",
            "ip_country": "US",
            "city": "Seattle",
            "login_success": True,
            "failed_attempts_before_success": failed_attempts,
            "is_new_device": is_new_device,
            "is_new_location": is_new_location,
            "vpn_or_tor_flag": vpn_or_tor_flag,
            "impossible_travel_flag": impossible_travel_flag,
            "hour_of_day": hour_of_day,
        },
        "account_context": {
            "user_id": case_id,
            "account_age_days": 365,
            "trusted_devices": 2,
            "avg_login_hour": avg_login_hour,
            "prior_password_resets": 0,
            "prior_mfa_changes": 0,
        },
        "post_login_actions": {
            "password_change": False,
            "mfa_disable_attempt": mfa_disable_attempt,
            "email_change": email_change,
            "sensitive_action_attempt": sensitive_action_attempt,
            "password_reset_before_login": password_reset_before_login,
        },
    }


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    destination = root / "eval" / "test_cases.generated.json"
    cases = [
        build_case(
            case_id=f"generated-{index:03d}",
            description="Generated evaluation case.",
            expected_risk_tier=tier,
            expected_action=action,
            failed_attempts=failed_attempts,
            is_new_device=is_new_device,
            is_new_location=is_new_location,
            vpn_or_tor_flag=vpn,
            impossible_travel_flag=travel,
            hour_of_day=hour,
            avg_login_hour=avg_hour,
            password_reset_before_login=password_reset,
            mfa_disable_attempt=mfa_disable,
            sensitive_action_attempt=sensitive,
            email_change=email_change,
        )
        for index, (
            tier,
            action,
            failed_attempts,
            is_new_device,
            is_new_location,
            vpn,
            travel,
            hour,
            avg_hour,
            password_reset,
            mfa_disable,
            sensitive,
            email_change,
        ) in enumerate(
            [
                ("low", "allow", 0, False, False, False, False, 9, 9, False, False, False, False),
                ("medium", "require_mfa", 4, True, False, False, False, 10, 9, False, False, False, False),
                ("medium", "force_password_reset", 1, False, True, False, False, 18, 10, True, False, False, False),
                ("high", "force_password_reset", 5, True, True, False, False, 3, 10, False, False, False, False),
                ("critical", "temporary_lock", 4, True, True, True, True, 2, 9, False, False, False, False),
                ("critical", "escalate", 2, True, True, True, True, 1, 8, False, True, True, True),
            ]
            * 5,
            start=1,
        )
    ]
    destination.write_text(json.dumps(cases, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

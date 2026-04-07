from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import streamlit as st

from identity_risk_copilot.overrides import save_analyst_override
from identity_risk_copilot.schemas import Action, AccountContext, CopilotRequest, LoginEvent, PostLoginActions
from identity_risk_copilot.workflow import build_default_copilot


def build_request() -> CopilotRequest:
    st.sidebar.header("Login Event")
    user_id = st.sidebar.text_input("User ID", value="demo-user")
    hour_of_day = st.sidebar.slider("Hour of day", min_value=0, max_value=23, value=2)
    failed_attempts = st.sidebar.slider("Failed attempts", min_value=0, max_value=10, value=4)

    is_new_device = st.sidebar.checkbox("New device", value=True)
    is_new_location = st.sidebar.checkbox("New location", value=True)
    vpn_or_tor_flag = st.sidebar.checkbox("VPN or Tor", value=True)
    impossible_travel_flag = st.sidebar.checkbox("Impossible travel", value=False)

    st.sidebar.header("Account Context")
    avg_login_hour = st.sidebar.slider("Average login hour", min_value=0, max_value=23, value=9)
    account_age_days = st.sidebar.number_input("Account age days", min_value=1, value=365)
    trusted_devices = st.sidebar.slider("Trusted devices", min_value=0, max_value=10, value=2)

    st.sidebar.header("Post-login Actions")
    password_reset_before_login = st.sidebar.checkbox("Password reset before login", value=False)
    mfa_disable_attempt = st.sidebar.checkbox("MFA disable attempt", value=False)
    email_change = st.sidebar.checkbox("Email change", value=False)
    sensitive_action_attempt = st.sidebar.checkbox("Sensitive action attempt", value=False)

    return CopilotRequest(
        login_event=LoginEvent(
            user_id=user_id,
            timestamp="2026-03-21T00:00:00Z",
            device_id="streamlit-device",
            device_type="laptop",
            browser="Chrome",
            os="Windows",
            ip_country="US",
            city="Seattle",
            login_success=True,
            failed_attempts_before_success=failed_attempts,
            is_new_device=is_new_device,
            is_new_location=is_new_location,
            vpn_or_tor_flag=vpn_or_tor_flag,
            impossible_travel_flag=impossible_travel_flag,
            hour_of_day=hour_of_day,
        ),
        account_context=AccountContext(
            user_id=user_id,
            account_age_days=account_age_days,
            trusted_devices=trusted_devices,
            avg_login_hour=avg_login_hour,
            prior_password_resets=0,
            prior_mfa_changes=0,
        ),
        post_login_actions=PostLoginActions(
            password_reset_before_login=password_reset_before_login,
            mfa_disable_attempt=mfa_disable_attempt,
            email_change=email_change,
            sensitive_action_attempt=sensitive_action_attempt,
            password_change=False,
        ),
    )


def main() -> None:
    st.set_page_config(page_title="Identity Risk Copilot", layout="wide")
    st.title("Identity Risk Copilot")
    st.caption("Hybrid risk scoring (rules + interpretable ML), policy-aware retrieval, and analyst-ready explanations.")

    request = build_request()
    copilot = build_default_copilot()
    if "response" not in st.session_state:
        st.session_state["response"] = None

    if st.button("Assess Login", type="primary"):
        st.session_state["response"] = copilot.evaluate(request)

    response = st.session_state["response"]
    if response is not None:
        st.subheader("Decision")
        col1, col2, col3 = st.columns(3)
        col1.metric("Risk Tier", response.risk_tier.value.title())
        col2.metric("Recommended Action", response.recommended_action.value)
        col3.metric("Confidence", f"{response.confidence:.2f}")
        st.caption(f"Decision source: {response.decision_source}")

        st.subheader("Risk Scores")
        s1, s2, s3 = st.columns(3)
        s1.metric("Rules-only", f"{response.rule_score:.2f}")
        s2.metric("ML-only", f"{response.ml_score:.2f}")
        s3.metric("Hybrid", f"{response.hybrid_score:.2f}")
        if response.deterministic_policy_overrides:
            st.warning("Deterministic policy overrides were triggered.")
            for override in response.deterministic_policy_overrides:
                st.write(f"- {override}")
        else:
            st.info("No deterministic policy overrides were triggered.")

        st.subheader("Triggered Signals")
        if response.triggered_signals:
            for signal in response.triggered_signals:
                st.write(f"- `{signal.name.value}` ({signal.weight:.2f}): {signal.reason}")
        else:
            st.write("No suspicious signals were triggered.")

        st.subheader("Explanation")
        st.write(response.risk_assessment_summary)

        st.markdown("**Evidence For**")
        if response.evidence_for:
            for item in response.evidence_for:
                st.write(f"- {item}")
        else:
            st.write("- none")

        st.markdown("**Evidence Against**")
        if response.evidence_against:
            for item in response.evidence_against:
                st.write(f"- {item}")
        else:
            st.write("- none")

        st.markdown("**Missing Information**")
        if response.missing_information:
            for item in response.missing_information:
                st.write(f"- {item}")
        else:
            st.write("- none")

        with st.expander("Raw explanation text"):
            st.write(response.explanation)

        st.subheader("Policy References")
        for reference in response.policy_references:
            st.write(f"- `{reference['source']}` / `{reference['chunk_id']}`")
            st.caption(reference["text"])

        st.subheader("Similar Cases")
        for case in response.similar_cases:
            st.write(f"- `{case['chunk_id']}` from `{case['source']}`")
            st.caption(case["text"])

        st.subheader("Ranked Action Proposals")
        if response.ranked_action_proposals:
            for proposal in response.ranked_action_proposals:
                st.write(
                    f"- #{proposal.get('rank')} `{proposal.get('action')}` "
                    f"(confidence={proposal.get('confidence')})"
                )
                st.caption(
                    f"Rationale: {proposal.get('rationale', '')} "
                    f"Uncertainty: {proposal.get('uncertainty', '')}"
                )
        else:
            st.write("No action proposals were available.")

        st.subheader("Analyst Override")
        override_action = st.selectbox(
            "Override action",
            options=[action.value for action in Action],
            index=[action.value for action in Action].index(response.recommended_action.value),
        )
        if st.button("Save Override"):
            destination = save_analyst_override(response, Action(override_action))
            st.success(f"Override saved to {destination}")


if __name__ == "__main__":
    main()

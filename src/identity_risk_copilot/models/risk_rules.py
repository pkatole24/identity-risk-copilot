from __future__ import annotations

from dataclasses import dataclass

from identity_risk_copilot.schemas import (
    Action,
    CopilotRequest,
    RiskAssessment,
    RiskTier,
    SignalName,
    TriggeredSignal,
)


@dataclass(frozen=True)
class SignalRule:
    weight: float
    reason_template: str


class RiskEngine:
    SIGNAL_RULES: dict[SignalName, SignalRule] = {
        SignalName.NEW_DEVICE: SignalRule(0.25, "Login came from a new device."),
        SignalName.NEW_LOCATION: SignalRule(0.20, "Login came from a new location."),
        SignalName.VPN_OR_TOR: SignalRule(0.35, "Anonymous network usage was detected."),
        SignalName.IMPOSSIBLE_TRAVEL: SignalRule(
            0.55, "Impossible travel was detected for the login sequence."
        ),
        SignalName.FAILED_ATTEMPTS: SignalRule(
            0.20, "Multiple failed attempts preceded the successful login."
        ),
        SignalName.UNUSUAL_LOGIN_TIME: SignalRule(
            0.15, "Login time deviates materially from the user's normal pattern."
        ),
        SignalName.PASSWORD_RESET_BEFORE_LOGIN: SignalRule(
            0.25, "A password reset occurred shortly before the login."
        ),
        SignalName.MFA_DISABLE_ATTEMPT: SignalRule(
            0.40, "An MFA disable attempt was observed after the login."
        ),
    }

    def assess(self, request: CopilotRequest) -> RiskAssessment:
        triggered = self.extract_signals(request)
        score = self.score_from_signals(triggered)
        tier = self.score_to_tier(score)
        queries = self.build_queries(request, tier, triggered)
        return RiskAssessment(
            triggered_signals=triggered,
            rule_score=score,
            ml_score=score,
            hybrid_score=score,
            risk_score=score,
            risk_tier=tier,
            retrieval_queries=queries,
            deterministic_overrides=[],
        )

    def score_from_signals(self, triggered: list[TriggeredSignal]) -> float:
        return min(1.0, round(sum(signal.weight for signal in triggered), 2))

    def extract_signals(self, request: CopilotRequest) -> list[TriggeredSignal]:
        event = request.login_event
        account = request.account_context
        post = request.post_actions

        triggered: list[TriggeredSignal] = []
        if event.is_new_device:
            triggered.append(self._signal(SignalName.NEW_DEVICE))
        if event.is_new_location:
            triggered.append(self._signal(SignalName.NEW_LOCATION))
        if event.vpn_or_tor_flag:
            triggered.append(self._signal(SignalName.VPN_OR_TOR))
        if event.impossible_travel_flag:
            triggered.append(self._signal(SignalName.IMPOSSIBLE_TRAVEL))
        if event.failed_attempts_before_success >= 4:
            triggered.append(self._signal(SignalName.FAILED_ATTEMPTS))
        hour_delta = abs(event.hour_of_day - account.avg_login_hour)
        if min(hour_delta, 24 - hour_delta) >= 6:
            triggered.append(self._signal(SignalName.UNUSUAL_LOGIN_TIME))
        if post.password_reset_before_login:
            triggered.append(self._signal(SignalName.PASSWORD_RESET_BEFORE_LOGIN))
        if post.mfa_disable_attempt:
            triggered.append(self._signal(SignalName.MFA_DISABLE_ATTEMPT))
        return triggered

    def score_to_tier(self, score: float) -> RiskTier:
        if score < 0.30:
            return RiskTier.LOW
        if score < 0.60:
            return RiskTier.MEDIUM
        if score < 0.80:
            return RiskTier.HIGH
        return RiskTier.CRITICAL

    def build_queries(
        self,
        request: CopilotRequest,
        tier: RiskTier,
        triggered: list[TriggeredSignal],
    ) -> list[str]:
        signal_terms = [signal.name.value for signal in triggered]
        queries = [
            f"{tier.value} suspicious login response",
            f"{' '.join(signal_terms) or 'normal login'} policy guidance",
        ]
        if request.post_actions.sensitive_action_attempt or request.post_actions.mfa_disable_attempt:
            queries.append("post-login account protection escalation")
        return queries

    def _signal(self, signal_name: SignalName) -> TriggeredSignal:
        rule = self.SIGNAL_RULES[signal_name]
        return TriggeredSignal(name=signal_name, weight=rule.weight, reason=rule.reason_template)

    def apply_hard_overrides(
        self,
        request: CopilotRequest,
        triggered: list[TriggeredSignal],
        proposed_score: float,
    ) -> tuple[float, list[str]]:
        signal_names = {signal.name for signal in triggered}
        overrides: list[str] = []
        score = proposed_score

        if (
            SignalName.IMPOSSIBLE_TRAVEL in signal_names
            and SignalName.VPN_OR_TOR in signal_names
        ):
            score = max(score, 0.95)
            overrides.append(
                "Deterministic override: impossible travel with VPN/Tor forces critical containment posture."
            )

        if request.post_actions.mfa_disable_attempt:
            score = max(score, 0.9)
            overrides.append(
                "Deterministic override: MFA disable attempt is treated as a critical security signal."
            )

        if (
            request.post_actions.password_reset_before_login
            and SignalName.IMPOSSIBLE_TRAVEL in signal_names
        ):
            score = max(score, 0.9)
            overrides.append(
                "Deterministic override: password reset abuse combined with impossible travel is critical."
            )

        return round(min(1.0, score), 2), overrides


class PolicyConstraintEngine:
    TIER_ACTIONS: dict[RiskTier, list[Action]] = {
        RiskTier.LOW: [Action.ALLOW, Action.REQUIRE_MFA],
        RiskTier.MEDIUM: [Action.REQUIRE_MFA, Action.FORCE_PASSWORD_RESET],
        RiskTier.HIGH: [Action.FORCE_PASSWORD_RESET, Action.TEMPORARY_LOCK, Action.ESCALATE],
        RiskTier.CRITICAL: [Action.TEMPORARY_LOCK, Action.ESCALATE],
    }

    def allowed_actions(
        self,
        request: CopilotRequest,
        assessment: RiskAssessment,
    ) -> tuple[list[Action], list[str]]:
        allowed = list(self.TIER_ACTIONS[assessment.risk_tier])
        constraints: list[str] = []
        signal_names = {signal.name for signal in assessment.triggered_signals}

        if signal_names.intersection(
            {
                SignalName.IMPOSSIBLE_TRAVEL,
                SignalName.MFA_DISABLE_ATTEMPT,
                SignalName.PASSWORD_RESET_BEFORE_LOGIN,
            }
        ):
            constraints.append("Allow is blocked by severe signal policy.")
            allowed = [action for action in allowed if action != Action.ALLOW]

        if assessment.risk_tier in {RiskTier.HIGH, RiskTier.CRITICAL}:
            constraints.append("High-risk tiers cannot silently allow access.")
            allowed = [action for action in allowed if action != Action.ALLOW]

        if (
            SignalName.IMPOSSIBLE_TRAVEL in signal_names
            and SignalName.VPN_OR_TOR in signal_names
        ):
            constraints.append(
                "Impossible travel combined with VPN/Tor requires containment."
            )
            allowed = [
                action
                for action in allowed
                if action in {Action.TEMPORARY_LOCK, Action.ESCALATE}
            ]

        if (
            request.post_actions.sensitive_action_attempt
            and Action.TEMPORARY_LOCK not in allowed
            and assessment.risk_tier in {RiskTier.HIGH, RiskTier.CRITICAL}
        ):
            constraints.append("Sensitive post-login activity requires containment or escalation.")
            allowed.append(Action.TEMPORARY_LOCK)

        if (
            request.post_actions.mfa_disable_attempt
            and Action.ESCALATE not in allowed
        ):
            constraints.append("MFA disable attempts require analyst escalation.")
            allowed.append(Action.ESCALATE)

        if (
            request.post_actions.password_reset_before_login
            and assessment.risk_tier == RiskTier.MEDIUM
            and Action.FORCE_PASSWORD_RESET in self.TIER_ACTIONS[RiskTier.MEDIUM]
        ):
            constraints.append("Password reset abuse prefers forcing a fresh reset.")
            allowed = [Action.FORCE_PASSWORD_RESET] + [
                action for action in allowed if action != Action.FORCE_PASSWORD_RESET
            ]

        ordered_unique: list[Action] = []
        for action in allowed:
            if action not in ordered_unique:
                ordered_unique.append(action)
        return ordered_unique, constraints

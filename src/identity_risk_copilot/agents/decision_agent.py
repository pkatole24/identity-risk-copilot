from __future__ import annotations

import json

from identity_risk_copilot.models.risk_rules import PolicyConstraintEngine
from identity_risk_copilot.schemas import (
    Action,
    CopilotRequest,
    DecisionResult,
    RetrievedContext,
    RiskAssessment,
    RiskTier,
    SignalName,
)


class DecisionAgent:
    def __init__(
        self,
        constraint_engine: PolicyConstraintEngine | None = None,
        chat_provider=None,
    ) -> None:
        self.constraint_engine = constraint_engine or PolicyConstraintEngine()
        self.chat_provider = chat_provider

    def run(
        self,
        request: CopilotRequest,
        assessment: RiskAssessment,
        retrieved: RetrievedContext,
    ) -> DecisionResult:
        allowed_actions, constraints = self.constraint_engine.allowed_actions(request, assessment)
        deterministic_action = self._choose_action(request, assessment, allowed_actions, retrieved)
        action = deterministic_action
        decision_source = "deterministic"

        proposals = self._rank_actions_with_llm(
            request=request,
            assessment=assessment,
            retrieved=retrieved,
            allowed_actions=allowed_actions,
        )
        if proposals:
            action = proposals[0]["action"]
            decision_source = "llm+policy"
        else:
            proposals = self._rank_actions_deterministic(
                allowed_actions=allowed_actions,
                chosen_action=deterministic_action,
            )

        reasoning = self._build_reasoning(request, assessment, retrieved, action)
        if decision_source != "deterministic":
            reasoning.append("Final action selected from LLM-ranked proposals after policy validation.")
        else:
            reasoning.append("LLM proposal path unavailable or invalid; deterministic fallback used.")
        confidence = self._confidence(assessment, retrieved, action)
        return DecisionResult(
            recommended_action=action,
            confidence=confidence,
            reasoning_points=reasoning,
            policy_constraints_applied=constraints,
            candidate_actions=allowed_actions,
            ranked_action_proposals=[
                {
                    "rank": index + 1,
                    "action": item["action"].value,
                    "confidence": item["confidence"],
                    "rationale": item["rationale"],
                    "uncertainty": item.get("uncertainty", ""),
                }
                for index, item in enumerate(proposals)
            ],
            decision_source=decision_source,
        )

    def _rank_actions_with_llm(
        self,
        request: CopilotRequest,
        assessment: RiskAssessment,
        retrieved: RetrievedContext,
        allowed_actions: list[Action],
    ) -> list[dict] | None:
        if self.chat_provider is None:
            return None

        system_prompt = (
            "You are a security decision copilot. "
            "Return JSON only with key ranked_actions. "
            "ranked_actions must be a list of objects with keys: action, confidence, rationale, uncertainty. "
            "Use only actions from allowed_actions. Keep rationale and uncertainty concise."
        )
        payload = {
            "risk": {
                "tier": assessment.risk_tier.value,
                "rule_score": assessment.rule_score,
                "ml_score": assessment.ml_score,
                "hybrid_score": assessment.hybrid_score,
                "signals": [signal.name.value for signal in assessment.triggered_signals],
                "deterministic_overrides": assessment.deterministic_overrides,
            },
            "request": {
                "post_login_actions": request.post_actions.model_dump(mode="json"),
            },
            "allowed_actions": [action.value for action in allowed_actions],
            "policy_evidence": [
                {
                    "chunk_id": chunk.chunk_id,
                    "source": chunk.source,
                    "text": chunk.text[:220],
                }
                for chunk in retrieved.policy_chunks[:4]
            ],
            "similar_cases": [
                {
                    "chunk_id": chunk.chunk_id,
                    "text": chunk.text[:180],
                }
                for chunk in retrieved.case_matches[:3]
            ],
        }
        try:
            response = self.chat_provider.generate_text(
                system_prompt=system_prompt,
                user_prompt=json.dumps(payload, ensure_ascii=True),
            )
        except Exception:
            return None

        parsed = self._parse_json_object(response)
        if not parsed:
            return None
        ranked = parsed.get("ranked_actions")
        if not isinstance(ranked, list):
            return None

        allowed_set = set(allowed_actions)
        proposals: list[dict] = []
        seen: set[Action] = set()
        for item in ranked:
            if not isinstance(item, dict):
                continue
            raw_action = str(item.get("action", "")).strip().lower()
            try:
                action = Action(raw_action)
            except ValueError:
                continue
            if action not in allowed_set or action in seen:
                continue
            seen.add(action)
            confidence = item.get("confidence", 0.0)
            try:
                confidence_value = float(confidence)
            except (TypeError, ValueError):
                confidence_value = 0.0
            confidence_value = round(max(0.0, min(1.0, confidence_value)), 2)
            rationale = str(item.get("rationale", "")).strip()
            uncertainty = str(item.get("uncertainty", "")).strip()
            if not rationale:
                rationale = "Grounded recommendation from retrieved policy/case context."
            proposals.append(
                {
                    "action": action,
                    "confidence": confidence_value,
                    "rationale": rationale[:180],
                    "uncertainty": uncertainty[:120],
                }
            )

        return proposals or None

    def _rank_actions_deterministic(
        self,
        allowed_actions: list[Action],
        chosen_action: Action,
    ) -> list[dict]:
        ordered = [chosen_action] + [action for action in allowed_actions if action != chosen_action]
        proposals: list[dict] = []
        for index, action in enumerate(ordered):
            confidence = round(max(0.2, 0.82 - (0.12 * index)), 2)
            proposals.append(
                {
                    "action": action,
                    "confidence": confidence,
                    "rationale": "Deterministic fallback ranking after policy constraints.",
                    "uncertainty": "LLM proposal unavailable or invalid.",
                }
            )
        return proposals

    @staticmethod
    def _parse_json_object(text: str) -> dict | None:
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return None
        try:
            parsed = json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return None
        return parsed if isinstance(parsed, dict) else None

    def _choose_action(
        self,
        request: CopilotRequest,
        assessment: RiskAssessment,
        allowed_actions: list[Action],
        retrieved: RetrievedContext,
    ) -> Action:
        signal_names = {signal.name for signal in assessment.triggered_signals}
        if request.post_actions.mfa_disable_attempt and Action.ESCALATE in allowed_actions:
            return Action.ESCALATE
        if request.post_actions.sensitive_action_attempt and Action.TEMPORARY_LOCK in allowed_actions:
            return Action.TEMPORARY_LOCK
        if (
            SignalName.PASSWORD_RESET_BEFORE_LOGIN in signal_names
            and Action.FORCE_PASSWORD_RESET in allowed_actions
        ):
            return Action.FORCE_PASSWORD_RESET

        evidence_ranked = self._actions_ranked_by_policy_evidence(retrieved, allowed_actions)
        if evidence_ranked:
            return evidence_ranked[0]

        if assessment.risk_tier == RiskTier.CRITICAL and Action.TEMPORARY_LOCK in allowed_actions:
            return Action.TEMPORARY_LOCK
        return allowed_actions[0]

    def _actions_ranked_by_policy_evidence(
        self,
        retrieved: RetrievedContext,
        allowed_actions: list[Action],
    ) -> list[Action]:
        scores: dict[Action, float] = {action: 0.0 for action in allowed_actions}
        for index, chunk in enumerate(retrieved.policy_chunks):
            source_weight = 2.0 if (chunk.source_type or "").lower() == "internal_policy" else 1.0
            rank_weight = max(0.5, 1.3 - (0.2 * index))
            chunk_actions = list(chunk.action_tags)
            for raw_action in chunk.candidate_actions:
                normalized = raw_action.lower()
                if normalized == "password_reset":
                    chunk_actions.append(Action.FORCE_PASSWORD_RESET)
                elif normalized == "reauthenticate":
                    chunk_actions.append(Action.REQUIRE_MFA)
            for action in chunk_actions:
                if action in scores:
                    scores[action] += source_weight * rank_weight
        ranked = [item[0] for item in sorted(scores.items(), key=lambda item: item[1], reverse=True)]
        return [action for action in ranked if scores[action] > 0]

    def _build_reasoning(
        self,
        request: CopilotRequest,
        assessment: RiskAssessment,
        retrieved: RetrievedContext,
        action: Action,
    ) -> list[str]:
        points = [
            (
                f"Risk tier is {assessment.risk_tier.value} "
                f"(rule={assessment.rule_score:.2f}, ml={assessment.ml_score:.2f}, "
                f"hybrid={assessment.hybrid_score:.2f})."
            ),
            "Signals observed: "
            + ", ".join(signal.name.value for signal in assessment.triggered_signals)
            if assessment.triggered_signals
            else "No suspicious signals were triggered.",
            f"Recommended action is {action.value} after policy constraints were applied.",
        ]
        if assessment.deterministic_overrides:
            points.append(
                "Deterministic policy overrides were triggered: "
                + "; ".join(assessment.deterministic_overrides)
            )
        if retrieved.policy_chunks:
            points.append(f"Retrieved {len(retrieved.policy_chunks)} policy chunks for grounding.")
        if retrieved.case_matches:
            points.append(f"Matched {len(retrieved.case_matches)} similar historical cases.")
        if request.post_actions.sensitive_action_attempt:
            points.append("Sensitive post-login activity increased the need for containment.")
        return points

    def _confidence(
        self,
        assessment: RiskAssessment,
        retrieved: RetrievedContext,
        action: Action,
    ) -> float:
        base = 0.55 + (assessment.risk_score * 0.25)
        grounding_bonus = min(0.15, 0.03 * len(retrieved.policy_chunks) + 0.02 * len(retrieved.case_matches))
        action_bonus = 0.05 if action in {Action.TEMPORARY_LOCK, Action.ESCALATE} else 0.0
        return round(min(0.97, base + grounding_bonus + action_bonus), 2)

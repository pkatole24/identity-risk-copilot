from __future__ import annotations

import json
import re

from identity_risk_copilot.schemas import CopilotRequest, CopilotResponse, DecisionResult, RetrievedContext, RiskAssessment


class ExplanationAgent:
    def __init__(self, chat_provider) -> None:
        self.chat_provider = chat_provider

    def run(
        self,
        request: CopilotRequest,
        assessment: RiskAssessment,
        retrieved: RetrievedContext,
        decision: DecisionResult,
    ) -> CopilotResponse:
        policy_references = [
            {
                "chunk_id": chunk.chunk_id,
                "source": chunk.source,
                "source_type": chunk.source_type,
                "title": chunk.title,
                "url": chunk.url,
                "section": chunk.section,
                "retrieval_tags": chunk.retrieval_tags,
                "signals": chunk.signals,
                "risk_level_hint": chunk.risk_level_hint,
                "text": chunk.text,
            }
            for chunk in retrieved.policy_chunks
        ]
        similar_cases = [
            {
                "chunk_id": chunk.chunk_id,
                "source": chunk.source,
                "text": chunk.text,
            }
            for chunk in retrieved.case_matches
        ]
        structured = self._compose_explanation(
            request,
            assessment,
            decision,
            policy_references,
            similar_cases,
        )
        explanation = self._render_explanation_text(structured)
        return CopilotResponse(
            risk_tier=assessment.risk_tier,
            rule_score=assessment.rule_score,
            ml_score=assessment.ml_score,
            hybrid_score=assessment.hybrid_score,
            recommended_action=decision.recommended_action,
            confidence=decision.confidence,
            explanation=explanation,
            risk_assessment_summary=structured["risk_assessment_summary"],
            evidence_for=structured["evidence_for"],
            evidence_against=structured["evidence_against"],
            missing_information=structured["missing_information"],
            triggered_signals=assessment.triggered_signals,
            ranked_action_proposals=decision.ranked_action_proposals,
            decision_source=decision.decision_source,
            policy_references=policy_references,
            similar_cases=similar_cases,
            deterministic_policy_overrides=assessment.deterministic_overrides,
            analyst_override=None,
        )

    def _compose_explanation(
        self,
        request: CopilotRequest,
        assessment: RiskAssessment,
        decision: DecisionResult,
        policy_references: list[dict],
        similar_cases: list[dict],
    ) -> dict:
        fallback = self._compose_template_explanation_structured(
            assessment=assessment,
            decision=decision,
            policy_references=policy_references,
            similar_cases=similar_cases,
        )
        try:
            llm_explanation = self._compose_llm_explanation(
                request=request,
                assessment=assessment,
                decision=decision,
                policy_references=policy_references,
                similar_cases=similar_cases,
            )
            return llm_explanation or fallback
        except Exception:
            return fallback

    def _compose_llm_explanation(
        self,
        request: CopilotRequest,
        assessment: RiskAssessment,
        decision: DecisionResult,
        policy_references: list[dict],
        similar_cases: list[dict],
    ) -> dict | None:
        policy_ids = {str(item["chunk_id"]) for item in policy_references}
        case_ids = {str(item["chunk_id"]) for item in similar_cases}

        system_prompt = (
            "You are a security analyst copilot. "
            "Return JSON only with keys: risk_assessment_summary, evidence_for, "
            "evidence_against, missing_information, policy_references, similar_cases. "
            "risk_assessment_summary must be 2-3 concise sentences: "
            "1) risk/benign posture and recommended action, "
            "2) key reason grounded in provided evidence, "
            "3) main uncertainty/tradeoff when relevant. "
            "Each list should have concise analyst-facing bullet strings. "
            "Only cite IDs present in the provided evidence lists."
        )

        payload = {
            "request": {
                "user_id": request.login_event.user_id,
                "country": request.login_event.ip_country,
                "city": request.login_event.city,
                "hour_of_day": request.login_event.hour_of_day,
            },
            "risk": {
                "risk_tier": assessment.risk_tier.value,
                "rule_score": assessment.rule_score,
                "ml_score": assessment.ml_score,
                "hybrid_score": assessment.hybrid_score,
                "triggered_signals": [signal.name.value for signal in assessment.triggered_signals],
                "deterministic_overrides": assessment.deterministic_overrides,
            },
            "decision": {
                "recommended_action": decision.recommended_action.value,
                "confidence": decision.confidence,
                "constraints": decision.policy_constraints_applied,
            },
            "policy_evidence": [
                {
                    "chunk_id": item["chunk_id"],
                    "title": item.get("title"),
                    "source": item.get("source"),
                    "text": str(item.get("text", ""))[:320],
                }
                for item in policy_references
            ],
            "similar_cases": [
                {
                    "chunk_id": item["chunk_id"],
                    "source": item.get("source"),
                    "text": str(item.get("text", ""))[:220],
                }
                for item in similar_cases
            ],
        }

        response_text = self.chat_provider.generate_text(
            system_prompt=system_prompt,
            user_prompt=json.dumps(payload, ensure_ascii=True),
        )
        parsed = self._parse_llm_json(response_text)
        if parsed is None:
            return None

        raw_summary_field = parsed.get("risk_assessment_summary", "")
        if isinstance(raw_summary_field, list):
            raw_summary = " ".join(
                item.strip() for item in raw_summary_field if isinstance(item, str) and item.strip()
            )
        else:
            raw_summary = str(raw_summary_field).strip()
        if not raw_summary:
            return None

        evidence_ids = parsed.get("policy_references", [])
        similar_case_ids = parsed.get("similar_cases", [])
        if not isinstance(evidence_ids, list) or not isinstance(similar_case_ids, list):
            return None

        valid_evidence = [item for item in evidence_ids if isinstance(item, str) and item in policy_ids]
        valid_cases = [item for item in similar_case_ids if isinstance(item, str) and item in case_ids]
        if policy_references and not valid_evidence:
            return None

        evidence_for = self._sanitize_text_list(parsed.get("evidence_for"))
        evidence_against = self._sanitize_text_list(parsed.get("evidence_against"))
        missing_information = self._sanitize_text_list(parsed.get("missing_information"))
        summary = self._normalize_summary(
            raw_summary=raw_summary,
            assessment=assessment,
            decision=decision,
            evidence_for=evidence_for,
            evidence_against=evidence_against,
            missing_information=missing_information,
            policy_references=valid_evidence,
            similar_cases=valid_cases,
        )

        return {
            "risk_assessment_summary": summary,
            "evidence_for": evidence_for,
            "evidence_against": evidence_against,
            "missing_information": missing_information,
            "policy_references": valid_evidence,
            "similar_cases": valid_cases,
        }

    @staticmethod
    def _parse_llm_json(text: str) -> dict | None:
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

    @staticmethod
    def _sanitize_text_list(raw: object, max_items: int = 4, max_chars: int = 180) -> list[str]:
        if not isinstance(raw, list):
            return []
        output: list[str] = []
        for item in raw:
            if not isinstance(item, str):
                continue
            cleaned = item.strip()
            if not cleaned:
                continue
            if " " not in cleaned and len(cleaned) >= 3:
                cleaned = f"Signal observed: {cleaned}."
            output.append(cleaned[:max_chars])
            if len(output) >= max_items:
                break
        return output

    @staticmethod
    def _normalize_summary(
        raw_summary: str,
        assessment: RiskAssessment,
        decision: DecisionResult,
        evidence_for: list[str],
        evidence_against: list[str],
        missing_information: list[str],
        policy_references: list[str],
        similar_cases: list[str],
    ) -> str:
        cleaned = " ".join(raw_summary.split())
        parts = [item.strip() for item in re.split(r"(?<=[.!?])\s+", cleaned) if item.strip()]
        sentences = parts[:3]

        if len(sentences) < 2:
            reason = evidence_for[0] if evidence_for else (
                "Key signals indicate elevated login risk."
                if assessment.risk_tier.value in {"medium", "high", "critical"}
                else "No strong suspicious indicators were observed."
            )
            sentences.append(f"Key reason: {reason}")

        if len(sentences) < 2:
            if policy_references:
                sentences.append(
                    f"Grounded in retrieved policy evidence ({', '.join(policy_references[:2])})."
                )
            elif similar_cases:
                sentences.append(
                    f"Grounded in similar historical cases ({', '.join(similar_cases[:2])})."
                )
            else:
                sentences.append("Grounding evidence is limited in this review.")

        tradeoff = (evidence_against[0] if evidence_against else "") or (
            f"Missing information: {missing_information[0]}" if missing_information else ""
        )
        if tradeoff and len(sentences) < 3:
            sentences.append(f"Main uncertainty/tradeoff: {tradeoff}")

        if len(sentences) < 2:
            sentences.append(
                f"Action remains {decision.recommended_action.value} under current policy constraints."
            )

        return " ".join(sentences[:3])

    def _compose_template_explanation_structured(
        self,
        assessment: RiskAssessment,
        decision: DecisionResult,
        policy_references: list[dict],
        similar_cases: list[dict],
    ) -> dict:
        signals = ", ".join(signal.name.value for signal in assessment.triggered_signals) or "none"
        evidence_for = [
            f"Triggered signals: {signals}.",
            f"Recommended action is {decision.recommended_action.value} at confidence {decision.confidence:.2f}.",
        ]
        if decision.policy_constraints_applied:
            evidence_for.append(
                f"Policy constraints applied: {decision.policy_constraints_applied[0]}"
            )
        if assessment.deterministic_overrides:
            evidence_for.append(
                f"Deterministic override: {assessment.deterministic_overrides[0]}"
            )

        evidence_against: list[str] = []
        if not similar_cases:
            evidence_against.append("No similar historical cases were retrieved.")
        if not policy_references:
            evidence_against.append("No policy evidence was retrieved.")

        top_policy_ids = [item["chunk_id"] for item in policy_references[:3]]
        top_case_ids = [item["chunk_id"] for item in similar_cases[:2]]
        uncertainty = (
            evidence_against[0]
            if evidence_against
            else "Travel legitimacy and device ownership still require analyst confirmation."
        )
        return {
            "risk_assessment_summary": (
                f"{assessment.risk_tier.value.title()} risk with recommended action {decision.recommended_action.value}. "
                f"Signals and policy constraints support this posture "
                f"(rule {assessment.rule_score:.2f}, ml {assessment.ml_score:.2f}, hybrid {assessment.hybrid_score:.2f}; "
                f"refs: {', '.join(top_policy_ids) if top_policy_ids else 'none'}). "
                f"Main uncertainty/tradeoff: {uncertainty}"
            ),
            "evidence_for": evidence_for[:4],
            "evidence_against": evidence_against[:4],
            "missing_information": ["Analyst confirmation of user legitimacy and travel context."],
            "policy_references": top_policy_ids,
            "similar_cases": top_case_ids,
        }

    @staticmethod
    def _render_explanation_text(structured: dict) -> str:
        evidence_for = structured.get("evidence_for") or []
        evidence_against = structured.get("evidence_against") or []
        missing = structured.get("missing_information") or []
        policy_ids = structured.get("policy_references") or []
        case_ids = structured.get("similar_cases") or []

        return (
            f"Risk summary: {structured.get('risk_assessment_summary', '')}\n"
            f"Evidence for: {', '.join(evidence_for) if evidence_for else 'none'}\n"
            f"Evidence against: {', '.join(evidence_against) if evidence_against else 'none'}\n"
            f"Missing information: {', '.join(missing) if missing else 'none'}\n"
            f"Policy references: {', '.join(policy_ids) if policy_ids else 'none'}\n"
            f"Similar cases: {', '.join(case_ids) if case_ids else 'none'}"
        )

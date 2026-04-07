from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from identity_risk_copilot.agents.decision_agent import DecisionAgent
from identity_risk_copilot.agents.risk_agent import RiskAgent
from identity_risk_copilot.io_utils import load_json
from identity_risk_copilot.models.risk_rules import RiskEngine
from identity_risk_copilot.schemas import CopilotRequest, RetrievedContext


def _is_suspicious_tier(tier_value: str) -> bool:
    return tier_value != "low"


def _classification_from_scores(
    y_true: list[int],
    y_scores: list[float],
    threshold: float = 0.3,
) -> dict[str, float]:
    y_pred = [1 if score >= threshold else 0 for score in y_scores]
    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
    tn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 0)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 0)

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    false_positive_rate = fp / (fp + tn) if (fp + tn) else 0.0

    return {
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(f1, 3),
        "false_positive_rate": round(false_positive_rate, 3),
    }


def _roc_auc(y_true: list[int], y_scores: list[float]) -> float:
    labels = np.array(y_true, dtype=float)
    scores = np.array(y_scores, dtype=float)
    pos = int(labels.sum())
    neg = len(labels) - pos
    if pos == 0 or neg == 0:
        return 0.0

    order = np.argsort(scores)
    sorted_scores = scores[order]
    ranks = np.zeros_like(sorted_scores, dtype=float)
    start = 0
    while start < len(sorted_scores):
        end = start + 1
        while end < len(sorted_scores) and sorted_scores[end] == sorted_scores[start]:
            end += 1
        avg_rank = (start + 1 + end) / 2.0
        ranks[start:end] = avg_rank
        start = end

    inv_order = np.argsort(order)
    original_ranks = ranks[inv_order]
    pos_rank_sum = float(original_ranks[labels == 1].sum())
    auc = (pos_rank_sum - (pos * (pos + 1) / 2.0)) / (pos * neg)
    return round(float(auc), 3)


def evaluate_cases() -> dict[str, dict[str, float]]:
    cases = load_json(ROOT / "eval" / "test_cases.json")
    risk_agent = RiskAgent()
    rules_engine = RiskEngine()
    decision_agent = DecisionAgent()

    y_true: list[int] = []
    scores: dict[str, list[float]] = {"rules_only": [], "ml_only": [], "hybrid": []}
    action_correct: dict[str, int] = {"rules_only": 0, "ml_only": 0, "hybrid": 0}

    for item in cases:
        request = CopilotRequest.model_validate(item)
        expected_action = item["expected_action"]
        expected_tier = item["expected_risk_tier"]
        y_true.append(1 if _is_suspicious_tier(expected_tier) else 0)

        hybrid_assessment = risk_agent.run(request)
        rules_assessment = rules_engine.assess(request)
        triggered = rules_assessment.triggered_signals
        ml_score = hybrid_assessment.ml_score
        ml_tier = rules_engine.score_to_tier(ml_score)
        ml_queries = rules_engine.build_queries(request, ml_tier, triggered)

        ml_assessment = rules_assessment.model_copy(
            update={
                "ml_score": ml_score,
                "hybrid_score": ml_score,
                "risk_score": ml_score,
                "risk_tier": ml_tier,
                "retrieval_queries": ml_queries,
            }
        )

        rows = {
            "rules_only": rules_assessment,
            "ml_only": ml_assessment,
            "hybrid": hybrid_assessment,
        }
        for name, assessment in rows.items():
            scores[name].append(float(assessment.risk_score))
            decision = decision_agent.run(request, assessment, RetrievedContext())
            if decision.recommended_action.value == expected_action:
                action_correct[name] += 1

    total = len(cases)
    output: dict[str, dict[str, float]] = {}
    for name in ("rules_only", "ml_only", "hybrid"):
        cls = _classification_from_scores(y_true=y_true, y_scores=scores[name], threshold=0.3)
        output[name] = {
            **cls,
            "roc_auc": _roc_auc(y_true, scores[name]),
            "action_accuracy": round(action_correct[name] / total, 3),
        }
    return output


if __name__ == "__main__":
    report = evaluate_cases()
    for approach, metrics in report.items():
        print(f"{approach}:")
        for metric, value in metrics.items():
            print(f"  {metric}: {value}")

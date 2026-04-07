from __future__ import annotations

from pathlib import Path

from identity_risk_copilot.config import Settings, get_project_root, get_settings
from identity_risk_copilot.models.risk_model import LogisticRiskModel
from identity_risk_copilot.models.risk_rules import RiskEngine
from identity_risk_copilot.schemas import CopilotRequest, RiskAssessment


class RiskAgent:
    def __init__(
        self,
        engine: RiskEngine | None = None,
        settings: Settings | None = None,
        project_root: Path | None = None,
    ) -> None:
        self.engine = engine or RiskEngine()
        self.settings = settings or get_settings()
        self.project_root = project_root or get_project_root()
        self.rule_weight, self.ml_weight = self._normalize_weights(
            self.settings.hybrid_rule_weight,
            self.settings.hybrid_ml_weight,
        )
        self.model = self._load_model()

    def run(self, request: CopilotRequest) -> RiskAssessment:
        triggered = self.engine.extract_signals(request)
        rule_score = self.engine.score_from_signals(triggered)
        ml_score = self._predict_ml_score(request, fallback=rule_score)
        hybrid_raw = (self.rule_weight * rule_score) + (self.ml_weight * ml_score)
        hybrid_score, overrides = self.engine.apply_hard_overrides(
            request=request,
            triggered=triggered,
            proposed_score=hybrid_raw,
        )
        risk_tier = self.engine.score_to_tier(hybrid_score)
        retrieval_queries = self.engine.build_queries(request, risk_tier, triggered)
        return RiskAssessment(
            triggered_signals=triggered,
            rule_score=round(rule_score, 2),
            ml_score=round(ml_score, 2),
            hybrid_score=round(hybrid_score, 2),
            risk_score=round(hybrid_score, 2),
            risk_tier=risk_tier,
            retrieval_queries=retrieval_queries,
            deterministic_overrides=overrides,
        )

    def _predict_ml_score(self, request: CopilotRequest, fallback: float) -> float:
        if self.model is None:
            return fallback
        return self.model.predict_proba(request)

    def _load_model(self) -> LogisticRiskModel | None:
        csv_path = self.project_root / self.settings.ml_training_data_path
        if not csv_path.exists():
            return None
        try:
            return LogisticRiskModel.train_from_csv(csv_path)
        except Exception:
            return None

    @staticmethod
    def _normalize_weights(rule_weight: float, ml_weight: float) -> tuple[float, float]:
        bounded_rule = max(0.0, rule_weight)
        bounded_ml = max(0.0, ml_weight)
        total = bounded_rule + bounded_ml
        if total == 0:
            return 0.5, 0.5
        return bounded_rule / total, bounded_ml / total

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from identity_risk_copilot.schemas import CopilotRequest


@dataclass(frozen=True)
class LogisticFeatureSpec:
    name: str
    description: str


class LogisticRiskModel:
    FEATURE_SPECS = [
        LogisticFeatureSpec("is_new_device", "Login from an unseen device."),
        LogisticFeatureSpec("is_new_location", "Login from an unseen location."),
        LogisticFeatureSpec("vpn_or_tor_flag", "Traffic originated from VPN or Tor."),
        LogisticFeatureSpec("impossible_travel_flag", "Impossible travel was observed."),
        LogisticFeatureSpec("failed_attempts_before_success", "Failed attempts before success (scaled)."),
        LogisticFeatureSpec("unusual_login_time", "Login hour is unusual for the user."),
        LogisticFeatureSpec("password_reset_before_login", "Password reset occurred before login."),
        LogisticFeatureSpec("mfa_disable_attempt", "MFA disable attempt after login."),
        LogisticFeatureSpec("trusted_devices_inverse", "Low number of trusted devices."),
        LogisticFeatureSpec("account_age_inverse", "Younger account age."),
    ]

    def __init__(self, classifier: LogisticRegression) -> None:
        self.classifier = classifier
        self.coefficients = classifier.coef_[0]
        self.intercept = float(classifier.intercept_[0])

    @classmethod
    def train_from_csv(
        cls,
        csv_path: Path,
        iterations: int = 1200,
        learning_rate: float = 0.25,
        l2: float = 0.01,
    ) -> "LogisticRiskModel":
        del learning_rate
        frame = pd.read_csv(csv_path)
        x = cls._features_from_frame(frame)
        y = (frame["label"].astype(str).str.lower() != "normal").astype(int).to_numpy()
        c = 1.0 / max(1e-6, l2)
        classifier = LogisticRegression(
            max_iter=iterations,
            solver="liblinear",
            C=c,
            random_state=42,
        )
        classifier.fit(x, y)
        return cls(classifier=classifier)

    def predict_proba(self, request: CopilotRequest) -> float:
        features = self._features_from_request(request)
        probability = self.classifier.predict_proba(features.reshape(1, -1))[0][1]
        return float(np.clip(probability, 0.0, 1.0))

    @classmethod
    def _features_from_frame(cls, frame: pd.DataFrame) -> np.ndarray:
        def to_bool(series_name: str) -> np.ndarray:
            return (
                frame[series_name]
                .astype(str)
                .str.lower()
                .isin({"1", "true", "t", "yes"})
                .astype(float)
                .to_numpy()
            )

        hour = pd.to_numeric(frame["hour_of_day"], errors="coerce").fillna(0).to_numpy()
        avg_hour = pd.to_numeric(frame["avg_login_hour"], errors="coerce").fillna(0).to_numpy()
        hour_delta = np.abs(hour - avg_hour)
        circular_delta = np.minimum(hour_delta, 24 - hour_delta)
        unusual_login_time = (circular_delta >= 6).astype(float)

        failed_attempts = (
            pd.to_numeric(frame["failed_attempts_before_success"], errors="coerce")
            .fillna(0)
            .clip(lower=0, upper=10)
            .to_numpy()
            / 10.0
        )
        trusted_devices_inverse = 1.0 / (
            1.0 + pd.to_numeric(frame["trusted_devices"], errors="coerce").fillna(0).clip(lower=0).to_numpy()
        )
        account_age_inverse = 1.0 / (
            1.0 + pd.to_numeric(frame["account_age_days"], errors="coerce").fillna(0).clip(lower=1).to_numpy()
        )

        features = np.column_stack(
            [
                to_bool("is_new_device"),
                to_bool("is_new_location"),
                to_bool("vpn_or_tor_flag"),
                to_bool("impossible_travel_flag"),
                failed_attempts,
                unusual_login_time,
                to_bool("password_reset_before_login"),
                to_bool("mfa_disable_attempt"),
                trusted_devices_inverse,
                account_age_inverse,
            ]
        )
        return features.astype(float)

    @classmethod
    def _features_from_request(cls, request: CopilotRequest) -> np.ndarray:
        event = request.login_event
        account = request.account_context
        post = request.post_actions
        hour_delta = abs(event.hour_of_day - account.avg_login_hour)
        circular_delta = min(hour_delta, 24 - hour_delta)
        return np.array(
            [
                float(event.is_new_device),
                float(event.is_new_location),
                float(event.vpn_or_tor_flag),
                float(event.impossible_travel_flag),
                max(0.0, min(1.0, event.failed_attempts_before_success / 10.0)),
                float(circular_delta >= 6),
                float(post.password_reset_before_login),
                float(post.mfa_disable_attempt),
                1.0 / (1.0 + max(0, account.trusted_devices)),
                1.0 / (1.0 + max(1, account.account_age_days)),
            ],
            dtype=float,
        )

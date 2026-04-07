from __future__ import annotations

import argparse
import csv
import math
import random
import warnings
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.exceptions import ConvergenceWarning

from identity_risk_copilot.models.risk_rules import RiskEngine
from identity_risk_copilot.schemas import (
    AccountContext,
    CopilotRequest,
    LoginEvent,
    PostLoginActions,
    RiskTier,
)


FIELDS = [
    "user_id",
    "timestamp",
    "device_id",
    "device_type",
    "browser",
    "os",
    "ip_country",
    "city",
    "login_success",
    "failed_attempts_before_success",
    "is_new_device",
    "is_new_location",
    "vpn_or_tor_flag",
    "impossible_travel_flag",
    "hour_of_day",
    "account_age_days",
    "trusted_devices",
    "avg_login_hour",
    "prior_password_resets",
    "prior_mfa_changes",
    "password_reset_before_login",
    "mfa_disable_attempt",
    "email_change",
    "sensitive_action_attempt",
    "geo_velocity",
    "prior_risk_history",
    "device_reputation_score",
    "ip_reputation_score",
    "latent_profile",
    "latent_risk_probability",
    "action_tier",
    "label",
]

SCENARIO_CONFIGS = {
    "normal_user_behavior": {
        "weight": 0.50,
        "base_risk": -2.35,
        "novelty": 0.20,
        "adversarial": 0.08,
        "insider": 0.03,
        "reputation_mean": 0.88,
        "account_age_mean": 1200,
        "trusted_devices_mean": 3.3,
    },
    "benign_anomaly": {
        "weight": 0.18,
        "base_risk": -1.45,
        "novelty": 0.64,
        "adversarial": 0.15,
        "insider": 0.04,
        "reputation_mean": 0.76,
        "account_age_mean": 840,
        "trusted_devices_mean": 2.5,
    },
    "suspicious_behavior": {
        "weight": 0.17,
        "base_risk": -0.45,
        "novelty": 0.57,
        "adversarial": 0.54,
        "insider": 0.12,
        "reputation_mean": 0.53,
        "account_age_mean": 620,
        "trusted_devices_mean": 1.8,
    },
    "high_risk_attack_behavior": {
        "weight": 0.09,
        "base_risk": 0.95,
        "novelty": 0.78,
        "adversarial": 0.86,
        "insider": 0.08,
        "reputation_mean": 0.34,
        "account_age_mean": 390,
        "trusted_devices_mean": 1.2,
    },
    "insider_policy_abuse_behavior": {
        "weight": 0.06,
        "base_risk": 0.40,
        "novelty": 0.30,
        "adversarial": 0.48,
        "insider": 0.88,
        "reputation_mean": 0.64,
        "account_age_mean": 980,
        "trusted_devices_mean": 2.1,
    },
}

MISSING_PROBABILITIES = {
    "account_age_days": 0.025,
    "trusted_devices": 0.035,
    "prior_risk_history": 0.060,
    "device_reputation_score": 0.090,
    "ip_reputation_score": 0.080,
}


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def _bernoulli(rng: random.Random, probability: float) -> bool:
    return rng.random() < _clamp(probability, 0.0, 1.0)


def _sigmoid(value: float) -> float:
    return 1.0 / (1.0 + math.exp(-value))


def _circular_hour_delta(hour_a: int, hour_b: int) -> int:
    delta = abs(hour_a - hour_b)
    return min(delta, 24 - delta)


def _sample_gaussian_int(rng: random.Random, mean: float, std: float, lower: int, upper: int) -> int:
    return int(round(_clamp(rng.gauss(mean, std), lower, upper)))


def _sample_choice_weighted(rng: random.Random, weighted: list[tuple[str, float]]) -> str:
    options = [name for name, _ in weighted]
    weights = [weight for _, weight in weighted]
    return rng.choices(options, weights=weights, k=1)[0]


def generate_latent_profile(rng: random.Random) -> dict[str, Any]:
    scenario = _sample_choice_weighted(
        rng,
        [(name, cfg["weight"]) for name, cfg in SCENARIO_CONFIGS.items()],
    )
    cfg = SCENARIO_CONFIGS[scenario]
    return {
        "scenario": scenario,
        "base_risk": cfg["base_risk"],
        "novelty": _clamp(cfg["novelty"] + rng.gauss(0.0, 0.10), 0.0, 1.0),
        "adversarial": _clamp(cfg["adversarial"] + rng.gauss(0.0, 0.12), 0.0, 1.0),
        "insider": _clamp(cfg["insider"] + rng.gauss(0.0, 0.10), 0.0, 1.0),
        "reputation_mean": cfg["reputation_mean"],
        "account_age_mean": cfg["account_age_mean"],
        "trusted_devices_mean": cfg["trusted_devices_mean"],
        "edge_case": rng.random() < 0.16,
    }


def sample_features_from_profile(profile: dict[str, Any], index: int, rng: random.Random) -> dict[str, Any]:
    avg_login_hour = _sample_gaussian_int(rng, mean=8.8, std=1.8, lower=0, upper=23)
    stealthy = profile["adversarial"] > 0.65 and rng.random() < 0.32
    raw_deviation = abs(rng.gauss(0.9 + 5.2 * profile["novelty"] + 3.8 * profile["adversarial"], 2.2))
    hour_deviation = _clamp(raw_deviation, 0.0, 12.0)
    if stealthy:
        hour_deviation = _clamp(rng.gauss(1.1, 0.9), 0.0, 4.0)
    if profile["edge_case"] and rng.random() < 0.45:
        hour_deviation = _clamp(rng.gauss(5.8, 0.8), 3.8, 8.0)
    signed_delta = int(round(hour_deviation)) * (1 if rng.random() < 0.5 else -1)
    hour_of_day = (avg_login_hour + signed_delta) % 24

    account_age_days = _sample_gaussian_int(
        rng,
        mean=profile["account_age_mean"],
        std=max(40.0, profile["account_age_mean"] * 0.35),
        lower=1,
        upper=2200,
    )
    trusted_devices = _sample_gaussian_int(
        rng,
        mean=profile["trusted_devices_mean"],
        std=1.3,
        lower=0,
        upper=7,
    )

    prior_risk_history = _clamp(
        rng.betavariate(
            1.2 + (4.0 * profile["adversarial"]) + (2.0 * profile["insider"]),
            5.8 - (2.2 * profile["adversarial"]) + 0.4,
        ),
        0.0,
        1.0,
    )
    device_reputation_score = _clamp(
        rng.gauss(profile["reputation_mean"] - (0.22 * profile["adversarial"]), 0.16),
        0.0,
        1.0,
    )
    ip_reputation_score = _clamp(
        rng.gauss(profile["reputation_mean"] - (0.30 * profile["adversarial"]), 0.18),
        0.0,
        1.0,
    )

    geo_velocity = abs(
        rng.gauss(
            90 + (760 * profile["adversarial"]) + (280 * profile["novelty"]),
            150 + (90 * profile["adversarial"]),
        )
    )
    if profile["edge_case"] and rng.random() < 0.60:
        geo_velocity = _clamp(rng.gauss(560, 85), 180, 900)
    geo_velocity = float(round(_clamp(geo_velocity, 0.0, 2800.0), 2))

    new_device_probability = _clamp(
        0.06
        + (0.58 * profile["novelty"])
        + (0.18 * profile["adversarial"])
        + (0.10 * prior_risk_history)
        - (0.05 * trusted_devices)
        + rng.gauss(0.0, 0.08),
        0.01,
        0.97,
    )
    is_new_device = _bernoulli(rng, new_device_probability)

    new_location_probability = _clamp(
        0.07
        + (0.53 * profile["novelty"])
        + (0.22 * profile["adversarial"])
        + (geo_velocity / 3800.0)
        + rng.gauss(0.0, 0.07),
        0.01,
        0.97,
    )
    is_new_location = _bernoulli(rng, new_location_probability)

    vpn_probability = _clamp(
        0.03
        + (0.52 * profile["adversarial"])
        + (0.11 * profile["novelty"])
        + (0.26 * (1.0 - device_reputation_score))
        + rng.gauss(0.0, 0.06),
        0.0,
        0.98,
    )
    vpn_or_tor_flag = _bernoulli(rng, vpn_probability)

    impossible_travel_probability = _clamp(
        -0.05
        + (geo_velocity / 1300.0)
        + (0.34 * float(is_new_location))
        + (0.28 * float(vpn_or_tor_flag))
        + (0.20 * profile["adversarial"])
        + rng.gauss(0.0, 0.08),
        0.0,
        0.98,
    )
    impossible_travel_flag = _bernoulli(rng, impossible_travel_probability)

    failed_login_mean = (
        0.25
        + (5.3 * profile["adversarial"])
        + (1.2 * profile["novelty"])
        + (0.8 * prior_risk_history)
        + (0.6 * float(vpn_or_tor_flag))
    )
    failed_attempts_before_success = _sample_gaussian_int(
        rng,
        mean=failed_login_mean,
        std=1.6 + (1.1 * profile["adversarial"]),
        lower=0,
        upper=12,
    )

    password_reset_before_login = _bernoulli(
        rng,
        _clamp(
            0.015
            + (0.15 * profile["adversarial"])
            + (0.05 * profile["novelty"])
            + (0.07 * profile["insider"])
            + (0.06 * float(failed_attempts_before_success >= 4))
            + rng.gauss(0.0, 0.02),
            0.0,
            0.80,
        ),
    )
    mfa_disable_attempt = _bernoulli(
        rng,
        _clamp(
            0.008
            + (0.19 * profile["adversarial"])
            + (0.27 * profile["insider"])
            + (0.06 * prior_risk_history)
            + rng.gauss(0.0, 0.02),
            0.0,
            0.88,
        ),
    )
    email_change = _bernoulli(
        rng,
        _clamp(
            0.02
            + (0.11 * profile["adversarial"])
            + (0.19 * profile["insider"])
            + (0.06 * float(password_reset_before_login))
            + rng.gauss(0.0, 0.03),
            0.0,
            0.84,
        ),
    )
    sensitive_action_attempt = _bernoulli(
        rng,
        _clamp(
            0.025
            + (0.17 * profile["adversarial"])
            + (0.31 * profile["insider"])
            + (0.12 * prior_risk_history)
            + rng.gauss(0.0, 0.03),
            0.0,
            0.90,
        ),
    )
    prior_password_resets = _sample_gaussian_int(
        rng,
        mean=0.35 + (2.0 * profile["adversarial"]) + (1.1 * profile["insider"]),
        std=1.1,
        lower=0,
        upper=8,
    )
    prior_mfa_changes = _sample_gaussian_int(
        rng,
        mean=0.18 + (1.0 * profile["adversarial"]) + (1.9 * profile["insider"]),
        std=0.85,
        lower=0,
        upper=7,
    )

    timestamp = datetime(2026, 3, 24, tzinfo=timezone.utc) - timedelta(minutes=index * 6)
    row: dict[str, Any] = {
        "user_id": f"user-{index:05d}",
        "timestamp": timestamp.isoformat(),
        "device_id": f"device-{rng.randint(1, 999):03d}",
        "device_type": rng.choice(["laptop", "mobile", "desktop"]),
        "browser": rng.choice(["Chrome", "Edge", "Safari", "Firefox"]),
        "os": rng.choice(["Windows", "macOS", "iOS", "Android", "Linux"]),
        "ip_country": rng.choice(["US", "GB", "DE", "SG", "NL", "BR"]),
        "city": rng.choice(["Seattle", "Austin", "London", "Berlin", "Singapore", "Amsterdam"]),
        "login_success": True,
        "failed_attempts_before_success": failed_attempts_before_success,
        "is_new_device": is_new_device,
        "is_new_location": is_new_location,
        "vpn_or_tor_flag": vpn_or_tor_flag,
        "impossible_travel_flag": impossible_travel_flag,
        "hour_of_day": hour_of_day,
        "account_age_days": account_age_days,
        "trusted_devices": trusted_devices,
        "avg_login_hour": avg_login_hour,
        "prior_password_resets": prior_password_resets,
        "prior_mfa_changes": prior_mfa_changes,
        "password_reset_before_login": password_reset_before_login,
        "mfa_disable_attempt": mfa_disable_attempt,
        "email_change": email_change,
        "sensitive_action_attempt": sensitive_action_attempt,
        "geo_velocity": geo_velocity,
        "prior_risk_history": round(prior_risk_history, 4),
        "device_reputation_score": round(device_reputation_score, 4),
        "ip_reputation_score": round(ip_reputation_score, 4),
        "latent_profile": profile["scenario"],
    }
    for column, probability in MISSING_PROBABILITIES.items():
        if _bernoulli(rng, probability):
            row[column] = None
    return row


def compute_latent_risk_probability(
    profile: dict[str, Any],
    row: dict[str, Any],
    rng: random.Random,
) -> float:
    trusted_devices = float(row["trusted_devices"]) if row["trusted_devices"] is not None else 2.0
    account_age_days = float(row["account_age_days"]) if row["account_age_days"] is not None else 700.0
    prior_risk_history = (
        float(row["prior_risk_history"]) if row["prior_risk_history"] is not None else 0.40
    )
    device_rep = (
        float(row["device_reputation_score"]) if row["device_reputation_score"] is not None else 0.55
    )
    ip_rep = float(row["ip_reputation_score"]) if row["ip_reputation_score"] is not None else 0.52
    hour_delta = _circular_hour_delta(int(row["hour_of_day"]), int(row["avg_login_hour"]))

    linear = (
        profile["base_risk"]
        + (1.15 * float(row["is_new_device"]))
        + (1.04 * float(row["is_new_location"]))
        + (1.31 * float(row["vpn_or_tor_flag"]))
        + (1.63 * float(row["impossible_travel_flag"]))
        + (0.76 * min(float(row["failed_attempts_before_success"]), 10.0) / 10.0)
        + (0.52 * (hour_delta / 12.0))
        + (0.62 * float(row["password_reset_before_login"]))
        + (1.05 * float(row["mfa_disable_attempt"]))
        + (0.51 * float(row["email_change"]))
        + (0.74 * float(row["sensitive_action_attempt"]))
        + (0.86 * prior_risk_history)
        + (0.76 * (1.0 - device_rep))
        + (0.95 * (1.0 - ip_rep))
        + (0.41 * min(float(row["geo_velocity"]) / 1300.0, 1.5))
        + (0.32 * (1.0 / (1.0 + max(0.0, trusted_devices))))
        + (0.25 * (1.0 / (1.0 + max(1.0, account_age_days))))
        + (0.58 * float(row["vpn_or_tor_flag"]) * float(row["impossible_travel_flag"]))
        + (0.33 * float(row["is_new_device"]) * float(row["is_new_location"]))
    )

    if profile["scenario"] == "benign_anomaly" and rng.random() < 0.22:
        linear -= 0.95
    if profile["scenario"] == "normal_user_behavior" and rng.random() < 0.09:
        linear += 0.80
    if profile["scenario"] == "high_risk_attack_behavior" and rng.random() < 0.17:
        linear -= 1.12
    if profile["scenario"] == "suspicious_behavior" and rng.random() < 0.11:
        linear -= 0.72
    if profile["scenario"] == "insider_policy_abuse_behavior" and rng.random() < 0.12:
        linear -= 0.66
    if profile["edge_case"]:
        linear = (0.68 * linear) + (0.32 * rng.gauss(0.0, 0.8))

    linear += rng.gauss(0.0, 0.70)
    probability = _sigmoid(linear)
    probability = (0.93 * probability) + (0.07 * rng.random())
    return round(_clamp(probability, 0.0, 1.0), 5)


def sample_label_from_probability(probability: float, rng: random.Random) -> str:
    noisy_probability = _clamp(probability + rng.gauss(0.0, 0.06), 0.0, 1.0)
    is_risky = _bernoulli(rng, noisy_probability)
    if not is_risky:
        label = "normal"
    else:
        likely_ato_probability = _clamp(0.04 + (1.35 * max(0.0, noisy_probability - 0.55)), 0.04, 0.92)
        label = "likely_ato" if _bernoulli(rng, likely_ato_probability) else "suspicious"

    # Controlled label noise and counterexamples.
    if _bernoulli(rng, 0.035):
        alternatives = ["normal", "suspicious", "likely_ato"]
        alternatives.remove(label)
        label = rng.choice(alternatives)
    return label


def sample_action_tier(probability: float, row: dict[str, Any], label: str, rng: random.Random) -> str:
    if probability < 0.25:
        weights = {"allow": 0.80, "step-up": 0.17, "escalate": 0.02, "block": 0.01}
    elif probability < 0.50:
        weights = {"allow": 0.36, "step-up": 0.50, "escalate": 0.11, "block": 0.03}
    elif probability < 0.75:
        weights = {"allow": 0.10, "step-up": 0.43, "escalate": 0.34, "block": 0.13}
    else:
        weights = {"allow": 0.02, "step-up": 0.19, "escalate": 0.40, "block": 0.39}

    if row["mfa_disable_attempt"]:
        weights["escalate"] += 0.16
        weights["block"] += 0.08
        weights["allow"] = max(0.01, weights["allow"] - 0.12)
    if row["impossible_travel_flag"] and row["vpn_or_tor_flag"]:
        weights["block"] += 0.12
        weights["step-up"] = max(0.02, weights["step-up"] - 0.08)
    if label == "normal":
        weights["allow"] += 0.15
        weights["block"] = max(0.01, weights["block"] - 0.09)

    total = sum(max(0.0, value) for value in weights.values())
    picks = list(weights.keys())
    normalized = [max(0.0, weights[key]) / total for key in picks]
    return rng.choices(picks, weights=normalized, k=1)[0]


def _legacy_deterministic_label(row: dict[str, Any]) -> str:
    score = 0
    score += 2 if bool(row["is_new_device"]) else 0
    score += 2 if bool(row["is_new_location"]) else 0
    score += 3 if bool(row["vpn_or_tor_flag"]) else 0
    score += 4 if bool(row["impossible_travel_flag"]) else 0
    score += 2 if int(row["failed_attempts_before_success"]) >= 4 else 0
    score += 2 if bool(row["password_reset_before_login"]) else 0
    score += 3 if bool(row["mfa_disable_attempt"]) else 0
    if score >= 8:
        return "likely_ato"
    if score >= 3:
        return "suspicious"
    return "normal"


def _rule_engine_label(row: dict[str, Any], risk_engine: RiskEngine) -> str:
    request = CopilotRequest(
        login_event=LoginEvent(
            user_id=str(row["user_id"]),
            timestamp=str(row["timestamp"]),
            device_id=str(row["device_id"]),
            device_type=str(row["device_type"]),
            browser=str(row["browser"]),
            os=str(row["os"]),
            ip_country=str(row["ip_country"]),
            city=str(row["city"]),
            login_success=True,
            failed_attempts_before_success=int(row["failed_attempts_before_success"]),
            is_new_device=bool(row["is_new_device"]),
            is_new_location=bool(row["is_new_location"]),
            vpn_or_tor_flag=bool(row["vpn_or_tor_flag"]),
            impossible_travel_flag=bool(row["impossible_travel_flag"]),
            hour_of_day=int(row["hour_of_day"]),
        ),
        account_context=AccountContext(
            user_id=str(row["user_id"]),
            account_age_days=int(row["account_age_days"]) if row["account_age_days"] is not None else 365,
            trusted_devices=int(row["trusted_devices"]) if row["trusted_devices"] is not None else 2,
            avg_login_hour=int(row["avg_login_hour"]),
            prior_password_resets=int(row["prior_password_resets"]),
            prior_mfa_changes=int(row["prior_mfa_changes"]),
        ),
        post_login_actions=PostLoginActions(
            password_change=False,
            mfa_disable_attempt=bool(row["mfa_disable_attempt"]),
            email_change=bool(row["email_change"]),
            sensitive_action_attempt=bool(row["sensitive_action_attempt"]),
            password_reset_before_login=bool(row["password_reset_before_login"]),
        ),
    )
    assessment = risk_engine.assess(request)
    if assessment.risk_tier == RiskTier.LOW:
        return "normal"
    if assessment.risk_tier == RiskTier.CRITICAL:
        return "likely_ato"
    return "suspicious"


def build_row(index: int, rng: random.Random, risk_engine: RiskEngine) -> dict[str, Any]:
    profile = generate_latent_profile(rng)
    row = sample_features_from_profile(profile, index=index, rng=rng)
    latent_probability = compute_latent_risk_probability(profile, row=row, rng=rng)
    label = sample_label_from_probability(latent_probability, rng=rng)
    action_tier = sample_action_tier(latent_probability, row=row, label=label, rng=rng)
    row["latent_risk_probability"] = round(latent_probability, 5)
    row["action_tier"] = action_tier
    row["label"] = label
    row["legacy_rule_label"] = _legacy_deterministic_label(row)
    row["risk_engine_label"] = _rule_engine_label(row, risk_engine=risk_engine)
    return row


def _overlap_coefficient(values_a: pd.Series, values_b: pd.Series, bins: int = 12) -> float:
    clean_a = values_a.dropna().to_numpy(dtype=float)
    clean_b = values_b.dropna().to_numpy(dtype=float)
    if len(clean_a) < 2 or len(clean_b) < 2:
        return float("nan")
    min_edge = min(clean_a.min(), clean_b.min())
    max_edge = max(clean_a.max(), clean_b.max())
    if math.isclose(min_edge, max_edge):
        return 1.0
    hist_a, edges = np.histogram(clean_a, bins=bins, range=(min_edge, max_edge), density=True)
    hist_b, _ = np.histogram(clean_b, bins=edges, density=True)
    widths = np.diff(edges)
    overlap = float(np.sum(np.minimum(hist_a, hist_b) * widths))
    return _clamp(overlap, 0.0, 1.0)


def _balanced_counts(series: pd.Series) -> list[tuple[str, int, float]]:
    total = len(series)
    counts = series.value_counts(dropna=False).sort_index()
    return [(str(label), int(count), float(count / total)) for label, count in counts.items()]


def _summarize_feature_distributions(
    frame: pd.DataFrame,
    label_column: str,
    bool_features: list[str],
    numeric_features: list[str],
) -> None:
    grouped = frame.groupby(label_column, dropna=False)
    for feature in bool_features:
        summary = grouped[feature].mean()
        formatted = " | ".join(f"{label}: {value:.3f}" for label, value in summary.items())
        print(f"{feature} true-rate -> {formatted}")
    for feature in numeric_features:
        stats = grouped[feature].agg(
            mean="mean",
            std="std",
            p10=lambda s: s.quantile(0.10),
            p50="median",
            p90=lambda s: s.quantile(0.90),
        ).round(3)
        pieces = [
            (
                f"{label}: mean={row['mean']}, std={row['std']}, "
                f"p10={row['p10']}, p50={row['p50']}, p90={row['p90']}"
            )
            for label, row in stats.iterrows()
        ]
        print(f"{feature} -> {' | '.join(pieces)}")


def _prepare_feature_matrix(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    feature_columns = [
        "failed_attempts_before_success",
        "hour_of_day",
        "avg_login_hour",
        "account_age_days",
        "trusted_devices",
        "prior_password_resets",
        "prior_mfa_changes",
        "geo_velocity",
        "prior_risk_history",
        "device_reputation_score",
        "ip_reputation_score",
        "is_new_device",
        "is_new_location",
        "vpn_or_tor_flag",
        "impossible_travel_flag",
        "password_reset_before_login",
        "mfa_disable_attempt",
        "email_change",
        "sensitive_action_attempt",
    ]
    feature_frame = frame[feature_columns].copy()
    for column in feature_columns:
        if feature_frame[column].dtype == bool:
            feature_frame[column] = feature_frame[column].astype(float)
        feature_frame[column] = pd.to_numeric(feature_frame[column], errors="coerce")
        feature_frame[column] = feature_frame[column].fillna(feature_frame[column].median())
    return feature_frame, feature_columns


def _best_single_feature_threshold_accuracy(
    frame: pd.DataFrame,
    feature_columns: list[str],
    target_binary: pd.Series,
) -> tuple[str, float]:
    best_feature = ""
    best_accuracy = 0.0
    y = target_binary.astype(int).to_numpy()
    for feature in feature_columns:
        values = pd.to_numeric(frame[feature], errors="coerce").to_numpy(dtype=float)
        if np.all(np.isnan(values)):
            continue
        values = np.where(np.isnan(values), np.nanmedian(values), values)
        low, high = float(np.min(values)), float(np.max(values))
        thresholds = np.linspace(low, high, num=25)
        for threshold in thresholds:
            pred_up = (values >= threshold).astype(int)
            pred_down = (values <= threshold).astype(int)
            acc_up = accuracy_score(y, pred_up)
            acc_down = accuracy_score(y, pred_down)
            feature_best = max(acc_up, acc_down)
            if feature_best > best_accuracy:
                best_accuracy = float(feature_best)
                best_feature = feature
    return best_feature, best_accuracy


def _classwise_single_feature_separability(
    frame: pd.DataFrame,
    target_column: str,
    feature_columns: list[str],
) -> dict[str, tuple[str, float]]:
    results: dict[str, tuple[str, float]] = {}
    for class_value in sorted(frame[target_column].astype(str).unique()):
        target = (frame[target_column].astype(str) == class_value).astype(int)
        feature, accuracy = _best_single_feature_threshold_accuracy(frame, feature_columns, target)
        results[class_value] = (feature, accuracy)
    return results


def _separability_checks(frame: pd.DataFrame) -> dict[str, Any]:
    x, feature_columns = _prepare_feature_matrix(frame)
    y_binary = (frame["label"].astype(str) != "normal").astype(int)
    y_action = frame["action_tier"].astype(str)

    x_train, x_test, y_train, y_test = train_test_split(
        x, y_binary, test_size=0.25, random_state=42, stratify=y_binary
    )
    binary_lr = LogisticRegression(max_iter=1400, solver="liblinear", random_state=42)
    binary_lr.fit(x_train, y_train)
    binary_probs = binary_lr.predict_proba(x_test)[:, 1]
    binary_preds = (binary_probs >= 0.5).astype(int)
    binary_auc = float(roc_auc_score(y_test, binary_probs))
    binary_accuracy = float(accuracy_score(y_test, binary_preds))

    stump = DecisionTreeClassifier(max_depth=1, random_state=42)
    stump.fit(x_train, y_train)
    stump_accuracy = float(accuracy_score(y_test, stump.predict(x_test)))

    best_feature, best_feature_accuracy = _best_single_feature_threshold_accuracy(
        frame=x, feature_columns=feature_columns, target_binary=y_binary
    )

    x_train_m, x_test_m, y_train_m, y_test_m = train_test_split(
        x, y_action, test_size=0.25, random_state=42, stratify=y_action
    )
    multi_lr = LogisticRegression(max_iter=5000, solver="lbfgs", random_state=42)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=ConvergenceWarning)
        multi_lr.fit(x_train_m, y_train_m)
    multi_pred = multi_lr.predict(x_test_m)
    action_accuracy = float(accuracy_score(y_test_m, multi_pred))
    action_balanced_accuracy = float(balanced_accuracy_score(y_test_m, multi_pred))
    action_f1_macro = float(f1_score(y_test_m, multi_pred, average="macro"))

    label_classwise = _classwise_single_feature_separability(
        frame=x.assign(label=frame["label"].astype(str)),
        target_column="label",
        feature_columns=feature_columns,
    )
    action_classwise = _classwise_single_feature_separability(
        frame=x.assign(action_tier=frame["action_tier"].astype(str)),
        target_column="action_tier",
        feature_columns=feature_columns,
    )

    trivially_separable_classes: list[str] = []
    for class_name, (feature_name, class_acc) in label_classwise.items():
        if class_acc >= 0.95:
            trivially_separable_classes.append(
                f"label={class_name} via {feature_name} (acc={class_acc:.3f})"
            )
    for class_name, (feature_name, class_acc) in action_classwise.items():
        if class_acc >= 0.95:
            trivially_separable_classes.append(
                f"action_tier={class_name} via {feature_name} (acc={class_acc:.3f})"
            )

    return {
        "binary_auc": binary_auc,
        "binary_accuracy": binary_accuracy,
        "binary_stump_accuracy": stump_accuracy,
        "best_single_feature": best_feature,
        "best_single_feature_accuracy": best_feature_accuracy,
        "action_accuracy": action_accuracy,
        "action_balanced_accuracy": action_balanced_accuracy,
        "action_f1_macro": action_f1_macro,
        "label_classwise": label_classwise,
        "action_classwise": action_classwise,
        "trivially_separable_classes": trivially_separable_classes,
    }


def _disagreement_by_action_tier(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for action_tier, group in frame.groupby("action_tier", dropna=False):
        rows.append(
            {
                "action_tier": action_tier,
                "count": len(group),
                "legacy_disagreement": float((group["legacy_rule_label"] != group["label"]).mean()),
                "engine_disagreement": float((group["risk_engine_label"] != group["label"]).mean()),
                "engine_binary_disagreement": float(
                    (
                        (group["risk_engine_label"] != "normal").astype(int)
                        != (group["label"] != "normal").astype(int)
                    ).mean()
                ),
            }
        )
    return pd.DataFrame(rows).set_index("action_tier").sort_index().round(3)


def _diagnostic_summary(
    frame: pd.DataFrame,
    average_overlap: float,
    engine_disagreement: float,
    separability: dict[str, Any],
) -> str:
    min_class_share = frame["label"].value_counts(normalize=True).min()
    min_action_share = frame["action_tier"].value_counts(normalize=True).min()
    separable = len(separability["trivially_separable_classes"]) > 0

    checks = {
        "class_balance_ok": min_class_share >= 0.08,
        "action_balance_ok": min_action_share >= 0.05,
        "overlap_ok": average_overlap >= 0.55,
        "rule_disagreement_ok": engine_disagreement >= 0.25,
        "not_trivially_separable": not separable,
        "model_not_near_perfect": separability["binary_auc"] < 0.97,
    }
    passed = sum(1 for value in checks.values() if value)
    if passed >= 5:
        verdict = "Realistic enough for meaningful benchmarking."
    elif passed >= 3:
        verdict = "Partially realistic; useful but still somewhat easy in places."
    else:
        verdict = "Still too synthetic/easy; benchmarking likely optimistic."
    return verdict


def _print_validation_report(rows: list[dict[str, Any]]) -> None:
    frame = pd.DataFrame(rows)
    print("\n=== Validation: Class Balance ===")
    label_counts = frame["label"].value_counts(dropna=False).sort_index()
    total = len(frame)
    for label, count in label_counts.items():
        print(f"{label}: {count} ({count / total:.3f})")

    frame["is_risky"] = (frame["label"] != "normal").astype(int)
    print("\n=== Validation: Binary Risk Balance ===")
    for label, count, ratio in _balanced_counts(frame["is_risky"].map({0: "benign", 1: "risky"})):
        print(f"{label}: {count} ({ratio:.3f})")

    print("\n=== Validation: Action Tier Balance ===")
    for label, count, ratio in _balanced_counts(frame["action_tier"]):
        print(f"{label}: {count} ({ratio:.3f})")

    print("\n=== Validation: Per-Feature Distributions by Label ===")
    bool_features = [
        "is_new_device",
        "is_new_location",
        "vpn_or_tor_flag",
        "impossible_travel_flag",
        "password_reset_before_login",
        "mfa_disable_attempt",
        "email_change",
        "sensitive_action_attempt",
    ]
    numeric_features = [
        "failed_attempts_before_success",
        "geo_velocity",
        "hour_of_day",
        "account_age_days",
        "trusted_devices",
        "prior_risk_history",
        "device_reputation_score",
        "ip_reputation_score",
        "latent_risk_probability",
    ]
    _summarize_feature_distributions(
        frame=frame,
        label_column="label",
        bool_features=bool_features,
        numeric_features=numeric_features,
    )

    benign = frame[frame["is_risky"] == 0]
    risky = frame[frame["is_risky"] == 1]
    print("\n=== Validation: Benign/Risky Overlap ===")
    overlap_features = [
        "failed_attempts_before_success",
        "geo_velocity",
        "hour_of_day",
        "account_age_days",
        "trusted_devices",
        "prior_risk_history",
        "device_reputation_score",
        "ip_reputation_score",
    ]
    overlaps: list[float] = []
    for feature in overlap_features:
        overlap = _overlap_coefficient(benign[feature], risky[feature])
        overlaps.append(overlap)
        print(f"{feature}: overlap={overlap:.3f}")
    valid_overlaps = [value for value in overlaps if not math.isnan(value)]
    average_overlap = float(np.mean(valid_overlaps)) if valid_overlaps else float("nan")
    if valid_overlaps:
        print(f"average_overlap: {average_overlap:.3f}")

    print("\n=== Validation: Rule Replay Recoverability ===")
    legacy_match = (frame["legacy_rule_label"] == frame["label"]).mean()
    engine_match = (frame["risk_engine_label"] == frame["label"]).mean()
    legacy_disagreement = 1.0 - legacy_match
    engine_disagreement = 1.0 - engine_match
    binary_generated = (frame["label"] != "normal").astype(int)
    binary_engine = (frame["risk_engine_label"] != "normal").astype(int)
    binary_disagreement = (binary_generated != binary_engine).mean()
    print(f"legacy_rule_exact_match_rate: {legacy_match:.3f}")
    print(f"legacy_rule_disagreement_rate: {legacy_disagreement:.3f}")
    print(f"risk_engine_exact_match_rate: {engine_match:.3f}")
    print(f"risk_engine_disagreement_rate: {engine_disagreement:.3f}")
    print(f"risk_engine_binary_disagreement_rate: {binary_disagreement:.3f}")

    print("\n=== Validation: Disagreement by Action Tier ===")
    print(_disagreement_by_action_tier(frame).to_string())

    separability = _separability_checks(frame)
    print("\n=== Validation: Trivial Separability Checks ===")
    print(f"binary_logistic_auc: {separability['binary_auc']:.3f}")
    print(f"binary_logistic_accuracy: {separability['binary_accuracy']:.3f}")
    print(f"binary_decision_stump_accuracy: {separability['binary_stump_accuracy']:.3f}")
    print(
        "best_single_feature_binary: "
        f"{separability['best_single_feature']} (accuracy={separability['best_single_feature_accuracy']:.3f})"
    )
    print(f"action_multiclass_accuracy: {separability['action_accuracy']:.3f}")
    print(f"action_multiclass_balanced_accuracy: {separability['action_balanced_accuracy']:.3f}")
    print(f"action_multiclass_f1_macro: {separability['action_f1_macro']:.3f}")
    if separability["trivially_separable_classes"]:
        print("trivially_separable_classes:")
        for item in separability["trivially_separable_classes"]:
            print(f"  - {item}")
    else:
        print("trivially_separable_classes: none")

    profile_summary = (
        frame.groupby(["latent_profile", "label"]).size().unstack(fill_value=0).sort_index()
    )
    print("\n=== Validation: Scenario/Label Crosstab ===")
    print(profile_summary.to_string())

    verdict = _diagnostic_summary(
        frame=frame,
        average_overlap=average_overlap,
        engine_disagreement=engine_disagreement,
        separability=separability,
    )
    print("\n=== Validation: Diagnostic Summary ===")
    print(verdict)


def _write_dataset(rows: list[dict[str, Any]], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in FIELDS})


def main(rows: int = 5000, seed: int = 7, validate: bool = True) -> None:
    rng = random.Random(seed)
    risk_engine = RiskEngine()
    generated_rows = [build_row(index, rng=rng, risk_engine=risk_engine) for index in range(rows)]

    root = Path(__file__).resolve().parents[1]
    destination = root / "data" / "synthetic" / "synthetic_logins.csv"
    _write_dataset(generated_rows, destination=destination)

    if validate:
        _print_validation_report(generated_rows)
    print(f"\nWrote {rows} rows to {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate latent-profile synthetic login data.")
    parser.add_argument("--rows", type=int, default=5000, help="Number of rows to generate.")
    parser.add_argument("--seed", type=int, default=7, help="Random seed for reproducibility.")
    parser.add_argument(
        "--no-validate",
        action="store_true",
        help="Skip validation diagnostics in stdout.",
    )
    args = parser.parse_args()
    main(rows=args.rows, seed=args.seed, validate=not args.no_validate)

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, model_validator


class RiskTier(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class Action(str, Enum):
    ALLOW = "allow"
    REQUIRE_MFA = "require_mfa"
    FORCE_PASSWORD_RESET = "force_password_reset"
    TEMPORARY_LOCK = "temporary_lock"
    ESCALATE = "escalate"


class SignalName(str, Enum):
    NEW_DEVICE = "new_device"
    NEW_LOCATION = "new_location"
    VPN_OR_TOR = "vpn_or_tor"
    IMPOSSIBLE_TRAVEL = "impossible_travel"
    FAILED_ATTEMPTS = "failed_attempts"
    UNUSUAL_LOGIN_TIME = "unusual_login_time"
    PASSWORD_RESET_BEFORE_LOGIN = "password_reset_before_login"
    MFA_DISABLE_ATTEMPT = "mfa_disable_attempt"


class DocumentType(str, Enum):
    POLICY = "policy"
    PLAYBOOK = "playbook"
    CASE = "case"


class LoginEvent(BaseModel):
    user_id: str
    timestamp: datetime | str
    device_id: str
    device_type: str
    browser: str
    os: str
    ip_country: str
    city: str
    login_success: bool = True
    failed_attempts_before_success: int = 0
    is_new_device: bool = False
    is_new_location: bool = False
    vpn_or_tor_flag: bool = False
    impossible_travel_flag: bool = False
    hour_of_day: int

    @model_validator(mode="after")
    def validate_hour(self) -> "LoginEvent":
        if not 0 <= self.hour_of_day <= 23:
            raise ValueError("hour_of_day must be between 0 and 23")
        return self


class AccountContext(BaseModel):
    user_id: str
    account_age_days: int
    trusted_devices: int = 0
    avg_login_hour: int = 9
    prior_password_resets: int = 0
    prior_mfa_changes: int = 0


class PostLoginActions(BaseModel):
    password_change: bool = False
    mfa_disable_attempt: bool = False
    email_change: bool = False
    sensitive_action_attempt: bool = False
    password_reset_before_login: bool = False


class TriggeredSignal(BaseModel):
    name: SignalName
    weight: float
    reason: str


class RiskAssessment(BaseModel):
    triggered_signals: list[TriggeredSignal]
    rule_score: float
    ml_score: float
    hybrid_score: float
    risk_score: float
    risk_tier: RiskTier
    retrieval_queries: list[str]
    deterministic_overrides: list[str] = Field(default_factory=list)


class DocumentChunk(BaseModel):
    chunk_id: str
    text: str
    doc_type: DocumentType
    source: str
    title: str | None = None
    url: str | None = None
    section: str | None = None
    source_type: str | None = None
    risk_level: RiskTier | None = None
    risk_level_hint: str | None = None
    retrieval_tags: list[str] = Field(default_factory=list)
    action_tags: list[Action] = Field(default_factory=list)
    candidate_actions: list[str] = Field(default_factory=list)
    signals: list[str] = Field(default_factory=list)
    signal_tags: list[SignalName] = Field(default_factory=list)


class RetrievedContext(BaseModel):
    policy_chunks: list[DocumentChunk] = Field(default_factory=list)
    case_matches: list[DocumentChunk] = Field(default_factory=list)


class DecisionResult(BaseModel):
    recommended_action: Action
    confidence: float
    reasoning_points: list[str]
    policy_constraints_applied: list[str]
    candidate_actions: list[Action]
    ranked_action_proposals: list[dict[str, Any]] = Field(default_factory=list)
    decision_source: str = "deterministic"


class CopilotRequest(BaseModel):
    login_event: LoginEvent
    account_context: AccountContext
    post_login_actions: PostLoginActions | None = None

    @property
    def post_actions(self) -> PostLoginActions:
        return self.post_login_actions or PostLoginActions()


class CopilotResponse(BaseModel):
    risk_tier: RiskTier
    rule_score: float
    ml_score: float
    hybrid_score: float
    recommended_action: Action
    confidence: float
    explanation: str
    risk_assessment_summary: str = ""
    evidence_for: list[str] = Field(default_factory=list)
    evidence_against: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    triggered_signals: list[TriggeredSignal]
    ranked_action_proposals: list[dict[str, Any]] = Field(default_factory=list)
    decision_source: str = "deterministic"
    policy_references: list[dict[str, Any]]
    similar_cases: list[dict[str, Any]]
    deterministic_policy_overrides: list[str] = Field(default_factory=list)
    analyst_override: Action | None = None

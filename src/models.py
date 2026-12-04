"""Typed Pydantic v2 data models for voice AI call sessions and audit reports."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

SpeakerType = Literal["agent", "user"]
SeverityLevel = Literal["CRITICAL", "HIGH", "MEDIUM"]


class CallTurn(BaseModel):
    """Represents a single conversational turn within a voice call session."""

    model_config = ConfigDict(validate_assignment=True)

    call_id: str = Field(
        ...,
        min_length=1,
        description="Unique identifier of the voice call session.",
    )
    turn_index: int = Field(
        ...,
        ge=0,
        description="Zero-based sequential index of the turn in the call.",
    )
    speaker: SpeakerType = Field(
        ...,
        description="Speaker role for this turn ('agent' or 'user').",
    )
    transcript: str = Field(
        ...,
        description="Transcribed or generated utterance text for this turn.",
    )
    timestamp_ms: int = Field(
        ...,
        ge=0,
        description="Turn timestamp in milliseconds.",
    )
    asr_confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        description="Automatic speech recognition confidence score in [0.0, 1.0].",
    )
    agent_state: str = Field(
        ...,
        min_length=1,
        description="Voice agent state machine or workflow stage at this turn.",
    )
    proposed_action: str | None = Field(
        default=None,
        description="Optional tool or action name proposed during this turn.",
    )


class VoiceCallSession(BaseModel):
    """Represents a complete voice call session and its associated metadata."""

    model_config = ConfigDict(validate_assignment=True)

    call_id: str = Field(
        ...,
        min_length=1,
        description="Unique identifier of the voice call session.",
    )
    tenant_id: str = Field(
        ...,
        min_length=1,
        description="Tenant or organization identifier owning the call.",
    )
    channel: str = Field(
        ...,
        min_length=1,
        description="Communication channel identifier (e.g., inbound_sip, webrtc).",
    )
    turns: list[CallTurn] = Field(
        default_factory=list,
        description="Ordered list of conversation turns in the session.",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Session-level context such as auth_verified, consent_given, "
            "and product_category."
        ),
    )


class InvariantViolation(BaseModel):
    """Represents a single policy or safety invariant violation detected in a call."""

    model_config = ConfigDict(validate_assignment=True)

    invariant_id: str = Field(
        ...,
        min_length=1,
        description="Unique identifier of the violated invariant rule.",
    )
    severity: SeverityLevel = Field(
        ...,
        description="Severity classification ('CRITICAL', 'HIGH', or 'MEDIUM').",
    )
    call_id: str = Field(
        ...,
        min_length=1,
        description="Unique identifier of the call where the violation occurred.",
    )
    turn_index: int = Field(
        ...,
        ge=0,
        description="Zero-based turn index associated with the violation.",
    )
    reason: str = Field(
        ...,
        min_length=1,
        description="Clear explanation of why the invariant was violated.",
    )
    evidence: str = Field(
        ...,
        description="Supporting transcript snippet or structured evidence.",
    )


class CallAuditReport(BaseModel):
    """Represents the final deterministic audit outcome for a voice call session."""

    model_config = ConfigDict(validate_assignment=True)

    call_id: str = Field(
        ...,
        min_length=1,
        description="Unique identifier of the audited voice call session.",
    )
    is_safe: bool = Field(
        ...,
        description="True when no blocking invariant violations were detected.",
    )
    risk_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        description="Normalized risk score in [0.0, 1.0].",
    )
    violations: list[InvariantViolation] = Field(
        default_factory=list,
        description="Invariant violations identified during the audit.",
    )
    latency_ms: float = Field(
        ...,
        ge=0.0,
        allow_inf_nan=False,
        description="Audit execution latency in milliseconds.",
    )
    audited_turns: int = Field(
        ...,
        ge=0,
        description="Number of turns evaluated during the audit.",
    )

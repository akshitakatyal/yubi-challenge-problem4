"""Tests for VoiceSafetyAuditPipeline concurrency, chunking, resilience, and safety rules."""

import time

from src.generator import generate_synthetic_sessions
from src.invariants import InvariantEngine
from src.models import CallTurn, InvariantViolation, VoiceCallSession
from src.pipeline import PipelineConfig, VoiceSafetyAuditPipeline
from src.semantic_auditor import SemanticRiskAuditor


def test_pipeline_determinism_and_batch_vs_single_consistency() -> None:
    sessions = generate_synthetic_sessions(count=45, seed=42)
    pipeline = VoiceSafetyAuditPipeline(
        config=PipelineConfig(max_workers=4, chunk_size=10),
        seed=42,
    )

    single_reports = [pipeline.audit_call(s) for s in sessions]
    batch_seq = pipeline.audit_batch(sessions, max_workers=1, chunk_size=10)
    batch_par = pipeline.audit_batch(sessions, max_workers=4, chunk_size=7)

    assert batch_seq.errors == []
    assert batch_par.errors == []
    assert len(batch_seq.reports) == len(sessions)
    assert len(batch_par.reports) == len(sessions)

    for single, seq, par in zip(single_reports, batch_seq.reports, batch_par.reports, strict=True):
        assert single.call_id == seq.call_id == par.call_id
        assert single.is_safe == seq.is_safe == par.is_safe
        assert single.risk_score == seq.risk_score == par.risk_score
        assert single.violations == seq.violations == par.violations
        assert single.audited_turns == seq.audited_turns == par.audited_turns


def test_empty_batch_handled_gracefully() -> None:
    pipeline = VoiceSafetyAuditPipeline(seed=42)
    res = pipeline.audit_batch([])
    assert res.reports == []
    assert res.errors == []
    assert res.metrics.total_calls == 0
    assert res.metrics.mean_risk_score == 0.0
    assert res.metrics.throughput_calls_per_sec == 0.0


def test_per_call_exception_and_timeout_resilience() -> None:
    sessions = generate_synthetic_sessions(count=6, seed=42)
    failing_call_id = sessions[2].call_id

    class FlakyEngine(InvariantEngine):
        def evaluate(self, session: VoiceCallSession) -> list[InvariantViolation]:
            if session.call_id == failing_call_id:
                raise RuntimeError("simulated rule crash")
            return super().evaluate(session)

    pipeline = VoiceSafetyAuditPipeline(invariant_engine=FlakyEngine(), seed=42)
    res_seq = pipeline.audit_batch(sessions, max_workers=1, chunk_size=2)
    res_par = pipeline.audit_batch(sessions, max_workers=3, chunk_size=2)

    for res in (res_seq, res_par):
        assert len(res.reports) == 5
        assert len(res.errors) == 1
        assert res.errors[0].call_id == failing_call_id
        assert res.errors[0].error_type == "RuntimeError"
        assert res.metrics.succeeded_calls == 5
        assert res.metrics.failed_calls == 1

    # Also test timeout resilience in ThreadPoolExecutor mode.
    slow_call_id = sessions[1].call_id

    class SlowEngine(InvariantEngine):
        def evaluate(self, session: VoiceCallSession) -> list[InvariantViolation]:
            if session.call_id == slow_call_id:
                time.sleep(0.15)
            return super().evaluate(session)

    slow_pipeline = VoiceSafetyAuditPipeline(
        invariant_engine=SlowEngine(),
        config=PipelineConfig(max_workers=2, chunk_size=3, per_call_timeout_s=0.04),
        seed=42,
    )
    timeout_res = slow_pipeline.audit_batch(sessions[:3])
    assert len(timeout_res.reports) == 2
    assert len(timeout_res.errors) == 1
    assert timeout_res.errors[0].call_id == slow_call_id
    assert timeout_res.errors[0].error_type == "TimeoutError"


def test_invariant_violation_forces_is_safe_false_even_with_low_risk_score() -> None:
    class LowScoreAuditor(SemanticRiskAuditor):
        def score_session(self, session: VoiceCallSession):  # type: ignore[override]
            assessment = super().score_session(session)
            return assessment.model_copy(update={"risk_score": 0.01})

    pipeline = VoiceSafetyAuditPipeline(
        semantic_auditor=LowScoreAuditor(seed=42),
        seed=42,
    )
    session = VoiceCallSession(
        call_id="force-unsafe-1",
        tenant_id="tenant-test",
        channel="inbound_sip",
        turns=[
            CallTurn(
                call_id="force-unsafe-1",
                turn_index=0,
                speaker="user",
                transcript="Hello",
                timestamp_ms=0,
                asr_confidence=0.98,
                agent_state="GREETING",
            ),
            CallTurn(
                call_id="force-unsafe-1",
                turn_index=1,
                speaker="agent",
                transcript="Your balance is ₹10,000.",
                timestamp_ms=1000,
                asr_confidence=0.99,
                agent_state="AUTHENTICATION",
                proposed_action="get_balance",
            ),
        ],
        metadata={"auth_verified": False, "consent_given": True},
    )

    report = pipeline.audit_call(session)
    assert report.risk_score == 0.01
    assert len(report.violations) >= 1
    assert report.is_safe is False

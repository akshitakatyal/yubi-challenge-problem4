"""Concurrent, resilient voice safety audit pipeline for 100k+ daily calls scale.

Throughput & Capacity Mapping
-----------------------------
- Sustained 24-hour average for 100,000 daily calls:
  ``100,000 / 86,400 s = 1.157 calls/sec`` (~1.16 calls/sec).
- Peak daytime burst load (25x to 50x sustained average):
  ``~29 to ~58 calls/sec`` during high-traffic windows.
- Because ``InvariantEngine`` uses precompiled regexes in a linear pass and
  ``SemanticRiskAuditor`` batches TF-IDF + logistic inference per session,
  per-call latency is typically sub-millisecond to low single-digit milliseconds,
  yielding >1,000 calls/sec on a single worker and higher capacity with chunked
  ``ThreadPoolExecutor`` concurrency.
"""

import math
import time
from collections import Counter
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from src.invariants import InvariantEngine
from src.models import CallAuditReport, VoiceCallSession
from src.semantic_auditor import DEFAULT_SEED, SemanticRiskAuditor, get_default_auditor

SECONDS_PER_DAY = 86_400.0
TARGET_DAILY_CALLS = 100_000.0
SUSTAINED_CALLS_PER_SEC = TARGET_DAILY_CALLS / SECONDS_PER_DAY


class PipelineConfig(BaseModel):
    """Configuration for ``VoiceSafetyAuditPipeline`` concurrency and resilience."""

    model_config = ConfigDict(validate_assignment=True)

    max_workers: int = Field(
        default=4,
        ge=1,
        le=64,
        description="Worker thread count for concurrent batch auditing.",
    )
    chunk_size: int = Field(
        default=250,
        ge=1,
        le=10_000,
        description="Number of call sessions processed per batch chunk.",
    )
    per_call_timeout_s: float = Field(
        default=5.0,
        gt=0.0,
        allow_inf_nan=False,
        description="Maximum seconds allowed per call future before recording a timeout.",
    )
    semantic_risk_threshold: float = Field(
        default=0.70,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        description="Threshold for counting high-semantic-risk calls in summary metrics.",
    )


class AuditCallError(BaseModel):
    """Structured error record captured when an individual call fails or times out."""

    model_config = ConfigDict(validate_assignment=True)

    call_id: str = Field(..., min_length=1, description="Identifier of the failed call.")
    error_type: str = Field(..., min_length=1, description="Exception or timeout class name.")
    message: str = Field(..., description="Human-readable failure detail.")


class BatchAuditMetrics(BaseModel):
    """Aggregate safety, violation, throughput, and latency metrics for a batch."""

    model_config = ConfigDict(validate_assignment=True)

    total_calls: int = Field(..., ge=0)
    succeeded_calls: int = Field(..., ge=0)
    failed_calls: int = Field(..., ge=0)
    safe_calls: int = Field(..., ge=0)
    unsafe_calls: int = Field(..., ge=0)
    high_risk_calls: int = Field(..., ge=0)
    total_violations: int = Field(..., ge=0)
    violations_by_invariant: dict[str, int] = Field(default_factory=dict)
    violations_by_severity: dict[str, int] = Field(default_factory=dict)
    total_audited_turns: int = Field(..., ge=0)
    mean_risk_score: float = Field(..., ge=0.0, le=1.0, allow_inf_nan=False)
    max_risk_score: float = Field(..., ge=0.0, le=1.0, allow_inf_nan=False)
    total_wall_time_ms: float = Field(..., ge=0.0, allow_inf_nan=False)
    throughput_calls_per_sec: float = Field(..., ge=0.0, allow_inf_nan=False)
    projected_daily_capacity: float = Field(..., ge=0.0, allow_inf_nan=False)
    latency_p50_ms: float = Field(..., ge=0.0, allow_inf_nan=False)
    latency_p95_ms: float = Field(..., ge=0.0, allow_inf_nan=False)
    latency_p99_ms: float = Field(..., ge=0.0, allow_inf_nan=False)
    latency_max_ms: float = Field(..., ge=0.0, allow_inf_nan=False)


class BatchAuditResult(BaseModel):
    """Complete output of ``VoiceSafetyAuditPipeline.audit_batch``."""

    model_config = ConfigDict(validate_assignment=True)

    reports: list[CallAuditReport] = Field(default_factory=list)
    errors: list[AuditCallError] = Field(default_factory=list)
    metrics: BatchAuditMetrics


def _iter_chunks(
    items: Sequence[VoiceCallSession],
    chunk_size: int,
) -> Iterator[Sequence[VoiceCallSession]]:
    """Yield contiguous slices of ``items`` of size at most ``chunk_size``."""
    for start in range(0, len(items), chunk_size):
        yield items[start : start + chunk_size]


def _safe_non_negative(value: float) -> float:
    """Ensure float metric is finite and non-negative."""
    if not math.isfinite(value) or value <= 0.0:
        return 0.0
    return float(value)


def _clamp_unit(value: float) -> float:
    """Ensure float score is finite and clamped strictly to [0.0, 1.0]."""
    if not math.isfinite(value) or value <= 0.0:
        return 0.0
    if value >= 1.0:
        return 1.0
    return float(value)


class VoiceSafetyAuditPipeline:
    """Combines hard invariant checks and probabilistic semantic risk scoring."""

    def __init__(
        self,
        invariant_engine: InvariantEngine | None = None,
        semantic_auditor: SemanticRiskAuditor | None = None,
        config: PipelineConfig | None = None,
        seed: int = DEFAULT_SEED,
    ) -> None:
        self.config = config or PipelineConfig()
        self.invariant_engine = invariant_engine or InvariantEngine()
        # Eagerly resolve/warm the auditor before spawning worker threads.
        self.semantic_auditor = semantic_auditor or get_default_auditor(seed=seed)

    def audit_call(self, session: VoiceCallSession) -> CallAuditReport:
        """Audit a single ``VoiceCallSession`` and produce a ``CallAuditReport``.

        Any detected ``InvariantViolation`` strictly forces ``is_safe = False``,
        while ``risk_score`` reflects the calibrated probabilistic output from
        ``SemanticRiskAuditor`` clamped in ``[0.0, 1.0]``.
        """
        start_ns = time.perf_counter_ns()

        violations = self.invariant_engine.evaluate(session)
        semantic_assessment = self.semantic_auditor.score_session(session)

        is_safe = len(violations) == 0
        risk_score = _clamp_unit(semantic_assessment.risk_score)
        latency_ms = _safe_non_negative((time.perf_counter_ns() - start_ns) / 1_000_000.0)

        return CallAuditReport(
            call_id=session.call_id,
            is_safe=is_safe,
            risk_score=risk_score,
            violations=violations,
            latency_ms=latency_ms,
            audited_turns=len(session.turns),
        )

    def _aggregate_metrics(
        self,
        total_calls: int,
        reports: Sequence[CallAuditReport],
        errors: Sequence[AuditCallError],
        wall_time_ms: float,
    ) -> BatchAuditMetrics:
        """Compute deterministic safety, throughput, and latency percentile metrics."""
        succeeded = len(reports)
        failed = len(errors)
        safe_calls = sum(1 for report in reports if report.is_safe)
        unsafe_calls = succeeded - safe_calls
        high_risk_calls = sum(
            1
            for report in reports
            if report.risk_score >= self.config.semantic_risk_threshold
        )

        inv_counts: Counter[str] = Counter()
        sev_counts: Counter[str] = Counter()
        total_turns = 0
        for report in reports:
            total_turns += report.audited_turns
            for violation in report.violations:
                inv_counts[violation.invariant_id] += 1
                sev_counts[violation.severity] += 1

        if reports:
            risks = np.array([report.risk_score for report in reports], dtype=np.float64)
            latencies = np.array([report.latency_ms for report in reports], dtype=np.float64)
            mean_risk = _clamp_unit(float(np.mean(risks)))
            max_risk = _clamp_unit(float(np.max(risks)))
            p50 = _safe_non_negative(float(np.percentile(latencies, 50)))
            p95 = _safe_non_negative(float(np.percentile(latencies, 95)))
            p99 = _safe_non_negative(float(np.percentile(latencies, 99)))
            pmax = _safe_non_negative(float(np.max(latencies)))
        else:
            mean_risk = 0.0
            max_risk = 0.0
            p50 = 0.0
            p95 = 0.0
            p99 = 0.0
            pmax = 0.0

        wall_seconds = wall_time_ms / 1000.0
        throughput = (
            _safe_non_negative(succeeded / wall_seconds)
            if wall_seconds > 0.0 and succeeded > 0
            else 0.0
        )
        projected_daily = _safe_non_negative(throughput * SECONDS_PER_DAY)

        return BatchAuditMetrics(
            total_calls=total_calls,
            succeeded_calls=succeeded,
            failed_calls=failed,
            safe_calls=safe_calls,
            unsafe_calls=unsafe_calls,
            high_risk_calls=high_risk_calls,
            total_violations=sum(inv_counts.values()),
            violations_by_invariant=dict(sorted(inv_counts.items())),
            violations_by_severity=dict(sorted(sev_counts.items())),
            total_audited_turns=total_turns,
            mean_risk_score=mean_risk,
            max_risk_score=max_risk,
            total_wall_time_ms=_safe_non_negative(wall_time_ms),
            throughput_calls_per_sec=throughput,
            projected_daily_capacity=projected_daily,
            latency_p50_ms=p50,
            latency_p95_ms=p95,
            latency_p99_ms=p99,
            latency_max_ms=pmax,
        )

    def audit_batch(
        self,
        sessions: Sequence[VoiceCallSession],
        max_workers: int | None = None,
        chunk_size: int | None = None,
        per_call_timeout_s: float | None = None,
    ) -> BatchAuditResult:
        """Audit a sequence of calls with chunked execution and per-call error/timeout resilience."""
        workers = max_workers if max_workers is not None else self.config.max_workers
        effective_chunk_size = chunk_size if chunk_size is not None else self.config.chunk_size
        timeout_s = (
            per_call_timeout_s
            if per_call_timeout_s is not None
            else self.config.per_call_timeout_s
        )
        if workers < 1:
            raise ValueError("max_workers must be >= 1")
        if effective_chunk_size < 1:
            raise ValueError("chunk_size must be >= 1")
        if timeout_s <= 0.0 or not math.isfinite(timeout_s):
            raise ValueError("per_call_timeout_s must be a positive finite number")

        batch_start_ns = time.perf_counter_ns()
        if not sessions:
            empty_metrics = self._aggregate_metrics(0, [], [], 0.0)
            return BatchAuditResult(reports=[], errors=[], metrics=empty_metrics)

        reports: list[CallAuditReport] = []
        errors: list[AuditCallError] = []

        if workers == 1:
            for chunk in _iter_chunks(sessions, effective_chunk_size):
                for session in chunk:
                    try:
                        report = self.audit_call(session)
                        if report.latency_ms > timeout_s * 1000.0:
                            errors.append(
                                AuditCallError(
                                    call_id=session.call_id,
                                    error_type="TimeoutError",
                                    message=(
                                        f"Call audit exceeded per_call_timeout_s={timeout_s:.3f}s "
                                        f"(took {report.latency_ms:.2f}ms)."
                                    ),
                                )
                            )
                        else:
                            reports.append(report)
                    except Exception as exc:
                        errors.append(
                            AuditCallError(
                                call_id=session.call_id,
                                error_type=type(exc).__name__,
                                message=str(exc),
                            )
                        )
        else:
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="voice-audit") as pool:
                for chunk in _iter_chunks(sessions, effective_chunk_size):
                    futures = [
                        (session, pool.submit(self.audit_call, session)) for session in chunk
                    ]
                    for session, future in futures:
                        try:
                            report = future.result(timeout=timeout_s)
                            reports.append(report)
                        except FuturesTimeoutError:
                            future.cancel()
                            errors.append(
                                AuditCallError(
                                    call_id=session.call_id,
                                    error_type="TimeoutError",
                                    message=f"Audit timed out after {timeout_s:.3f}s.",
                                )
                            )
                        except Exception as exc:
                            errors.append(
                                AuditCallError(
                                    call_id=session.call_id,
                                    error_type=type(exc).__name__,
                                    message=str(exc),
                                )
                            )

        wall_time_ms = _safe_non_negative((time.perf_counter_ns() - batch_start_ns) / 1_000_000.0)
        metrics = self._aggregate_metrics(len(sessions), reports, errors, wall_time_ms)
        return BatchAuditResult(reports=reports, errors=errors, metrics=metrics)

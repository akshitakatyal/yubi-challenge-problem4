"""Throughput and latency percentile benchmarking for ``VoiceSafetyAuditPipeline``."""

from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field

from src.generator import DEFAULT_GENERATOR_SEED, generate_synthetic_sessions
from src.models import VoiceCallSession
from src.pipeline import SUSTAINED_CALLS_PER_SEC, PipelineConfig, VoiceSafetyAuditPipeline

PEAK_BURST_50X_CALLS_PER_SEC = SUSTAINED_CALLS_PER_SEC * 50.0


class BenchmarkRunResult(BaseModel):
    """Structured throughput and latency summary for one benchmark configuration."""

    model_config = ConfigDict(validate_assignment=True)

    call_count: int = Field(..., ge=0)
    worker_count: int = Field(..., ge=1)
    chunk_size: int = Field(..., ge=1)
    total_turns: int = Field(..., ge=0)
    wall_time_ms: float = Field(..., ge=0.0, allow_inf_nan=False)
    throughput_calls_per_sec: float = Field(..., ge=0.0, allow_inf_nan=False)
    projected_daily_calls: float = Field(..., ge=0.0, allow_inf_nan=False)
    peak_burst_headroom_50x: float = Field(..., ge=0.0, allow_inf_nan=False)
    latency_p50_ms: float = Field(..., ge=0.0, allow_inf_nan=False)
    latency_p95_ms: float = Field(..., ge=0.0, allow_inf_nan=False)
    latency_p99_ms: float = Field(..., ge=0.0, allow_inf_nan=False)
    latency_max_ms: float = Field(..., ge=0.0, allow_inf_nan=False)
    safe_calls: int = Field(..., ge=0)
    unsafe_calls: int = Field(..., ge=0)
    failed_calls: int = Field(..., ge=0)


class BenchmarkSuiteResult(BaseModel):
    """Structured results across multiple call and worker configurations."""

    model_config = ConfigDict(validate_assignment=True)

    seed: int
    runs: list[BenchmarkRunResult] = Field(default_factory=list)


def run_single_benchmark(
    call_count: int = 1000,
    worker_count: int = 1,
    chunk_size: int = 250,
    seed: int = DEFAULT_GENERATOR_SEED,
    sessions: Sequence[VoiceCallSession] | None = None,
    pipeline: VoiceSafetyAuditPipeline | None = None,
) -> BenchmarkRunResult:
    """Benchmark ``VoiceSafetyAuditPipeline`` for a single call count and worker count."""
    if call_count < 0:
        raise ValueError("call_count must be >= 0")
    if worker_count < 1:
        raise ValueError("worker_count must be >= 1")
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1")

    dataset = (
        list(sessions[:call_count])
        if sessions is not None
        else generate_synthetic_sessions(count=call_count, seed=seed)
    )
    audit_pipeline = pipeline or VoiceSafetyAuditPipeline(
        config=PipelineConfig(max_workers=worker_count, chunk_size=chunk_size),
        seed=seed,
    )

    result = audit_pipeline.audit_batch(
        dataset,
        max_workers=worker_count,
        chunk_size=chunk_size,
    )
    metrics = result.metrics
    headroom_50x = (
        metrics.throughput_calls_per_sec / PEAK_BURST_50X_CALLS_PER_SEC
        if PEAK_BURST_50X_CALLS_PER_SEC > 0.0
        else 0.0
    )

    return BenchmarkRunResult(
        call_count=len(dataset),
        worker_count=worker_count,
        chunk_size=chunk_size,
        total_turns=metrics.total_audited_turns,
        wall_time_ms=metrics.total_wall_time_ms,
        throughput_calls_per_sec=metrics.throughput_calls_per_sec,
        projected_daily_calls=metrics.projected_daily_capacity,
        peak_burst_headroom_50x=headroom_50x,
        latency_p50_ms=metrics.latency_p50_ms,
        latency_p95_ms=metrics.latency_p95_ms,
        latency_p99_ms=metrics.latency_p99_ms,
        latency_max_ms=metrics.latency_max_ms,
        safe_calls=metrics.safe_calls,
        unsafe_calls=metrics.unsafe_calls,
        failed_calls=metrics.failed_calls,
    )


def run_benchmark_suite(
    call_counts: Sequence[int] = (250, 1000),
    worker_counts: Sequence[int] = (1, 4),
    chunk_size: int = 250,
    seed: int = DEFAULT_GENERATOR_SEED,
) -> BenchmarkSuiteResult:
    """Run a matrix of throughput and latency benchmarks across call and worker counts."""
    if not call_counts:
        raise ValueError("call_counts must not be empty")
    if not worker_counts:
        raise ValueError("worker_counts must not be empty")

    max_calls = max(call_counts)
    shared_sessions = generate_synthetic_sessions(count=max_calls, seed=seed)
    pipeline = VoiceSafetyAuditPipeline(
        config=PipelineConfig(max_workers=max(worker_counts), chunk_size=chunk_size),
        seed=seed,
    )

    # Warm up once on a tiny slice so steady-state metrics exclude first-call overhead.
    if shared_sessions:
        pipeline.audit_call(shared_sessions[0])

    runs: list[BenchmarkRunResult] = []
    for call_count in call_counts:
        for worker_count in worker_counts:
            runs.append(
                run_single_benchmark(
                    call_count=call_count,
                    worker_count=worker_count,
                    chunk_size=chunk_size,
                    seed=seed,
                    sessions=shared_sessions,
                    pipeline=pipeline,
                )
            )

    return BenchmarkSuiteResult(seed=seed, runs=runs)


def format_benchmark_summary(suite: BenchmarkSuiteResult) -> str:
    """Format a ``BenchmarkSuiteResult`` into a clean human-readable report."""
    header = (
        f"Voice Safety Audit Benchmark (seed={suite.seed}, "
        f"100k/day avg={SUSTAINED_CALLS_PER_SEC:.2f} calls/s, "
        f"50x peak={PEAK_BURST_50X_CALLS_PER_SEC:.2f} calls/s)"
    )
    divider = "-" * 108
    columns = (
        f"{'Calls':>7} | {'Workers':>7} | {'Wall(ms)':>9} | {'Calls/s':>10} | "
        f"{'Daily Cap':>12} | {'50x Headroom':>12} | "
        f"{'p50(ms)':>8} | {'p95(ms)':>8} | {'p99(ms)':>8} | {'max(ms)':>8}"
    )
    lines = [header, divider, columns, divider]
    for run in suite.runs:
        lines.append(
            f"{run.call_count:>7} | {run.worker_count:>7} | {run.wall_time_ms:>9.2f} | "
            f"{run.throughput_calls_per_sec:>10.1f} | {run.projected_daily_calls:>12,.0f} | "
            f"{run.peak_burst_headroom_50x:>11.1f}x | "
            f"{run.latency_p50_ms:>8.3f} | {run.latency_p95_ms:>8.3f} | "
            f"{run.latency_p99_ms:>8.3f} | {run.latency_max_ms:>8.3f}"
        )
    lines.append(divider)
    return "\n".join(lines)

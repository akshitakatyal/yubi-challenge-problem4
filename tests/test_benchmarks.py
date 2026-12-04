"""Tests for throughput and latency benchmarking in src/benchmark.py."""

import math

from src.benchmark import format_benchmark_summary, run_benchmark_suite


def test_fast_benchmark_slice_metrics_and_formatting() -> None:
    suite = run_benchmark_suite(
        call_counts=(60,),
        worker_counts=(1, 2),
        chunk_size=30,
        seed=42,
    )

    assert len(suite.runs) == 2
    for run in suite.runs:
        assert run.call_count == 60
        assert run.failed_calls == 0
        assert run.total_turns > 0
        assert run.wall_time_ms > 0.0
        assert run.throughput_calls_per_sec > 0.0
        assert run.projected_daily_calls > 100_000.0
        assert run.peak_burst_headroom_50x > 1.0
        for metric in (
            run.latency_p50_ms,
            run.latency_p95_ms,
            run.latency_p99_ms,
            run.latency_max_ms,
        ):
            assert math.isfinite(metric)
            assert metric >= 0.0
        assert run.latency_p50_ms <= run.latency_p95_ms <= run.latency_p99_ms <= run.latency_max_ms

    summary = format_benchmark_summary(suite)
    assert "Voice Safety Audit Benchmark" in summary
    assert "60" in summary

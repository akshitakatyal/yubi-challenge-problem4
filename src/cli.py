"""Command-line interface for auditing voice call datasets and running benchmarks."""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from pydantic import TypeAdapter

from src.benchmark import format_benchmark_summary, run_benchmark_suite
from src.generator import DEFAULT_GENERATOR_SEED, generate_synthetic_sessions
from src.models import VoiceCallSession
from src.pipeline import BatchAuditResult, PipelineConfig, VoiceSafetyAuditPipeline


def _load_sessions_from_json(path: Path) -> list[VoiceCallSession]:
    """Load and validate a JSON array of ``VoiceCallSession`` objects from disk."""
    raw = path.read_text(encoding="utf-8")
    adapter = TypeAdapter(list[VoiceCallSession])
    return adapter.validate_json(raw)


def _format_audit_summary(result: BatchAuditResult) -> str:
    """Render a concise human-readable summary of a ``BatchAuditResult``."""
    m = result.metrics
    lines = [
        "Voice Safety Audit Summary",
        "-" * 72,
        f"Total Calls      : {m.total_calls} (succeeded={m.succeeded_calls}, failed={m.failed_calls})",
        f"Safety Breakdown : safe={m.safe_calls}, unsafe={m.unsafe_calls}, high_risk={m.high_risk_calls}",
        f"Total Turns      : {m.total_audited_turns}",
        f"Violations Found : {m.total_violations}",
        f"Risk Score       : mean={m.mean_risk_score:.3f}, max={m.max_risk_score:.3f}",
        (
            f"Throughput       : {m.throughput_calls_per_sec:.1f} calls/s "
            f"(projected {m.projected_daily_capacity:,.0f} calls/day)"
        ),
        (
            f"Latency (ms)     : p50={m.latency_p50_ms:.3f}, p95={m.latency_p95_ms:.3f}, "
            f"p99={m.latency_p99_ms:.3f}, max={m.latency_max_ms:.3f}"
        ),
    ]

    if m.violations_by_invariant:
        lines.append("Violations by Invariant:")
        for inv_id, count in m.violations_by_invariant.items():
            lines.append(f"  - {inv_id}: {count}")

    if m.violations_by_severity:
        lines.append("Violations by Severity:")
        for severity, count in m.violations_by_severity.items():
            lines.append(f"  - {severity}: {count}")

    if result.errors:
        lines.append("Errors:")
        for err in result.errors[:5]:
            lines.append(f"  - {err.call_id} [{err.error_type}]: {err.message}")

    lines.append("-" * 72)
    return "\n".join(lines)


def _run_audit_command(
    count: int,
    seed: int,
    workers: int,
    chunk_size: int,
    input_json: Path | None,
    as_json: bool,
) -> int:
    """Execute the ``audit`` workflow and print formatted or JSON output."""
    sessions = (
        _load_sessions_from_json(input_json)
        if input_json is not None
        else generate_synthetic_sessions(count=count, seed=seed)
    )
    pipeline = VoiceSafetyAuditPipeline(
        config=PipelineConfig(max_workers=workers, chunk_size=chunk_size),
        seed=seed,
    )
    result = pipeline.audit_batch(sessions, max_workers=workers, chunk_size=chunk_size)

    if as_json:
        print(result.model_dump_json(indent=2))
    else:
        print(_format_audit_summary(result))
    return 0


def _run_benchmark_command(
    counts: Sequence[int],
    workers: Sequence[int],
    chunk_size: int,
    seed: int,
    as_json: bool,
) -> int:
    """Execute the ``benchmark`` workflow and print formatted or JSON output."""
    suite = run_benchmark_suite(
        call_counts=counts,
        worker_counts=workers,
        chunk_size=chunk_size,
        seed=seed,
    )
    if as_json:
        print(suite.model_dump_json(indent=2))
    else:
        print(format_benchmark_summary(suite))
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser with ``audit``, ``benchmark``, and default modes."""
    parser = argparse.ArgumentParser(
        prog="voice-audit",
        description="Voice AI Agent Safety Invariant & Semantic Risk Audit CLI",
    )
    parser.add_argument(
        "--json",
        dest="root_json",
        action="store_true",
        help="Emit structured JSON output.",
    )
    subparsers = parser.add_subparsers(dest="command")

    audit_parser = subparsers.add_parser(
        "audit",
        help="Audit a synthetic or JSON-loaded dataset of VoiceCallSession calls.",
    )
    audit_parser.add_argument("--count", type=int, default=60, help="Synthetic call count.")
    audit_parser.add_argument("--seed", type=int, default=DEFAULT_GENERATOR_SEED, help="RNG seed.")
    audit_parser.add_argument("--workers", type=int, default=4, help="ThreadPool worker count.")
    audit_parser.add_argument("--chunk-size", type=int, default=25, help="Batch chunk size.")
    audit_parser.add_argument(
        "--input-json",
        type=Path,
        default=None,
        help="Optional path to a JSON list of VoiceCallSession records.",
    )
    audit_parser.add_argument(
        "--json",
        dest="sub_json",
        action="store_true",
        help="Emit JSON output.",
    )

    bench_parser = subparsers.add_parser(
        "benchmark",
        help="Run pipeline throughput and latency percentile benchmarks.",
    )
    bench_parser.add_argument(
        "--counts",
        type=int,
        nargs="+",
        default=[250, 1000],
        help="List of call counts to benchmark.",
    )
    bench_parser.add_argument(
        "--workers",
        type=int,
        nargs="+",
        default=[1, 4],
        help="List of worker counts to benchmark.",
    )
    bench_parser.add_argument("--chunk-size", type=int, default=250, help="Batch chunk size.")
    bench_parser.add_argument("--seed", type=int, default=DEFAULT_GENERATOR_SEED, help="RNG seed.")
    bench_parser.add_argument(
        "--json",
        dest="sub_json",
        action="store_true",
        help="Emit JSON output.",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point supporting ``audit``, ``benchmark``, and combined default mode."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    as_json = bool(getattr(args, "root_json", False) or getattr(args, "sub_json", False))

    if args.command == "audit":
        return _run_audit_command(
            count=args.count,
            seed=args.seed,
            workers=args.workers,
            chunk_size=args.chunk_size,
            input_json=args.input_json,
            as_json=as_json,
        )

    if args.command == "benchmark":
        return _run_benchmark_command(
            counts=args.counts,
            workers=args.workers,
            chunk_size=args.chunk_size,
            seed=args.seed,
            as_json=as_json,
        )

    # Default mode: run both sample dataset audit and benchmark suite cleanly.
    sessions = generate_synthetic_sessions(count=60, seed=DEFAULT_GENERATOR_SEED)
    pipeline = VoiceSafetyAuditPipeline(
        config=PipelineConfig(max_workers=4, chunk_size=25),
        seed=DEFAULT_GENERATOR_SEED,
    )
    audit_result = pipeline.audit_batch(sessions, max_workers=4, chunk_size=25)
    benchmark_suite = run_benchmark_suite(
        call_counts=(250, 1000),
        worker_counts=(1, 4),
        chunk_size=250,
        seed=DEFAULT_GENERATOR_SEED,
    )

    if as_json:
        payload = {
            "audit": json.loads(audit_result.model_dump_json()),
            "benchmark": json.loads(benchmark_suite.model_dump_json()),
        }
        print(json.dumps(payload, indent=2))
    else:
        print(_format_audit_summary(audit_result))
        print()
        print(format_benchmark_summary(benchmark_suite))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

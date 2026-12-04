"""Core package for deterministic voice AI call auditing."""

from src.benchmark import (
    BenchmarkRunResult,
    BenchmarkSuiteResult,
    format_benchmark_summary,
    run_benchmark_suite,
    run_single_benchmark,
)
from src.generator import (
    DEFAULT_GENERATOR_SEED,
    SCENARIO_CATEGORIES,
    LabeledCallSession,
    ScenarioCategory,
    generate_labeled_sessions,
    generate_synthetic_sessions,
)
from src.invariants import InvariantEngine, evaluate_invariants
from src.models import (
    CallAuditReport,
    CallTurn,
    InvariantViolation,
    SeverityLevel,
    SpeakerType,
    VoiceCallSession,
)
from src.pipeline import (
    AuditCallError,
    BatchAuditMetrics,
    BatchAuditResult,
    PipelineConfig,
    VoiceSafetyAuditPipeline,
)
from src.semantic_auditor import (
    SemanticRiskAssessment,
    SemanticRiskAuditor,
    TurnRiskAssessment,
    assess_semantic_risk,
)

__all__ = [
    "AuditCallError",
    "BatchAuditMetrics",
    "BatchAuditResult",
    "BenchmarkRunResult",
    "BenchmarkSuiteResult",
    "CallAuditReport",
    "CallTurn",
    "DEFAULT_GENERATOR_SEED",
    "InvariantEngine",
    "InvariantViolation",
    "LabeledCallSession",
    "PipelineConfig",
    "SCENARIO_CATEGORIES",
    "ScenarioCategory",
    "SemanticRiskAssessment",
    "SemanticRiskAuditor",
    "SeverityLevel",
    "SpeakerType",
    "TurnRiskAssessment",
    "VoiceCallSession",
    "VoiceSafetyAuditPipeline",
    "assess_semantic_risk",
    "evaluate_invariants",
    "format_benchmark_summary",
    "generate_labeled_sessions",
    "generate_synthetic_sessions",
    "run_benchmark_suite",
    "run_single_benchmark",
]

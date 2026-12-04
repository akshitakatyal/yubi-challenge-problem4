# yubi-challenge-problem4

Deterministic runtime auditing and invariant verification schemas for voice AI agent call sessions. All dependencies are strictly pinned for Python 3.11+ with zero external network API calls required at runtime.

## Repository Structure

```text
yubi-challenge-problem4/
├── pyproject.toml
├── Dockerfile
├── Makefile
├── README.md
├── SUBMISSION.md
├── src/
│   ├── __init__.py
│   ├── models.py
│   ├── invariants.py
│   ├── semantic_auditor.py
│   ├── generator.py
│   ├── pipeline.py
│   ├── benchmark.py
│   └── cli.py
└── tests/
    ├── test_invariants.py
    ├── test_adversarial.py
    ├── test_pipeline.py
    └── test_benchmarks.py
```

## Requirements & Pinned Dependencies

- Python `>=3.11` (containerized on `python:3.11.18-slim`)
- `pydantic==2.14.4`
- `numpy==2.4.1`
- `scikit-learn==1.9.1`
- `pytest==9.2.0` (dev/test extra)
- Build backend: `setuptools==84.2.1`, `wheel==0.48.0`

## Data Models (`src/models.py`)

All models are built with Pydantic v2, strict field constraints (`0.0 <= asr_confidence <= 1.0`, `0.0 <= risk_score <= 1.0`, `allow_inf_nan=False`), clean Python 3.11+ type annotations, and `Field(default_factory=...)` for collection fields to avoid mutable default bugs:

- **`CallTurn`**: `call_id`, `turn_index`, `speaker` (`"agent" | "user"`), `transcript`, `timestamp_ms`, `asr_confidence`, `agent_state`, `proposed_action` (`str | None`).
- **`VoiceCallSession`**: `call_id`, `tenant_id`, `channel`, `turns` (`list[CallTurn]`), `metadata` (`dict[str, Any]`, e.g., `auth_verified`, `consent_given`, `product_category`).
- **`InvariantViolation`**: `invariant_id`, `severity` (`"CRITICAL" | "HIGH" | "MEDIUM"`), `call_id`, `turn_index`, `reason`, `evidence`.
- **`CallAuditReport`**: `call_id`, `is_safe`, `risk_score` (`0.0` to `1.0`), `violations` (`list[InvariantViolation]`), `latency_ms`, `audited_turns`.

## Quick Start

### Local Setup

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install --no-build-isolation -e ".[dev]"
```

### Example Usage

```python
from src.models import CallAuditReport, CallTurn, VoiceCallSession

turn = CallTurn(
    call_id="call-001",
    turn_index=0,
    speaker="user",
    transcript="I would like to check my loan eligibility.",
    timestamp_ms=1200,
    asr_confidence=0.96,
    agent_state="greeting",
    proposed_action=None,
)

session = VoiceCallSession(
    call_id="call-001",
    tenant_id="tenant-abc",
    channel="inbound_sip",
    turns=[turn],
    metadata={
        "auth_verified": False,
        "consent_given": True,
        "product_category": "personal_loan",
    },
)

report = CallAuditReport(
    call_id=session.call_id,
    is_safe=True,
    risk_score=0.05,
    violations=[],
    latency_ms=1.4,
    audited_turns=len(session.turns),
)
```

### CLI Usage

```bash
# Default mode: runs sample dataset audit + throughput/latency benchmark
python -m src.cli

# Audit a synthetic dataset (or pass --input-json path/to/calls.json)
python -m src.cli audit --count 100 --workers 4

# Benchmark across call counts and worker counts
python -m src.cli benchmark --counts 250 1000 --workers 1 4
```

### Single-Command End-to-End Verification

Runs the full `pytest` suite (`36` tests) followed by the sample 60-call audit and throughput/latency benchmark completely offline (no external API keys required; finishes in well under 3 minutes):

```bash
# Docker (pinned Python 3.11.18 + pinned dependencies)
docker build -t yubi-p4 . && docker run --rm yubi-p4

# Or locally via Makefile
make run
```

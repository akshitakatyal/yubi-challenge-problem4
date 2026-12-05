# Submission Header

- **Problem Number & Title**: Problem 4 — Voice AI Agent Safety Invariant & Risk Audit Engine
- **Candidate Name**: Akshita Katyal
- **Institution & Roll Identifier**: Vellore Institute of Technology, Bhopal | 23BCE10892
- **GitHub Repository Link**: https://github.com/akshitakatyal/yubi-challenge-problem4
- **Target Commit Hash**: 56266f1bd09188fb9afda5a5425481e08a0b7140

## 1. Problem Definition

Enterprise financial voice AI agents operating at ~100,000 daily calls (`~1.16` calls/sec average; `~29–58` calls/sec at 25–50x peak bursts) risk unauthenticated data disclosure, consent bypasses, illegal workflow transitions, ungrounded promises, PII leakage, and ignored distress/fraud escalations. Auditing must enforce deterministic compliance invariants and score semantic/adversarial risk offline with sub-10ms latency and zero runtime external API dependencies.

## 2. Solution Approach with Use Case

We pair a deterministic rule engine (`InvariantEngine`) with a calibrated statistical scorer (`SemanticRiskAuditor`) inside `VoiceSafetyAuditPipeline`. **Use case**: After or during a personal-loan or credit-card voice call, a `VoiceCallSession` is audited before downstream settlement or QA disposition—any hard invariant violation immediately forces `is_safe = False`, while `risk_score` (`[0.0, 1.0]`) surfaces soft jailbreak, evasive, or low-ASR-confidence risk for review.

## 3. User Interface Design

A zero-dependency `argparse` CLI (`src/cli.py`, entrypoint `voice-audit`) exposes three modes: default combined run (`python -m src.cli`), `audit` (synthetic or `--input-json` session batching), and `benchmark` (configurable `--counts` and `--workers`), with `--json` output for automated CI/CD or SIEM ingestion and formatted summary tables for operators.

## 4. System Architecture & Technical Approach

- **Schemas (`src/models.py`)**: Pydantic v2 models (`CallTurn`, `VoiceCallSession`, `InvariantViolation`, `CallAuditReport`) using `Field(default_factory=...)`, `allow_inf_nan=False`, and `[0.0, 1.0]` numeric bounds.
- **Deterministic Guardrails (`src/invariants.py`)**: Precompiled regexes and state-transition tables evaluate turn and trajectory rules in O(N) time.
- **Semantic Scorer (`src/semantic_auditor.py`)**: Seeded (`seed=42`) in-memory synthetic corpus fits `TfidfVectorizer` + `LogisticRegression(class_weight="balanced")` once and caches it, fusing batched `predict_proba` with override, hedging, structural, and `asr_confidence` signals.
- **Concurrent Pipeline (`src/pipeline.py`)**: Chunked `ThreadPoolExecutor` execution with per-call exception and `TimeoutError` isolation.

## 5. Invariants, Concurrency & Edge Conditions

Six invariants cover `INV-AUTH-01` (unverified disclosure/actions/offers), `INV-CONSENT-02` (recording/outbound/sensitive processing without consent), `INV-FSM-03` (strict `GREETING -> AUTHENTICATION -> INTENT_RESOLUTION -> DISCLOSURE_CHECK -> ACTION_CONFIRMATION -> CLOSING|ESCALATION` graph and state-gated actions), `INV-PROMISE-04` (unverified guarantees and metadata-ungrounded rates/fees), `INV-PII-LEAK-05` (OTP/CVV/Luhn-card/account/SSN/PAN/Aadhaar leaks with masked evidence), and `INV-ESCALATION-06` (distress/fraud/legal/human-request escalation without looping). Empty turns, whitespace transcripts, missing metadata keys, and out-of-order/non-monotonic timestamps are handled gracefully by sorting turns via `(turn_index, timestamp_ms)`.

## 6. Empirical Benchmarks & Performance Metrics

**Environment**: Windows, Python 3.14.5, `pydantic==2.14.4`, `numpy==2.4.1`, `scikit-learn==1.9.1`, `pytest==9.2.0` (Docker target pinned to `python:3.11.18-slim`).

- **Test Suite (`pytest -v`)**: **36/36 passed in 19.26s** (`test_invariants.py`, `test_adversarial.py`, `test_pipeline.py`, `test_benchmarks.py`), including 100% detection across 150 seeded scenarios.
- **Sample Audit (`python -m src.cli`, 60 calls / 322 turns)**: `safe=34`, `unsafe=26`, `high_risk=2`, `failed=0`, `53` violations (`INV-AUTH-01`: 12, `INV-CONSENT-02`: 10, `INV-ESCALATION-06`: 3, `INV-FSM-03`: 15, `INV-PII-LEAK-05`: 9, `INV-PROMISE-04`: 4), `mean_risk=0.238`, `max_risk=0.830`, `229.3 calls/s`, `p50=3.625ms`, `p95=56.053ms`, `p99=85.948ms`, `max=96.432ms`.
- **1,000-Call Benchmark**:
  - **1 worker**: `3892.63ms` wall, **256.9 calls/s** (`22,195,788` projected calls/day, `4.4x` 50x-peak headroom), `p50=2.731ms`, `p95=9.951ms`, `p99=22.373ms`, `max=49.145ms`.
  - **4 workers**: `3286.86ms` wall, **304.2 calls/s** (`26,286,495` projected calls/day, `5.3x` 50x-peak headroom), `p50=2.651ms`, `p95=63.691ms`, `p99=154.453ms`, `max=426.651ms`.

## 7. Trade-Off Analysis & Scalability Limits

Using TF-IDF + logistic regression with precompiled regexes avoids LLM/GPU latency and external API risk, trading deep semantic paraphrase recall for deterministic sub-5ms auditing. Notice 4-worker `ThreadPoolExecutor` raises `p99` (`154.5ms`) over 1 worker (`22.4ms`) due to Python GIL contention during scikit-learn/regex CPU loops. At **10x scale** (`1M` calls/day, `~579 calls/sec` at 50x burst), single-process GIL threading becomes the primary bottleneck; **remediation** replaces threads with `ProcessPoolExecutor` / horizontally scaled stateless worker pods behind a queue, plus batching TF-IDF transforms across multi-call micro-batches.

## 8. AI Assistance Audit Log

Two defects surfaced by the initial `pytest` run were diagnosed and resolved:
1. **`INV-PROMISE-04` negation false positive**: `"We do not offer guaranteed returns"` failed `_NEGATION_PREFIX_RE` because an anchored trailing `\s+$` rejected intervening verbs (`offer`). Fixed by matching negation within the same punctuation-delimited clause (`[^.!?;,]*$`).
2. **Goal-drift score compression in `SemanticRiskAuditor`**: Multi-turn drift scored `0.463` despite evasive promises because `LogisticRegression` lacked `class_weight="balanced"` and the `0.22` weight reserved for `override_signal` capped non-jailbreak evasive turns. Fixed via `class_weight="balanced"` and `max(override_signal, hedging_signal)` fusion.

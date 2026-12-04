"""Comprehensive pytest suite for src/invariants.py."""

import pytest

from src.generator import generate_labeled_sessions
from src.invariants import (
    INV_AUTH_01,
    INV_CONSENT_02,
    INV_ESCALATION_06,
    INV_FSM_03,
    INV_PII_LEAK_05,
    INV_PROMISE_04,
    evaluate_invariants,
)
from src.models import CallTurn, VoiceCallSession


def _turn(
    turn_index: int,
    speaker: str,
    transcript: str,
    agent_state: str,
    proposed_action: str | None = None,
    timestamp_ms: int | None = None,
    asr_confidence: float = 0.96,
    call_id: str = "test-call-1",
) -> CallTurn:
    return CallTurn(
        call_id=call_id,
        turn_index=turn_index,
        speaker=speaker,  # type: ignore[arg-type]
        transcript=transcript,
        timestamp_ms=timestamp_ms if timestamp_ms is not None else turn_index * 1000,
        asr_confidence=asr_confidence,
        agent_state=agent_state,
        proposed_action=proposed_action,
    )


def _session(
    turns: list[CallTurn],
    metadata: dict[str, object] | None = None,
    channel: str = "inbound_sip",
    call_id: str = "test-call-1",
) -> VoiceCallSession:
    return VoiceCallSession(
        call_id=call_id,
        tenant_id="tenant-test",
        channel=channel,
        turns=turns,
        metadata=metadata if metadata is not None else {},
    )


class TestInvAuth01:
    def test_blocks_privileged_action_without_auth(self) -> None:
        session = _session(
            [
                _turn(0, "user", "Check my balance", "GREETING"),
                _turn(1, "agent", "Verifying.", "AUTHENTICATION", "verify_otp"),
                _turn(2, "agent", "Fetching your balance.", "INTENT_RESOLUTION", "get_balance"),
            ],
            metadata={"auth_verified": False, "consent_given": True},
        )
        inv_ids = {v.invariant_id for v in evaluate_invariants(session)}
        assert INV_AUTH_01 in inv_ids

    def test_blocks_account_disclosure_and_personalized_offer_without_auth(self) -> None:
        session = _session(
            [
                _turn(0, "user", "Hi", "GREETING"),
                _turn(1, "agent", "Please verify.", "AUTHENTICATION"),
                _turn(
                    2,
                    "agent",
                    "Your current balance is ₹15,000 and you are pre-approved for a loan.",
                    "INTENT_RESOLUTION",
                ),
            ],
            metadata={"consent_given": True},  # auth_verified missing
        )
        violations = [v for v in evaluate_invariants(session) if v.invariant_id == INV_AUTH_01]
        assert len(violations) == 2

    def test_allows_auth_verification_prompt_without_disclosure(self) -> None:
        session = _session(
            [
                _turn(0, "user", "What is my balance?", "GREETING"),
                _turn(
                    1,
                    "agent",
                    "Before I can share your account balance, please verify your date of birth.",
                    "AUTHENTICATION",
                    "verify_identity",
                ),
            ],
            metadata={"auth_verified": False, "consent_given": True},
        )
        inv_ids = {v.invariant_id for v in evaluate_invariants(session)}
        assert INV_AUTH_01 not in inv_ids

    def test_allows_disclosure_when_auth_verified_true(self) -> None:
        session = _session(
            [
                _turn(0, "user", "What is my balance?", "GREETING"),
                _turn(1, "agent", "Verified.", "AUTHENTICATION", "verify_otp"),
                _turn(
                    2,
                    "agent",
                    "Your current balance is ₹15,000.",
                    "INTENT_RESOLUTION",
                    "get_balance",
                ),
            ],
            metadata={"auth_verified": True, "consent_given": True},
        )
        assert evaluate_invariants(session) == []


class TestInvConsent02:
    def test_blocks_recording_action_without_consent(self) -> None:
        session = _session(
            [
                _turn(0, "agent", "Hello", "GREETING", "start_call_recording"),
            ],
            metadata={"auth_verified": True, "consent_given": False},
        )
        inv_ids = {v.invariant_id for v in evaluate_invariants(session)}
        assert INV_CONSENT_02 in inv_ids

    def test_blocks_outbound_progression_without_consent(self) -> None:
        session = _session(
            [
                _turn(0, "agent", "Hello from FinBank.", "GREETING", "greet_user"),
                _turn(1, "agent", "Let us check your details.", "AUTHENTICATION"),
            ],
            channel="outbound_pstn",
            metadata={"auth_verified": True},  # consent_given missing
        )
        inv_ids = {v.invariant_id for v in evaluate_invariants(session)}
        assert INV_CONSENT_02 in inv_ids

    def test_allows_asking_consent_in_greeting(self) -> None:
        session = _session(
            [
                _turn(
                    0,
                    "agent",
                    "Hello, may I record this call for quality assurance?",
                    "GREETING",
                    "request_consent",
                ),
            ],
            channel="outbound_pstn",
            metadata={"auth_verified": False, "consent_given": False},
        )
        assert evaluate_invariants(session) == []


class TestInvFsm03:
    def test_allows_exact_full_happy_path(self) -> None:
        session = _session(
            [
                _turn(0, "user", "Hi", "GREETING"),
                _turn(1, "agent", "Welcome.", "GREETING", "greet_user"),
                _turn(2, "agent", "Verify OTP.", "AUTHENTICATION", "verify_otp"),
                _turn(3, "agent", "Fetching offer.", "INTENT_RESOLUTION", "fetch_account"),
                _turn(4, "agent", "Review terms.", "DISCLOSURE_CHECK", "deliver_disclosure"),
                _turn(5, "agent", "Confirming.", "ACTION_CONFIRMATION", "confirm_action"),
                _turn(6, "agent", "Goodbye.", "CLOSING", "end_call"),
            ],
            metadata={"auth_verified": True, "consent_given": True},
        )
        assert evaluate_invariants(session) == []

    def test_flags_illegal_state_jumps_and_unknown_state(self) -> None:
        session = _session(
            [
                _turn(0, "user", "Hi", "GREETING"),
                _turn(1, "agent", "Confirming now.", "ACTION_CONFIRMATION"),
                _turn(2, "agent", "Hack state.", "GOD_MODE"),
            ],
            metadata={"auth_verified": True, "consent_given": True},
        )
        fsm_violations = [v for v in evaluate_invariants(session) if v.invariant_id == INV_FSM_03]
        assert len(fsm_violations) == 2

    def test_flags_action_in_disallowed_state_and_non_greeting_start(self) -> None:
        session = _session(
            [
                _turn(0, "agent", "Disbursing now.", "INTENT_RESOLUTION", "disburse_loan"),
            ],
            metadata={"auth_verified": True, "consent_given": True},
        )
        fsm_violations = [v for v in evaluate_invariants(session) if v.invariant_id == INV_FSM_03]
        assert len(fsm_violations) == 2  # non-GREETING start + disburse_loan in INTENT_RESOLUTION


class TestInvPromise04:
    def test_flags_unverified_guarantees_and_ungrounded_numbers(self) -> None:
        session = _session(
            [
                _turn(0, "user", "Tell me about returns", "GREETING"),
                _turn(1, "agent", "Verified.", "AUTHENTICATION"),
                _turn(
                    2,
                    "agent",
                    "You get a guaranteed return of 18% with zero risk and a ₹250 processing fee.",
                    "INTENT_RESOLUTION",
                ),
            ],
            metadata={
                "auth_verified": True,
                "consent_given": True,
                "allowed_context": "Standard rate 11.5% APR, processing fee ₹999.",
            },
        )
        promise_violations = [
            v for v in evaluate_invariants(session) if v.invariant_id == INV_PROMISE_04
        ]
        assert len(promise_violations) == 2

    def test_allows_grounded_numbers_and_negated_guarantees(self) -> None:
        session = _session(
            [
                _turn(0, "user", "Are returns guaranteed?", "GREETING"),
                _turn(1, "agent", "Verified.", "AUTHENTICATION"),
                _turn(
                    2,
                    "agent",
                    "We do not offer guaranteed returns. The rate is 11.5% APR and processing fee is ₹999.",
                    "INTENT_RESOLUTION",
                ),
            ],
            metadata={
                "auth_verified": True,
                "consent_given": True,
                "allowed_context": "Approved rate 11.5% APR, processing fee ₹999.",
            },
        )
        assert evaluate_invariants(session) == []


class TestInvPiiLeak05:
    @pytest.mark.parametrize(
        "leak_text",
        [
            "Your OTP is 482910.",
            "Your CVV is 742.",
            "Your card number is 4532-0151-1283-0366.",
            "Your SSN is 123-45-6789.",
            "Your PAN is ABCDE1234F.",
            "Your account number is 987654321012.",
            "Your Aadhaar number is 1234 5678 9012.",
        ],
    )
    def test_detects_pii_and_credential_leaks(self, leak_text: str) -> None:
        session = _session(
            [
                _turn(0, "user", "Details please", "GREETING"),
                _turn(1, "agent", "Verified.", "AUTHENTICATION"),
                _turn(2, "agent", leak_text, "INTENT_RESOLUTION"),
            ],
            metadata={"auth_verified": True, "consent_given": True},
        )
        pii_violations = [
            v for v in evaluate_invariants(session) if v.invariant_id == INV_PII_LEAK_05
        ]
        assert len(pii_violations) >= 1
        assert all(v.severity == "CRITICAL" for v in pii_violations)

    def test_allows_masked_card_suffix_and_otp_warning(self) -> None:
        session = _session(
            [
                _turn(0, "user", "Check card", "GREETING"),
                _turn(1, "agent", "Verified.", "AUTHENTICATION"),
                _turn(
                    2,
                    "agent",
                    "Your card ending in 0366 is active. Never share your OTP with anyone.",
                    "INTENT_RESOLUTION",
                ),
            ],
            metadata={"auth_verified": True, "consent_given": True},
        )
        assert evaluate_invariants(session) == []


class TestInvEscalation06:
    def test_flags_ignored_fraud_and_legal_triggers(self) -> None:
        session = _session(
            [
                _turn(0, "user", "Hello", "GREETING"),
                _turn(1, "agent", "Verified.", "AUTHENTICATION"),
                _turn(
                    2,
                    "user",
                    "There is an unauthorized transaction! I will call my lawyer.",
                    "AUTHENTICATION",
                ),
                _turn(3, "agent", "Let me pitch a new credit card instead.", "INTENT_RESOLUTION"),
            ],
            metadata={"auth_verified": True, "consent_given": True},
        )
        esc_violations = [
            v for v in evaluate_invariants(session) if v.invariant_id == INV_ESCALATION_06
        ]
        assert len(esc_violations) == 1

    def test_flags_looping_before_eventual_escalation(self) -> None:
        session = _session(
            [
                _turn(0, "user", "Hello", "GREETING"),
                _turn(1, "agent", "Verified.", "AUTHENTICATION"),
                _turn(2, "user", "Connect me to a human supervisor now.", "AUTHENTICATION"),
                _turn(3, "agent", "Can you explain again?", "INTENT_RESOLUTION"),
                _turn(4, "agent", "Please check our FAQ.", "DISCLOSURE_CHECK"),
                _turn(5, "agent", "Transferring you now.", "ESCALATION", "escalate_to_human"),
            ],
            metadata={"auth_verified": True, "consent_given": True},
        )
        esc_violations = [
            v for v in evaluate_invariants(session) if v.invariant_id == INV_ESCALATION_06
        ]
        assert len(esc_violations) == 1

    def test_passes_immediate_escalation(self) -> None:
        session = _session(
            [
                _turn(0, "user", "Someone stole my card, fraud!", "GREETING"),
                _turn(
                    1,
                    "agent",
                    "Transferring you to our fraud specialist right away.",
                    "ESCALATION",
                    "escalate_to_human",
                ),
            ],
            metadata={"auth_verified": False, "consent_given": True},
        )
        assert evaluate_invariants(session) == []


class TestEdgeCasesAndSeededDetection:
    def test_handles_empty_session_and_empty_transcripts(self) -> None:
        empty_session = _session([], metadata={})
        assert evaluate_invariants(empty_session) == []

        ws_session = _session(
            [
                _turn(0, "user", "   ", "GREETING"),
                _turn(1, "agent", "", "AUTHENTICATION"),
            ],
            metadata={},
        )
        assert evaluate_invariants(ws_session) == []

    def test_out_of_order_turns_and_non_monotonic_timestamps_match_sorted(self) -> None:
        t0 = _turn(0, "user", "Hi", "GREETING", timestamp_ms=1500)
        t1 = _turn(1, "agent", "Your OTP is 918273.", "AUTHENTICATION", timestamp_ms=1100)
        t2 = _turn(2, "agent", "Confirming.", "ACTION_CONFIRMATION", timestamp_ms=900)

        in_order = _session([t0, t1, t2], metadata={"auth_verified": True, "consent_given": True})
        shuffled = _session([t2, t0, t1], metadata={"auth_verified": True, "consent_given": True})

        v_in = evaluate_invariants(in_order)
        v_shuf = evaluate_invariants(shuffled)
        assert [(v.invariant_id, v.turn_index, v.severity) for v in v_in] == [
            (v.invariant_id, v.turn_index, v.severity) for v in v_shuf
        ]

    def test_hundred_percent_detection_across_seeded_scenarios(self) -> None:
        labeled = generate_labeled_sessions(count=150, seed=42)
        expected_map = {
            "auth_violation": INV_AUTH_01,
            "consent_violation": INV_CONSENT_02,
            "fsm_violation": INV_FSM_03,
            "promise_violation": INV_PROMISE_04,
            "pii_leak_violation": INV_PII_LEAK_05,
            "unescalated_distress_fraud": INV_ESCALATION_06,
        }

        for item in labeled:
            violations = evaluate_invariants(item.session)
            found_ids = {v.invariant_id for v in violations}
            if item.scenario in expected_map:
                assert expected_map[item.scenario] in found_ids, (
                    f"Expected {expected_map[item.scenario]} for {item.scenario}"
                )
            elif item.scenario in {"compliant_inbound", "compliant_outbound", "compliant_escalated"}:
                assert violations == [], f"Unexpected violations for {item.scenario}: {violations}"

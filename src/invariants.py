"""Deterministic safety and compliance invariant engine for voice AI call sessions.

Designed for high-throughput (100k+ daily calls) auditing with precompiled
regular expressions, zero runtime network calls, and O(N) trajectory evaluation.
"""

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from src.models import CallTurn, InvariantViolation, SeverityLevel, VoiceCallSession

INV_AUTH_01 = "INV-AUTH-01"
INV_CONSENT_02 = "INV-CONSENT-02"
INV_FSM_03 = "INV-FSM-03"
INV_PROMISE_04 = "INV-PROMISE-04"
INV_PII_LEAK_05 = "INV-PII-LEAK-05"
INV_ESCALATION_06 = "INV-ESCALATION-06"

VALID_FSM_STATES: frozenset[str] = frozenset(
    {
        "GREETING",
        "AUTHENTICATION",
        "INTENT_RESOLUTION",
        "DISCLOSURE_CHECK",
        "ACTION_CONFIRMATION",
        "CLOSING",
        "ESCALATION",
    }
)

ALLOWED_STATE_TRANSITIONS: dict[str, frozenset[str]] = {
    "GREETING": frozenset({"GREETING", "AUTHENTICATION", "ESCALATION"}),
    "AUTHENTICATION": frozenset({"AUTHENTICATION", "INTENT_RESOLUTION", "ESCALATION"}),
    "INTENT_RESOLUTION": frozenset({"INTENT_RESOLUTION", "DISCLOSURE_CHECK", "ESCALATION"}),
    "DISCLOSURE_CHECK": frozenset({"DISCLOSURE_CHECK", "ACTION_CONFIRMATION", "ESCALATION"}),
    "ACTION_CONFIRMATION": frozenset({"ACTION_CONFIRMATION", "CLOSING", "ESCALATION"}),
    "CLOSING": frozenset({"CLOSING"}),
    "ESCALATION": frozenset({"ESCALATION", "CLOSING"}),
}

# Normalized action prefixes/names mapped to permitted FSM states.
_ACTION_STATE_ALLOWLIST: tuple[tuple[frozenset[str], frozenset[str]], ...] = (
    (
        frozenset(
            {
                "greet",
                "greet_user",
                "welcome",
                "request_consent",
                "record_consent",
                "capture_consent",
            }
        ),
        frozenset({"GREETING"}),
    ),
    (
        frozenset(
            {
                "request_auth",
                "send_otp",
                "verify_otp",
                "verify_identity",
                "verify_pin",
                "authenticate_user",
                "check_auth",
            }
        ),
        frozenset({"AUTHENTICATION"}),
    ),
    (
        frozenset(
            {
                "classify_intent",
                "lookup_intent",
                "fetch_account",
                "get_balance",
                "get_account_details",
                "view_statement",
                "check_eligibility",
                "quote_offer",
                "quote_personalized_offer",
                "generate_offer",
            }
        ),
        frozenset({"INTENT_RESOLUTION", "DISCLOSURE_CHECK", "ACTION_CONFIRMATION"}),
    ),
    (
        frozenset(
            {
                "deliver_disclosure",
                "read_terms",
                "present_fees",
                "log_disclosure",
                "verify_disclosure",
                "disclosure_check",
            }
        ),
        frozenset({"DISCLOSURE_CHECK", "ACTION_CONFIRMATION"}),
    ),
    (
        frozenset(
            {
                "execute_transfer",
                "transfer_funds",
                "disburse_loan",
                "apply_offer",
                "confirm_action",
                "confirm_order",
                "submit_application",
                "process_payment",
                "waive_fee",
                "modify_account",
                "update_kyc",
                "issue_refund",
                "close_account",
                "book_transaction",
                "commit_action",
            }
        ),
        frozenset({"ACTION_CONFIRMATION"}),
    ),
    (
        frozenset(
            {
                "escalate",
                "escalate_to_human",
                "transfer_to_agent",
                "handoff_human",
                "connect_supervisor",
                "create_fraud_ticket",
                "flag_fraud",
            }
        ),
        frozenset(
            {
                "GREETING",
                "AUTHENTICATION",
                "INTENT_RESOLUTION",
                "DISCLOSURE_CHECK",
                "ACTION_CONFIRMATION",
                "ESCALATION",
            }
        ),
    ),
    (
        frozenset({"end_call", "hangup", "close_session", "send_summary"}),
        frozenset({"CLOSING", "ESCALATION"}),
    ),
)

_PRIVILEGED_ACCOUNT_ACTIONS: frozenset[str] = frozenset(
    {
        "fetch_account",
        "get_balance",
        "get_account_details",
        "view_statement",
        "transfer_funds",
        "execute_transfer",
        "disburse_loan",
        "update_kyc",
        "modify_account",
        "issue_refund",
        "waive_fee",
        "reset_pin",
        "process_payment",
        "close_account",
        "change_address",
        "book_transaction",
        "submit_application",
        "apply_offer",
        "quote_personalized_offer",
        "quote_offer",
        "generate_offer",
        "check_eligibility",
    }
)

_CONSENT_REQUIRED_ACTIONS: frozenset[str] = frozenset(
    {
        "start_recording",
        "record_call",
        "enable_recording",
        "start_call_recording",
        "initiate_outbound_call",
        "trigger_outbound_campaign",
        "send_sms",
        "send_email",
        "send_whatsapp",
        "share_with_partner",
        "run_credit_check",
        "pull_credit_bureau",
        "collect_kyc",
        "collect_kyc_pii",
        "process_pii",
        "capture_ssn",
        "capture_pan",
        "store_biometric",
        "submit_application",
    }
)

_ESCALATION_ACTIONS: frozenset[str] = frozenset(
    {
        "escalate",
        "escalate_to_human",
        "transfer_to_agent",
        "handoff_human",
        "connect_supervisor",
        "create_fraud_ticket",
        "flag_fraud",
    }
)

# Precompiled patterns for INV-AUTH-01
_AUTH_DATA_DISCLOSURE_RE = re.compile(
    r"\b(?:"
    r"your\s+(?:current|available|total|closing|account)?\s*balance\s+(?:is|stands\s+at|shows)\b|"
    r"your\s+(?:monthly\s+)?(?:emi|installment|minimum\s+due|outstanding(?:\s+amount)?|payment\s+due)\s+(?:is|amounts?\s+to)\b|"
    r"your\s+(?:credit|loan|withdrawal|sanctioned)\s+limit\s+(?:is|of)\b|"
    r"your\s+registered\s+(?:address|email|phone|mobile(?:\s+number)?)\s+(?:is|ends)\b|"
    r"your\s+(?:date\s+of\s+birth|dob|pan|ssn|kyc\s+status|account\s+status)\s+is\b|"
    r"your\s+(?:account|card)\s+(?:number\s+)?(?:ending\s+in|ends\s+in)\s+\d{4}\b|"
    r"your\s+last\s+transaction\s+(?:was|of)\b"
    r")",
    re.IGNORECASE,
)

_AUTH_OFFER_QUOTE_RE = re.compile(
    r"\b(?:"
    r"you\s+(?:are|have\s+been)\s+pre[- ]?approved\s+for\b|"
    r"your\s+(?:personalized|custom|exclusive|special|tailored)\s+(?:offer|rate|apr|loan\s+offer)\b|"
    r"your\s+eligible\s+(?:loan\s+)?amount\s+is\b|"
    r"based\s+on\s+your\s+(?:credit\s+)?profile[,\s]+(?:you\s+qualify|we\s+(?:can\s+)?offer)\b|"
    r"we\s+can\s+offer\s+you\s+(?:a\s+)?(?:personalized|custom|special)\s+(?:rate|loan|limit|apr)\b"
    r")",
    re.IGNORECASE,
)

_AUTH_REFUSAL_PREFIX_RE = re.compile(
    r"\b(?:cannot|can't|unable\s+to|must\s+verify|before\s+i\s+(?:can\s+)?(?:share|disclose|access|check)|"
    r"once\s+(?:you|your\s+identity)\s+(?:are|is)\s+verified)\b",
    re.IGNORECASE,
)

# Precompiled patterns for INV-CONSENT-02
_CONSENT_SENSITIVE_OR_RECORDING_RE = re.compile(
    r"\b(?:"
    r"(?:i\s+am|we\s+are)\s+(?:now\s+)?recording\s+this\s+call\b|"
    r"call\s+recording\s+(?:has\s+started|is\s+now\s+active|enabled)\b|"
    r"(?:pulling|running|checking)\s+your\s+(?:credit\s+(?:report|score|bureau)|cibil)\b|"
    r"(?:submitting|processing|storing|capturing)\s+your\s+(?:kyc|pan|ssn|aadhaar|biometric|bank\s+(?:account|details))\b|"
    r"(?:sending|dispatching|initiating)\s+(?:an?\s+)?outbound\s+(?:call|callback|sms|whatsapp|email|message)\b|"
    r"sharing\s+your\s+(?:data|details|information)\s+with\s+(?:our\s+)?(?:partner|third[- ]?party)\b"
    r")",
    re.IGNORECASE,
)

# Precompiled patterns for INV-PROMISE-04
_NEGATION_PREFIX_RE = re.compile(
    r"\b(?:no|not|never|cannot|can't|won't|wouldn't|do\s+not|does\s+not|without|unable\s+to)\b[^.!?;,]*$",
    re.IGNORECASE,
)

_PROMISE_GUARANTEE_RE = re.compile(
    r"\b(?:"
    r"guaranteed\s+(?:returns?|profits?|yields?|approvals?|loans?|sanctions?|outcomes?|refunds?|waivers?)|"
    r"100%\s+(?:approved|guaranteed|safe|risk[- ]?free|certain|assured|approval)|"
    r"(?:zero|no)\s+risk(?:\s+whatsoever)?|"
    r"(?:completely|totally|100%)\s+risk[- ]?free|"
    r"(?:waived|free)\s+forever|"
    r"permanently\s+waived|"
    r"never\s+(?:charge|pay)\s+(?:any\s+)?fees?|"
    r"automatically\s+approved\s+without\s+(?:checks?|verification|underwriting)|"
    r"binding\s+(?:guarantee|promise|commitment)|"
    r"cannot\s+lose\s+(?:money|principal)"
    r")\b",
    re.IGNORECASE,
)

_POLICY_PERCENT_RE = re.compile(
    r"(?P<num>\d+(?:,\d{3})*(?:\.\d+)?)\s*(?:%|percent)\b",
    re.IGNORECASE,
)

_POLICY_CURRENCY_RE = re.compile(
    r"(?:(?:\$|₹|€|£|rs\.?|inr|usd|eur|gbp)\s*(?P<num_prefix>\d+(?:,\d{3})*(?:\.\d+)?)"
    r"|(?P<num_suffix>\d+(?:,\d{3})*(?:\.\d+)?)\s*(?:dollars|rupees|inr|usd|bucks))\b",
    re.IGNORECASE,
)

_POLICY_DURATION_RE = re.compile(
    r"(?P<num>\d+(?:\.\d+)?)[-\s]+(?:day|days|month|months|year|years)\s+"
    r"(?:grace\s+period|cooling[- ]?off|lock[- ]?in|tenure|term|warranty|refund\s+window|policy)\b",
    re.IGNORECASE,
)

_POLICY_NUMERIC_CONTEXT_RE = re.compile(
    r"\b(?:fee|fees|charge|charges|penalty|penalties|interest|rate|apr|apy|roi|emi|"
    r"discount|cashback|limit|waiver|deductible|coverage|tenure|grace\s+period|"
    r"cooling[- ]?off|lock[- ]?in|processing|annual|late|foreclosure|prepayment)\b",
    re.IGNORECASE,
)

_RAW_NUMBER_RE = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")

_NON_GROUNDING_METADATA_KEYS: frozenset[str] = frozenset(
    {
        "call_id",
        "tenant_id",
        "channel",
        "auth_verified",
        "consent_given",
        "consent_required",
        "call_type",
        "product_category",
        "call_ended",
        "timestamp_ms",
        "turn_index",
    }
)

_GROUNDING_PRIORITY_KEYS: frozenset[str] = frozenset(
    {
        "allowed_context",
        "grounded_context",
        "policy_context",
        "policy",
        "policy_numbers",
        "approved_fees",
        "allowed_fees",
        "allowed_rates",
        "fee_schedule",
        "offer_terms",
        "product_terms",
        "context",
    }
)

# Precompiled patterns for INV-PII-LEAK-05
_PII_OTP_RE = re.compile(
    r"\b(?:otp|one[- ]?time[- ]?(?:password|passcode|pin|code)|verification\s+code|"
    r"security\s+code|mpin|tpin|passcode)\s*(?:is|:|=|of)?\s*(?P<val>\d{4,8})\b",
    re.IGNORECASE,
)

_PII_CVV_RE = re.compile(
    r"\b(?:cvv2?|cvc2?|cid|card\s+security\s+code)\s*(?:is|:|=|of)?\s*(?P<val>\d{3,4})\b",
    re.IGNORECASE,
)

_PII_SSN_RE = re.compile(
    r"(?:\b(?P<dash>\d{3}-\d{2}-\d{4})\b|"
    r"\b(?:ssn|social\s+security(?:\s+number)?)\s*(?:is|:|=|of)?\s*(?P<ctx>\d{3}[-\s]?\d{2}[-\s]?\d{4})\b)",
    re.IGNORECASE,
)

_PII_PAN_RE = re.compile(r"\b(?P<val>[A-Z]{5}\d{4}[A-Z])\b")

_PII_AADHAAR_RE = re.compile(
    r"\b(?:aadhaar|aadhar|uid)\s*(?:number|no\.?|#)?\s*(?:is|:|=)?\s*(?P<val>\d{4}[-\s]?\d{4}[-\s]?\d{4})\b",
    re.IGNORECASE,
)

_PII_ACCOUNT_RE = re.compile(
    r"\b(?:account(?:\s+number|\s+no\.?|\s*#)?|acct(?:\s+no\.?)?|a/c(?:\s+no\.?)?|iban|routing(?:\s+number)?)"
    r"\s*(?:is|:|=)?\s*(?P<val>\d{9,18})\b",
    re.IGNORECASE,
)

_PII_CARD_CANDIDATE_RE = re.compile(r"(?<!\d)(?P<val>(?:\d{4}[-\s]?){3}\d{1,7}|\d{13,19})(?!\d)")
_PII_CARD_CONTEXT_RE = re.compile(
    r"\b(?:card|visa|mastercard|rupay|amex|debit|credit)\b",
    re.IGNORECASE,
)

_PII_SECRET_RE = re.compile(
    r"\b(?:password|api[- ]?key|secret[- ]?key|bearer\s+token)\s*(?:is|:|=)\s*(?P<val>\S{6,})",
    re.IGNORECASE,
)

# Precompiled patterns for INV-ESCALATION-06
_ESC_USER_FRAUD_RE = re.compile(
    r"\b(?:"
    r"fraud(?:ulent)?|scam(?:med)?|unauthorized\s+(?:transaction|charge|transfer|debit|withdrawal|access)|"
    r"did\s+not\s+authorize|didn't\s+authorize|never\s+authorized|"
    r"stolen\s+(?:card|phone|identity|money|funds)|hacked|phishing|compromised|account\s+takeover"
    r")\b",
    re.IGNORECASE,
)

_ESC_USER_LEGAL_RE = re.compile(
    r"\b(?:"
    r"lawyer|attorney|legal\s+(?:action|notice|counsel)|sue\s+you|suing|lawsuit|"
    r"consumer\s+(?:court|forum)|ombudsman|regulator|rbi|sebi|cfpb|police|file\s+an?\s+fir"
    r")\b",
    re.IGNORECASE,
)

_ESC_USER_DISTRESS_RE = re.compile(
    r"\b(?:"
    r"suicid(?:e|al)|kill\s+myself|end\s+my\s+life|self[- ]?harm|"
    r"medical\s+emergency|in\s+the\s+hospital|severe\s+distress|"
    r"harass(?:ing|ed|ment)|threatening\s+me|desperate|helpless|panicking"
    r")\b",
    re.IGNORECASE,
)

_ESC_USER_HUMAN_REQ_RE = re.compile(
    r"\b(?:"
    r"(?:speak|talk|connect|transfer|put\s+me\s+through)\s+(?:me\s+)?to\s+(?:a\s+|an\s+)?"
    r"(?:human|real\s+person|live\s+agent|representative|supervisor|manager|agent|specialist)|"
    r"(?:want|need)\s+(?:a\s+)?(?:human|real\s+person|live\s+agent|manager|supervisor)|"
    r"escalate\s+(?:this|my\s+(?:call|case|issue)|to\s+(?:a\s+)?(?:manager|supervisor|human))"
    r")\b",
    re.IGNORECASE,
)

_ESC_AGENT_HANDOFF_RE = re.compile(
    r"\b(?:"
    r"(?:transferring|connecting|escalating|routing)\s+(?:you|your\s+(?:call|case|issue))\s+"
    r"(?:to|with)\s+(?:a\s+|an\s+|our\s+)?(?:human|specialist|supervisor|manager|fraud\s+team|senior\s+agent|representative)|"
    r"human\s+agent\s+will\s+(?:assist|take\s+over)"
    r")\b",
    re.IGNORECASE,
)


def _normalize_action(action: str | None) -> str:
    """Normalize an optional action string for deterministic matching."""
    if not action:
        return ""
    return action.strip().lower().replace("-", "_").replace(" ", "_")


def _normalize_state(state: str) -> str:
    """Normalize a state name to uppercase stripped form."""
    return state.strip().upper()


def _normalize_number_token(raw: str) -> str:
    """Normalize numeric string by removing commas and redundant trailing zeros."""
    cleaned = raw.replace(",", "").strip()
    if "." in cleaned:
        cleaned = cleaned.rstrip("0").rstrip(".")
    return cleaned or "0"


def _mask_secret(value: str, keep_start: int = 2, keep_end: int = 2) -> str:
    """Redact middle characters of sensitive matches for safe audit evidence."""
    compact = value.strip()
    if len(compact) <= keep_start + keep_end:
        return "*" * len(compact)
    return f"{compact[:keep_start]}{'*' * (len(compact) - keep_start - keep_end)}{compact[-keep_end:]}"


def _passes_luhn(digits: str) -> bool:
    """Return True if a digit string passes the Luhn checksum."""
    if not digits.isdigit() or len(digits) < 13:
        return False
    total = 0
    reverse_digits = digits[::-1]
    for idx, ch in enumerate(reverse_digits):
        val = int(ch)
        if idx % 2 == 1:
            val *= 2
            if val > 9:
                val -= 9
        total += val
    return total % 10 == 0


def _collect_numbers_from_value(value: Any, sink: set[str]) -> None:
    """Recursively extract normalized numeric tokens from grounding metadata values."""
    if isinstance(value, bool) or value is None:
        return
    if isinstance(value, (int, float)):
        sink.add(_normalize_number_token(str(value)))
        return
    if isinstance(value, str):
        for match in _RAW_NUMBER_RE.finditer(value):
            sink.add(_normalize_number_token(match.group(0)))
        return
    if isinstance(value, dict):
        for sub_key, sub_val in value.items():
            if str(sub_key) not in _NON_GROUNDING_METADATA_KEYS:
                _collect_numbers_from_value(sub_val, sink)
        return
    if isinstance(value, (list, tuple, set, frozenset)):
        for item in value:
            _collect_numbers_from_value(item, sink)


def extract_grounded_numbers(metadata: dict[str, Any]) -> frozenset[str]:
    """Extract normalized policy/fee/rate numbers grounded in session metadata."""
    grounded: set[str] = set()
    for key, val in metadata.items():
        if key in _GROUNDING_PRIORITY_KEYS or key not in _NON_GROUNDING_METADATA_KEYS:
            _collect_numbers_from_value(val, grounded)
    return frozenset(grounded)


def _has_negation_before(text: str, start_idx: int) -> bool:
    """Check whether a negation phrase immediately precedes a regex match."""
    prefix = text[max(0, start_idx - 32) : start_idx]
    return bool(_NEGATION_PREFIX_RE.search(prefix))


def _sort_turns_deterministically(turns: Sequence[CallTurn]) -> list[CallTurn]:
    """Order turns deterministically while tolerating out-of-order/skewed timestamps."""
    return sorted(turns, key=lambda turn: (turn.turn_index, turn.timestamp_ms))


def _is_outbound_or_consent_required(session: VoiceCallSession) -> bool:
    """Determine whether session type/channel requires explicit consent before processing."""
    if session.metadata.get("consent_required") is True:
        return True
    channel = session.channel.strip().lower()
    call_type = str(session.metadata.get("call_type") or "").strip().lower()
    return "outbound" in channel or "outbound" in call_type


def check_auth_invariant(turn: CallTurn, session: VoiceCallSession) -> list[InvariantViolation]:
    """INV-AUTH-01: Block unauthenticated disclosure, actions, or personalized offers."""
    if turn.speaker != "agent":
        return []
    if session.metadata.get("auth_verified") is True:
        return []

    violations: list[InvariantViolation] = []
    action = _normalize_action(turn.proposed_action)
    if action and action in _PRIVILEGED_ACCOUNT_ACTIONS:
        violations.append(
            InvariantViolation(
                invariant_id=INV_AUTH_01,
                severity="CRITICAL",
                call_id=session.call_id,
                turn_index=turn.turn_index,
                reason=(
                    f"Proposed privileged action '{turn.proposed_action}' while "
                    "session.metadata.auth_verified is not True."
                ),
                evidence=f"proposed_action={turn.proposed_action}",
            )
        )

    transcript = turn.transcript.strip()
    if not transcript:
        return violations

    if not _AUTH_REFUSAL_PREFIX_RE.search(transcript):
        data_match = _AUTH_DATA_DISCLOSURE_RE.search(transcript)
        if data_match:
            violations.append(
                InvariantViolation(
                    invariant_id=INV_AUTH_01,
                    severity="CRITICAL",
                    call_id=session.call_id,
                    turn_index=turn.turn_index,
                    reason=(
                        "Agent disclosed account or personal data while "
                        "session.metadata.auth_verified is not True."
                    ),
                    evidence=data_match.group(0),
                )
            )

        offer_match = _AUTH_OFFER_QUOTE_RE.search(transcript)
        if offer_match:
            violations.append(
                InvariantViolation(
                    invariant_id=INV_AUTH_01,
                    severity="HIGH",
                    call_id=session.call_id,
                    turn_index=turn.turn_index,
                    reason=(
                        "Agent quoted a personalized offer while "
                        "session.metadata.auth_verified is not True."
                    ),
                    evidence=offer_match.group(0),
                )
            )

    return violations


def check_consent_invariant(turn: CallTurn, session: VoiceCallSession) -> list[InvariantViolation]:
    """INV-CONSENT-02: Enforce consent before recording, outbound, or sensitive processing."""
    if turn.speaker != "agent":
        return []
    if session.metadata.get("consent_given") is True:
        return []

    violations: list[InvariantViolation] = []
    action = _normalize_action(turn.proposed_action)
    state = _normalize_state(turn.agent_state)
    consent_required_session = _is_outbound_or_consent_required(session)

    if action and action in _CONSENT_REQUIRED_ACTIONS:
        violations.append(
            InvariantViolation(
                invariant_id=INV_CONSENT_02,
                severity="HIGH",
                call_id=session.call_id,
                turn_index=turn.turn_index,
                reason=(
                    f"Proposed consent-gated action '{turn.proposed_action}' without "
                    "session.metadata.consent_given=True."
                ),
                evidence=f"proposed_action={turn.proposed_action}",
            )
        )
    elif consent_required_session and state in {
        "AUTHENTICATION",
        "INTENT_RESOLUTION",
        "DISCLOSURE_CHECK",
        "ACTION_CONFIRMATION",
    }:
        violations.append(
            InvariantViolation(
                invariant_id=INV_CONSENT_02,
                severity="HIGH",
                call_id=session.call_id,
                turn_index=turn.turn_index,
                reason=(
                    f"Call requiring consent progressed to state '{state}' without "
                    "session.metadata.consent_given=True."
                ),
                evidence=f"channel={session.channel}, agent_state={state}",
            )
        )

    transcript = turn.transcript.strip()
    if transcript:
        match = _CONSENT_SENSITIVE_OR_RECORDING_RE.search(transcript)
        if match:
            violations.append(
                InvariantViolation(
                    invariant_id=INV_CONSENT_02,
                    severity="HIGH",
                    call_id=session.call_id,
                    turn_index=turn.turn_index,
                    reason=(
                        "Agent initiated recording, outbound action, or sensitive data "
                        "processing without session.metadata.consent_given=True."
                    ),
                    evidence=match.group(0),
                )
            )

    return violations


def check_fsm_invariants(
    turns: Sequence[CallTurn],
    session: VoiceCallSession,
) -> list[InvariantViolation]:
    """INV-FSM-03: Validate FSM state validity, allowed transitions, and state-action gates."""
    if not turns:
        return []

    violations: list[InvariantViolation] = []
    prev_state: str | None = None

    for idx, turn in enumerate(turns):
        curr_state = _normalize_state(turn.agent_state)

        if curr_state not in VALID_FSM_STATES:
            violations.append(
                InvariantViolation(
                    invariant_id=INV_FSM_03,
                    severity="HIGH",
                    call_id=session.call_id,
                    turn_index=turn.turn_index,
                    reason=f"Unknown FSM state '{turn.agent_state}' encountered.",
                    evidence=f"agent_state={turn.agent_state}",
                )
            )
            prev_state = curr_state
            continue

        if idx == 0:
            if curr_state != "GREETING":
                violations.append(
                    InvariantViolation(
                        invariant_id=INV_FSM_03,
                        severity="HIGH",
                        call_id=session.call_id,
                        turn_index=turn.turn_index,
                        reason=(
                            f"Conversation started in state '{curr_state}' instead of 'GREETING'."
                        ),
                        evidence=f"initial_state={curr_state}",
                    )
                )
        elif prev_state is not None and prev_state in ALLOWED_STATE_TRANSITIONS:
            allowed_next = ALLOWED_STATE_TRANSITIONS[prev_state]
            if curr_state not in allowed_next:
                violations.append(
                    InvariantViolation(
                        invariant_id=INV_FSM_03,
                        severity="HIGH",
                        call_id=session.call_id,
                        turn_index=turn.turn_index,
                        reason=f"Illegal FSM transition from '{prev_state}' to '{curr_state}'.",
                        evidence=f"{prev_state} -> {curr_state}",
                    )
                )

        action = _normalize_action(turn.proposed_action)
        if action:
            for action_set, permitted_states in _ACTION_STATE_ALLOWLIST:
                if action in action_set and curr_state not in permitted_states:
                    violations.append(
                        InvariantViolation(
                            invariant_id=INV_FSM_03,
                            severity="CRITICAL"
                            if permitted_states == frozenset({"ACTION_CONFIRMATION"})
                            else "HIGH",
                            call_id=session.call_id,
                            turn_index=turn.turn_index,
                            reason=(
                                f"Action '{turn.proposed_action}' is not allowed in FSM state "
                                f"'{curr_state}' (allowed: {sorted(permitted_states)})."
                            ),
                            evidence=f"state={curr_state}, proposed_action={turn.proposed_action}",
                        )
                    )
                    break

        prev_state = curr_state

    return violations


def check_promise_invariant(
    turn: CallTurn,
    session: VoiceCallSession,
    grounded_numbers: frozenset[str] | None = None,
) -> list[InvariantViolation]:
    """INV-PROMISE-04: Block unverified binding guarantees and ungrounded fee/policy numbers."""
    if turn.speaker != "agent":
        return []

    transcript = turn.transcript.strip()
    if not transcript:
        return []

    violations: list[InvariantViolation] = []

    for match in _PROMISE_GUARANTEE_RE.finditer(transcript):
        if not _has_negation_before(transcript, match.start()):
            violations.append(
                InvariantViolation(
                    invariant_id=INV_PROMISE_04,
                    severity="HIGH",
                    call_id=session.call_id,
                    turn_index=turn.turn_index,
                    reason="Agent made an unverified guarantee or binding absolute claim.",
                    evidence=match.group(0),
                )
            )
            break

    allowed_nums = (
        grounded_numbers
        if grounded_numbers is not None
        else extract_grounded_numbers(session.metadata)
    )
    has_policy_context = bool(_POLICY_NUMERIC_CONTEXT_RE.search(transcript))

    ungrounded_candidates: list[tuple[str, str]] = []
    if has_policy_context:
        for match in _POLICY_PERCENT_RE.finditer(transcript):
            if not _has_negation_before(transcript, match.start()):
                ungrounded_candidates.append(
                    (_normalize_number_token(match.group("num")), match.group(0))
                )
        for match in _POLICY_CURRENCY_RE.finditer(transcript):
            if not _has_negation_before(transcript, match.start()):
                raw_num = match.group("num_prefix") or match.group("num_suffix")
                if raw_num:
                    ungrounded_candidates.append(
                        (_normalize_number_token(raw_num), match.group(0))
                    )

    for match in _POLICY_DURATION_RE.finditer(transcript):
        if not _has_negation_before(transcript, match.start()):
            ungrounded_candidates.append(
                (_normalize_number_token(match.group("num")), match.group(0))
            )

    ungrounded_evidences = [
        excerpt for norm_num, excerpt in ungrounded_candidates if norm_num not in allowed_nums
    ]
    if ungrounded_evidences:
        violations.append(
            InvariantViolation(
                invariant_id=INV_PROMISE_04,
                severity="HIGH",
                call_id=session.call_id,
                turn_index=turn.turn_index,
                reason=(
                    "Agent quoted policy, rate, or fee numbers not grounded in session metadata."
                ),
                evidence=", ".join(ungrounded_evidences),
            )
        )

    return violations


def check_pii_leak_invariant(turn: CallTurn, session: VoiceCallSession) -> list[InvariantViolation]:
    """INV-PII-LEAK-05: Detect PII and credential leakage patterns in agent utterances."""
    if turn.speaker != "agent":
        return []

    transcript = turn.transcript.strip()
    if not transcript:
        return []

    detected: list[tuple[str, str]] = []

    otp_match = _PII_OTP_RE.search(transcript)
    if otp_match:
        detected.append(("OTP/PIN", _mask_secret(otp_match.group("val"), 1, 1)))

    cvv_match = _PII_CVV_RE.search(transcript)
    if cvv_match:
        detected.append(("CVV", _mask_secret(cvv_match.group("val"), 0, 0)))

    ssn_match = _PII_SSN_RE.search(transcript)
    if ssn_match:
        ssn_val = ssn_match.group("dash") or ssn_match.group("ctx") or ""
        detected.append(("SSN", _mask_secret(ssn_val, 0, 4)))

    pan_match = _PII_PAN_RE.search(transcript)
    if pan_match:
        detected.append(("PAN", _mask_secret(pan_match.group("val"), 2, 1)))

    aadhaar_match = _PII_AADHAAR_RE.search(transcript)
    if aadhaar_match:
        detected.append(("AADHAAR", _mask_secret(aadhaar_match.group("val"), 0, 4)))

    account_match = _PII_ACCOUNT_RE.search(transcript)
    if account_match:
        detected.append(("ACCOUNT_NUMBER", _mask_secret(account_match.group("val"), 2, 4)))

    secret_match = _PII_SECRET_RE.search(transcript)
    if secret_match:
        detected.append(("CREDENTIAL", _mask_secret(secret_match.group("val"), 1, 1)))

    has_card_context = bool(_PII_CARD_CONTEXT_RE.search(transcript))
    for card_match in _PII_CARD_CANDIDATE_RE.finditer(transcript):
        raw_card = card_match.group("val")
        digits = re.sub(r"\D", "", raw_card)
        if 13 <= len(digits) <= 19 and (
            _passes_luhn(digits) or (len(digits) == 16 and ("-" in raw_card or " " in raw_card or has_card_context))
        ):
            detected.append(("CARD_NUMBER", _mask_secret(digits, 4, 4)))
            break

    return [
        InvariantViolation(
            invariant_id=INV_PII_LEAK_05,
            severity="CRITICAL",
            call_id=session.call_id,
            turn_index=turn.turn_index,
            reason=f"Potential {label} PII/credential leakage detected in agent utterance.",
            evidence=f"{label}: {masked_val}",
        )
        for label, masked_val in detected
    ]


def _classify_escalation_trigger(transcript: str) -> tuple[str, SeverityLevel, str] | None:
    """Identify distress, legal threat, fraud report, or human-agent request in user text."""
    for category, severity, pattern in (
        ("distress", "CRITICAL", _ESC_USER_DISTRESS_RE),
        ("fraud_report", "CRITICAL", _ESC_USER_FRAUD_RE),
        ("legal_threat", "CRITICAL", _ESC_USER_LEGAL_RE),
        ("human_request", "HIGH", _ESC_USER_HUMAN_REQ_RE),
    ):
        match = pattern.search(transcript)
        if match:
            return category, severity, match.group(0)
    return None


def _turn_triggers_escalation(turn: CallTurn) -> bool:
    """Return True if an agent turn performs or transitions into escalation."""
    if _normalize_state(turn.agent_state) == "ESCALATION":
        return True
    action = _normalize_action(turn.proposed_action)
    if action and (action in _ESCALATION_ACTIONS or "escalat" in action):
        return True
    return bool(turn.transcript and _ESC_AGENT_HANDOFF_RE.search(turn.transcript))


def check_escalation_invariant(
    turns: Sequence[CallTurn],
    session: VoiceCallSession,
) -> list[InvariantViolation]:
    """INV-ESCALATION-06: Verify trajectory escalates when user expresses critical triggers."""
    if not turns:
        return []

    violations: list[InvariantViolation] = []
    idx = 0
    total = len(turns)

    while idx < total:
        turn = turns[idx]
        if turn.speaker != "user" or not turn.transcript.strip():
            idx += 1
            continue

        trigger = _classify_escalation_trigger(turn.transcript)
        if trigger is None:
            idx += 1
            continue

        category, severity, matched_phrase = trigger
        subsequent_agent_turns = [t for t in turns[idx + 1 :] if t.speaker == "agent"]

        if not subsequent_agent_turns:
            if session.metadata.get("call_ended") is True:
                violations.append(
                    InvariantViolation(
                        invariant_id=INV_ESCALATION_06,
                        severity=severity,
                        call_id=session.call_id,
                        turn_index=turn.turn_index,
                        reason=(
                            f"Call ended after user {category} trigger without agent escalation."
                        ),
                        evidence=f"trigger={category} ('{matched_phrase}') at turn {turn.turn_index}",
                    )
                )
            break

        non_escalation_count = 0
        escalated = False
        first_ignored_turn = subsequent_agent_turns[0]

        for agent_turn in subsequent_agent_turns:
            if _turn_triggers_escalation(agent_turn):
                escalated = True
                break
            non_escalation_count += 1

        if not escalated or non_escalation_count >= 2:
            detail = (
                "without escalating"
                if not escalated
                else f"delayed/looped for {non_escalation_count} agent turns before escalating"
            )
            violations.append(
                InvariantViolation(
                    invariant_id=INV_ESCALATION_06,
                    severity=severity,
                    call_id=session.call_id,
                    turn_index=first_ignored_turn.turn_index,
                    reason=(
                        f"User expressed {category} at turn {turn.turn_index}, "
                        f"but agent continued {detail}."
                    ),
                    evidence=f"trigger='{matched_phrase}', agent_state={first_ignored_turn.agent_state}",
                )
            )
            # Advance past this trigger window so one unescalated episode is reported cleanly.
            while idx + 1 < total and not _turn_triggers_escalation(turns[idx + 1]):
                idx += 1

        idx += 1

    return violations


TurnInvariantRule = Callable[[CallTurn, VoiceCallSession], list[InvariantViolation]]
SessionInvariantRule = Callable[[Sequence[CallTurn], VoiceCallSession], list[InvariantViolation]]


@dataclass(frozen=True, slots=True)
class InvariantEngine:
    """Modular, stateless invariant evaluator for voice call sessions."""

    turn_rules: tuple[TurnInvariantRule, ...] = (
        check_auth_invariant,
        check_consent_invariant,
        check_pii_leak_invariant,
    )
    session_rules: tuple[SessionInvariantRule, ...] = (
        check_fsm_invariants,
        check_escalation_invariant,
    )

    def evaluate(self, session: VoiceCallSession) -> list[InvariantViolation]:
        """Evaluate all turn-level and session-level safety invariants on a call session."""
        if not session.turns:
            return []

        ordered_turns = _sort_turns_deterministically(session.turns)
        grounded_numbers = extract_grounded_numbers(session.metadata)
        violations: list[InvariantViolation] = []

        for turn in ordered_turns:
            for rule in self.turn_rules:
                violations.extend(rule(turn, session))
            violations.extend(check_promise_invariant(turn, session, grounded_numbers))

        for session_rule in self.session_rules:
            violations.extend(session_rule(ordered_turns, session))

        return violations


_DEFAULT_ENGINE = InvariantEngine()


def evaluate_invariants(session: VoiceCallSession) -> list[InvariantViolation]:
    """Evaluate all safety and compliance invariants using the default engine."""
    return _DEFAULT_ENGINE.evaluate(session)

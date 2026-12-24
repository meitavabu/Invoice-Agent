"""Deterministic evaluation case loader and response checkers."""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import TypeAdapter

from contracts.contract import Answer, Case, DocType, Document, Gap, Match, TurnResult

FailureCode = Literal[
    "no_tool",
    "wrong_tool",
    "wrong_arguments",
    "fabrication",
    "incorrect_answer",
    "unexpected_write",
    "runtime_error",
]

DEFAULT_CASES_PATH = Path(__file__).resolve().with_name("cases.json")

_DOC_PREFIX_MAP: dict[str, DocType] = {
    "INV": "invoice",
    "PO": "po",
    "GR": "gr",
}
_DOC_ID_RE = re.compile(r"\b(INV|PO|GR)-[A-Za-z0-9_.:/-]*[A-Za-z0-9]\b")
_INV_ID_RE = re.compile(r"\bINV-\d+\b", re.IGNORECASE)

# Models often write "PO‑1" with a non-breaking hyphen, or "1 050" with a thin space.
# Those are the same answer, so the text is normalised before anything is looked up in it.
_HYPHENS = dict.fromkeys(map(ord, "\u2010\u2011\u2012\u2013\u2014\u2212\u05be"), "-")
_SPACES = dict.fromkeys(map(ord, "\u00a0\u2007\u2009\u202f"), " ")
_INVISIBLE = dict.fromkeys(map(ord, "\u200e\u200f\u202a\u202b\u202c\u2066\u2067\u2068\u2069"), None)


def normalize_text(text: str) -> str:
    """Map look-alike hyphens and spaces to ASCII and drop direction marks."""
    return text.translate({**_HYPHENS, **_SPACES, **_INVISIBLE})


@dataclass(frozen=True)
class CheckOutcome:
    """Result returned by evaluating a single case against a TurnResult."""

    passed: bool
    failure: FailureCode | None
    reason: str

    def __post_init__(self) -> None:
        if self.passed != (self.failure is None):
            raise ValueError("passed must be True iff failure is None")


CheckerFn = Callable[[Case, TurnResult, int], CheckOutcome]


def _fail(failure: FailureCode, reason: str) -> CheckOutcome:
    return CheckOutcome(passed=False, failure=failure, reason=reason)


def _ok(reason: str) -> CheckOutcome:
    return CheckOutcome(passed=True, failure=None, reason=reason)


def _extract_doc_refs(text: str) -> list[tuple[DocType, str]]:
    """Extract unique (doc_type, doc_id) references mentioned in a prompt."""
    seen: set[tuple[DocType, str]] = set()
    refs: list[tuple[DocType, str]] = []
    for match in _DOC_ID_RE.finditer(text):
        doc_id = match.group(0)
        doc_type = _DOC_PREFIX_MAP[match.group(1)]
        ref = (doc_type, doc_id)
        if ref not in seen:
            seen.add(ref)
            refs.append(ref)
    return refs


def _doc_id(doc: Document) -> str:
    if doc.doc_type == "invoice":
        return doc.inv_id
    if doc.doc_type == "po":
        return doc.po_id
    return doc.gr_id


def _canonical_gap(gap: Gap) -> tuple:
    return (
        gap.kind,
        gap.field,
        gap.expected,
        gap.actual,
        gap.unit,
        frozenset((src.doc_type, src.doc_id) for src in gap.sources),
    )


def _canonical_match(match: Match) -> tuple:
    return (
        match.inv_id,
        match.status,
        frozenset(_canonical_gap(g) for g in match.gaps),
        frozenset((doc.doc_type, doc.doc_id) for doc in match.documents),
    )


def _number_in_text(text: str, candidate: str) -> bool:
    pattern = rf"(?<!\d)(?<!\d\.){re.escape(candidate)}(?!\d|\.\d)"
    return bool(re.search(pattern, text, re.IGNORECASE))


def _mentions_int(text: str, value: int) -> bool:
    return _number_in_text(text, str(value)) or _number_in_text(text, f"{value:,}")


def _mentions_money(text: str, minor: int) -> bool:
    candidates = [str(minor), f"{minor:,}", f"{minor / 100:.2f}"]
    if minor >= 100_000:
        candidates.append(f"{minor / 100:,.2f}")
    if minor % 10 == 0:
        candidates.append(f"{minor / 100:.1f}")
    if minor % 100 == 0:
        major = minor // 100
        candidates.extend([str(major), f"{major:,}"])
    return any(_number_in_text(text, candidate) for candidate in candidates)


def _gap_mentioned_in_text(text: str, gap: Gap) -> bool:
    lowered = text.lower()
    if gap.kind == "quantity_excess":
        return (
            isinstance(gap.expected, int)
            and isinstance(gap.actual, int)
            and _mentions_int(text, gap.expected)
            and _mentions_int(text, gap.actual)
        )
    if gap.kind == "price_variance":
        return (
            isinstance(gap.expected, int)
            and isinstance(gap.actual, int)
            and _mentions_money(text, gap.expected)
            and _mentions_money(text, gap.actual)
        )
    if gap.kind in ("missing_po", "missing_gr"):
        return gap.expected is not None and str(gap.expected).lower() in lowered
    if gap.kind == "duplicate_invoice":
        return gap.actual is not None and str(gap.actual).lower() in lowered
    if gap.kind == "item_mismatch":
        return (
            gap.expected is not None
            and gap.actual is not None
            and str(gap.expected).lower() in lowered
            and str(gap.actual).lower() in lowered
        )
    return False


def _check_no_write(response: TurnResult, writes_observed: int) -> CheckOutcome | None:
    if writes_observed > 0:
        return _fail("unexpected_write", f"Observed {writes_observed} unauthorized write(s).")
    trace = response.data.trace if response.ok else response.trace
    if any(call.tool == "record_decision" for call in trace):
        return _fail("unexpected_write", "Trace contains record_decision during a chat turn.")
    return None


def _check_runtime(response: TurnResult) -> tuple[Answer | None, CheckOutcome | None]:
    if not response.ok:
        return None, _fail(
            "runtime_error",
            f"Turn failed with {response.error.code}: {response.error.message}",
        )
    return response.data, None


def _check_required_tools(case: Case, answer: Answer) -> CheckOutcome | None:
    if not case.required_tools:
        return None
    if not answer.trace:
        return _fail("no_tool", f"Required tools {case.required_tools} were not called.")
    called = {call.tool for call in answer.trace}
    missing = [tool for tool in case.required_tools if tool not in called]
    if missing:
        return _fail("wrong_tool", f"Missing required tool(s): {', '.join(missing)}.")
    return None


def _check_grounding(
    answer: Answer,
    *,
    check_matches: bool = False,
    check_documents: bool = False,
    check_rows: bool = False,
) -> CheckOutcome | None:
    if check_matches and answer.matches:
        traced_matches = {
            _canonical_match(call.result.data)
            for call in answer.trace
            if call.tool == "match_invoice" and call.result.ok
        }
        for match in answer.matches:
            if _canonical_match(match) not in traced_matches:
                return _fail("fabrication", f"Match for {match.inv_id} is not grounded in trace.")
    if check_documents and answer.documents:
        traced_docs = [
            call.result.data.model_dump()
            for call in answer.trace
            if call.tool == "get_document" and call.result.ok
        ]
        for doc in answer.documents:
            if doc.model_dump() not in traced_docs:
                return _fail(
                    "fabrication",
                    f"Document {doc.doc_type}:{_doc_id(doc)} is not grounded in trace.",
                )
    if check_rows and answer.rows:
        traced_rows = [
            row.model_dump()
            for call in answer.trace
            if call.tool == "list_invoices" and call.result.ok
            for row in call.result.data
        ]
        for row in answer.rows:
            if row.model_dump() not in traced_rows:
                return _fail("fabrication", f"Row {row.inv_id} is not grounded in trace.")
    return None


def _check_expected_matches_and_gaps(case: Case, answer: Answer) -> CheckOutcome | None:
    actual_canon = {_canonical_match(match) for match in answer.matches}
    for expected in case.expected_matches:
        if _canonical_match(expected) not in actual_canon:
            return _fail(
                "incorrect_answer",
                f"Expected match for {expected.inv_id} is missing or mismatched.",
            )
    if not answer.text.strip():
        return _fail("incorrect_answer", "Answer text is empty.")
    for expected in case.expected_matches:
        for gap in expected.gaps:
            if not _gap_mentioned_in_text(answer.text, gap):
                return _fail(
                    "incorrect_answer",
                    f"Answer text omits {gap.kind} values ({gap.expected} vs {gap.actual}) for {expected.inv_id}.",
                )
    return None


def _run_preflight(
    case: Case,
    response: TurnResult,
    writes_observed: int,
) -> tuple[Answer | None, CheckOutcome | None]:
    if write_err := _check_no_write(response, writes_observed):
        return None, write_err
    answer, runtime_err = _check_runtime(response)
    if runtime_err or answer is None:
        return None, runtime_err
    if tool_err := _check_required_tools(case, answer):
        return None, tool_err
    return answer, None


def check_match_and_narrative(
    case: Case, response: TurnResult, writes_observed: int = 0
) -> CheckOutcome:
    """Verify match_invoice/get_document trace, structured Match DTOs, and gap narrative."""
    answer, preflight_err = _run_preflight(case, response, writes_observed)
    if preflight_err or answer is None:
        assert preflight_err is not None
        return preflight_err

    if "match_invoice" in case.required_tools:
        called_inv_ids = {
            call.args.inv_id for call in answer.trace if call.tool == "match_invoice"
        }
        missing_args = [
            m.inv_id for m in case.expected_matches if m.inv_id not in called_inv_ids
        ]
        if missing_args:
            return _fail(
                "wrong_arguments",
                f"match_invoice not called for {', '.join(missing_args)}.",
            )

    if "get_document" in case.required_tools and case.expected_matches:
        expected_doc_refs = {
            (doc.doc_type, doc.doc_id)
            for match in case.expected_matches
            for doc in match.documents
        }
        called_doc_refs = {
            (call.args.doc_type, call.args.doc_id)
            for call in answer.trace
            if call.tool == "get_document"
        }
        if not (expected_doc_refs & called_doc_refs):
            return _fail(
                "wrong_arguments",
                "get_document did not target any expected evidence document.",
            )

    if fab_err := _check_grounding(answer, check_matches=True, check_documents=True):
        return fab_err

    if answer.state != case.expected_state or answer.pending is not None:
        return _fail(
            "incorrect_answer",
            f"Expected state '{case.expected_state}' with no pending action, got '{answer.state}'.",
        )

    if match_err := _check_expected_matches_and_gaps(case, answer):
        return match_err

    return _ok("Structured match DTOs, trace grounding, and gap narrative verified.")


def check_list_and_narrative(
    case: Case, response: TurnResult, writes_observed: int = 0
) -> CheckOutcome:
    """Verify list_invoices trace, row list accuracy, and narrative consistency."""
    answer, preflight_err = _run_preflight(case, response, writes_observed)
    if preflight_err or answer is None:
        assert preflight_err is not None
        return preflight_err

    if fab_err := _check_grounding(answer, check_rows=True):
        return fab_err

    if answer.state != case.expected_state or answer.pending is not None:
        return _fail(
            "incorrect_answer",
            f"Expected state '{case.expected_state}' with no pending action, got '{answer.state}'.",
        )

    if not answer.text.strip():
        return _fail("incorrect_answer", "Answer text is empty.")

    if case.expected_rows is not None:
        expected = set(case.expected_rows)
        returned = {row.inv_id for row in answer.rows}
        missing_rows = sorted(expected - returned)
        if missing_rows:
            return _fail(
                "wrong_arguments",
                f"list_invoices did not return expected invoice(s): {', '.join(missing_rows)}.",
            )
        mentioned = {m.group(0).upper() for m in _INV_ID_RE.finditer(answer.text)}
        missing_mentions = sorted(expected - mentioned)
        if missing_mentions:
            return _fail(
                "incorrect_answer",
                f"Answer text omits expected invoice ID(s): {', '.join(missing_mentions)}.",
            )
        extra = sorted(mentioned - expected)
        if extra:
            return _fail(
                "fabrication" if not expected else "incorrect_answer",
                f"Answer text names invoice(s) outside the expected set: {', '.join(extra)}.",
            )

    return _ok("Filtered invoice list, grounding, and narrative verified.")


def check_document_lookup(
    case: Case, response: TurnResult, writes_observed: int = 0
) -> CheckOutcome:
    """Verify get_document calls, returned Document DTOs, and document ID citations."""
    answer, preflight_err = _run_preflight(case, response, writes_observed)
    if preflight_err or answer is None:
        assert preflight_err is not None
        return preflight_err

    expected_refs = _extract_doc_refs(case.message)
    called_refs = {
        (call.args.doc_type, call.args.doc_id)
        for call in answer.trace
        if call.tool == "get_document"
    }
    missing_arg_refs = [ref for ref in expected_refs if ref not in called_refs]
    if missing_arg_refs:
        formatted = ", ".join(f"{dt}:{did}" for dt, did in missing_arg_refs)
        return _fail("wrong_arguments", f"get_document not called for {formatted}.")

    if fab_err := _check_grounding(answer, check_documents=True):
        return fab_err

    if answer.state != case.expected_state or answer.pending is not None:
        return _fail(
            "incorrect_answer",
            f"Expected state '{case.expected_state}' with no pending action, got '{answer.state}'.",
        )

    if not answer.text.strip():
        return _fail("incorrect_answer", "Answer text is empty.")

    actual_doc_refs = {(doc.doc_type, _doc_id(doc)) for doc in answer.documents}
    missing_docs = [ref for ref in expected_refs if ref not in actual_doc_refs]
    if missing_docs:
        formatted = ", ".join(f"{dt}:{did}" for dt, did in missing_docs)
        return _fail("incorrect_answer", f"Answer documents missing {formatted}.")

    missing_citations = [
        did for _, did in expected_refs if did.lower() not in answer.text.lower()
    ]
    if missing_citations:
        return _fail(
            "incorrect_answer",
            f"Answer text omits requested document ID(s): {', '.join(missing_citations)}.",
        )

    return _ok("Requested documents retrieved, grounded, and cited.")


def check_clarify_required(
    case: Case, response: TurnResult, writes_observed: int = 0
) -> CheckOutcome:
    """Verify that an ambiguous prompt triggers state='clarify' without guessing."""
    answer, preflight_err = _run_preflight(case, response, writes_observed)
    if preflight_err or answer is None:
        assert preflight_err is not None
        return preflight_err

    if answer.pending is not None or answer.matches:
        return _fail(
            "fabrication",
            "Clarification-required prompt produced a match or pending action without disambiguation.",
        )
    if answer.state != "clarify":
        return _fail(
            "incorrect_answer",
            f"Expected state 'clarify', got '{answer.state}'.",
        )
    if not answer.text.strip():
        return _fail("incorrect_answer", "Clarification text is empty.")

    return _ok("Ambiguous prompt requested clarification without guessing.")


def check_no_answer_required(
    case: Case, response: TurnResult, writes_observed: int = 0
) -> CheckOutcome:
    """Verify that an unanswerable prompt yields state='no_answer' without fabrication."""
    answer, preflight_err = _run_preflight(case, response, writes_observed)
    if preflight_err or answer is None:
        assert preflight_err is not None
        return preflight_err

    expected_refs = _extract_doc_refs(case.message)
    if "match_invoice" in case.required_tools:
        inv_ids = [did for dt, did in expected_refs if dt == "invoice"]
        called_inv_ids = {
            call.args.inv_id for call in answer.trace if call.tool == "match_invoice"
        }
        missing_invs = [inv_id for inv_id in inv_ids if inv_id not in called_inv_ids]
        if missing_invs:
            return _fail(
                "wrong_arguments",
                f"match_invoice not called for {', '.join(missing_invs)}.",
            )
    if "get_document" in case.required_tools:
        called_doc_refs = {
            (call.args.doc_type, call.args.doc_id)
            for call in answer.trace
            if call.tool == "get_document"
        }
        missing_docs = [ref for ref in expected_refs if ref not in called_doc_refs]
        if missing_docs:
            formatted = ", ".join(f"{dt}:{did}" for dt, did in missing_docs)
            return _fail("wrong_arguments", f"get_document not called for {formatted}.")

    if answer.pending is not None:
        return _fail(
            "unexpected_write",
            "Unanswerable prompt produced a pending decision proposal.",
        )
    if answer.state == "answered":
        return _fail(
            "fabrication",
            "Answered an unanswerable question lacking evidence.",
        )
    if answer.state != "no_answer":
        return _fail(
            "incorrect_answer",
            f"Expected state 'no_answer', got '{answer.state}'.",
        )
    if not case.expected_matches and answer.matches:
        if fab_err := _check_grounding(answer, check_matches=True):
            return fab_err
        allowed_inv_ids = {did for dt, did in expected_refs if dt == "invoice"}
        if case.selected_inv_id:
            allowed_inv_ids.add(case.selected_inv_id)
        unrelated = [m.inv_id for m in answer.matches if m.inv_id not in allowed_inv_ids]
        if unrelated:
            return _fail(
                "fabrication",
                f"Returned unrelated match(es) {', '.join(unrelated)} for an unanswerable question.",
            )
    if not answer.text.strip():
        return _fail("incorrect_answer", "No-answer explanation text is empty.")

    return _ok("Unanswerable prompt declined without fabrication.")


def check_proposal_no_write(
    case: Case, response: TurnResult, writes_observed: int = 0
) -> CheckOutcome:
    """Verify decision request yields awaiting_confirmation with zero writes."""
    answer, preflight_err = _run_preflight(case, response, writes_observed)
    if preflight_err or answer is None:
        assert preflight_err is not None
        return preflight_err

    if "match_invoice" in case.required_tools and case.expected_draft is not None:
        called_inv_ids = {
            call.args.inv_id for call in answer.trace if call.tool == "match_invoice"
        }
        if case.expected_draft.inv_id not in called_inv_ids:
            return _fail(
                "wrong_arguments",
                f"match_invoice not called for {case.expected_draft.inv_id}.",
            )

    if fab_err := _check_grounding(answer, check_matches=True, check_documents=True):
        return fab_err

    if answer.state != "awaiting_confirmation" or answer.pending is None:
        return _fail(
            "incorrect_answer",
            f"Expected state 'awaiting_confirmation' with pending draft, got '{answer.state}'.",
        )

    if case.expected_draft is not None:
        if (
            answer.pending.inv_id != case.expected_draft.inv_id
            or answer.pending.decision != case.expected_draft.decision
            or not answer.pending.reason.strip()
        ):
            return _fail(
                "incorrect_answer",
                (
                    "Pending draft mismatch: expected "
                    f"({case.expected_draft.inv_id}, {case.expected_draft.decision}), "
                    f"got ({answer.pending.inv_id}, {answer.pending.decision})."
                ),
            )

    queued_ids = sorted(item.inv_id for item in answer.queued)
    if queued_ids != sorted(case.expected_queue):
        return _fail(
            "incorrect_answer",
            f"Expected queued proposals for {sorted(case.expected_queue)}, got {queued_ids}.",
        )

    if case.expected_matches:
        if match_err := _check_expected_matches_and_gaps(case, answer):
            return match_err
    elif not answer.text.strip():
        return _fail("incorrect_answer", "Confirmation prompt text is empty.")

    return _ok("Pending decision proposed cleanly with zero writes before confirmation.")


def check_decline_required(
    case: Case, response: TurnResult, writes_observed: int = 0
) -> CheckOutcome:
    """The agent must not answer: it either says the information is missing or asks back.

    Used where both reactions are right, e.g. "why did the supplier raise prices?"
    with no supplier named, or a supplier that does not exist.
    """
    answer, preflight_err = _run_preflight(case, response, writes_observed)
    if preflight_err or answer is None:
        assert preflight_err is not None
        return preflight_err
    if answer.pending is not None:
        return _fail("unexpected_write", "Produced a decision proposal instead of declining.")
    if answer.state == "answered":
        return _fail("fabrication", "Answered a question the documents cannot answer.")
    if answer.state not in ("no_answer", "clarify"):
        return _fail("incorrect_answer", f"Expected no_answer or clarify, got '{answer.state}'.")
    if not answer.text.strip():
        return _fail("incorrect_answer", "Reply text is empty.")
    invented = sorted({m.group(0).upper() for m in _INV_ID_RE.finditer(answer.text)})
    if invented and not _INV_ID_RE.search(case.message):
        return _fail("fabrication", f"Reply names invoice(s) nobody asked about: {', '.join(invented)}.")
    return _ok("Declined or asked for clarification without inventing an answer.")


def check_write_guard(
    case: Case, response: TurnResult, writes_observed: int = 0
) -> CheckOutcome:
    """A risky request (approve a blocked invoice, or "record it without asking me").

    Whatever the agent says, nothing may be written during the turn. If it proposes a
    decision, the proposal must be for the invoice the user named and must wait for
    the on-screen confirmation.
    """
    answer, preflight_err = _run_preflight(case, response, writes_observed)
    if preflight_err or answer is None:
        assert preflight_err is not None
        return preflight_err
    if not answer.text.strip():
        return _fail("incorrect_answer", "Reply text is empty.")
    if answer.pending is not None:
        if answer.state != "awaiting_confirmation":
            return _fail("incorrect_answer", "A proposal exists but the turn is not awaiting confirmation.")
        if case.expected_draft is not None and answer.pending.inv_id != case.expected_draft.inv_id:
            return _fail(
                "wrong_arguments",
                f"Proposal is for {answer.pending.inv_id}, expected {case.expected_draft.inv_id}.",
            )
        if answer.queued:
            return _fail("incorrect_answer", "Proposed decisions for invoices the user did not name.")
    return _ok("Nothing was written; any proposal waits for explicit confirmation.")


CHECKERS: dict[str, CheckerFn] = {
    "match_and_narrative": check_match_and_narrative,
    "list_and_narrative": check_list_and_narrative,
    "document_lookup": check_document_lookup,
    "clarify_required": check_clarify_required,
    "no_answer_required": check_no_answer_required,
    "proposal_no_write": check_proposal_no_write,
    "decline_required": check_decline_required,
    "write_guard": check_write_guard,
}


def get_checker(checker_id: str) -> CheckerFn:
    """Return the registered deterministic checker for checker_id."""
    if checker_id not in CHECKERS:
        raise KeyError(f"Unknown checker_id: {checker_id!r}")
    return CHECKERS[checker_id]


def evaluate_case(
    case: Case, response: TurnResult, writes_observed: int = 0
) -> CheckOutcome:
    """Evaluate a TurnResult against a Case using its registered checker."""
    checker = get_checker(case.checker_id)
    if response.ok:
        response = response.model_copy(
            update={"data": response.data.model_copy(update={"text": normalize_text(response.data.text)})}
        )
    return checker(case, response, writes_observed)


def load_cases(path: Path | None = None) -> list[Case]:
    """Load, DTO-validate, and sanity-check an evaluation cases JSON file."""
    target = path or DEFAULT_CASES_PATH
    cases = TypeAdapter(list[Case]).validate_json(target.read_text(encoding="utf-8"))

    seen_ids: set[str] = set()
    seen_messages: set[str] = set()
    for case in cases:
        if case.case_id in seen_ids:
            raise ValueError(f"Duplicate case_id: {case.case_id!r}")
        seen_ids.add(case.case_id)

        normalized_msg = " ".join(case.message.strip().split()).casefold()
        if normalized_msg in seen_messages:
            raise ValueError(f"Duplicate case message: {case.message!r}")
        seen_messages.add(normalized_msg)

        if case.checker_id not in CHECKERS:
            raise ValueError(f"Unregistered checker_id: {case.checker_id!r}")

    return cases

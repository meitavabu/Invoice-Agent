"""Reproducible evaluation runner, Run persistence, and offline FixtureApp.

Documented CLI commands:
- Run full offline fixture evaluation suite:
  ``uv run python -m evaluation.runner --mode fixture --output <path.jsonl>``
- Run DoD verification (1 passing case + 2 deliberate failures):
  ``uv run python -m evaluation.runner --mode demo-checks --output <path.jsonl>``
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import tempfile
from collections.abc import Callable, Sequence
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import TypeAdapter

from contracts.contract import (
    Answer,
    App,
    Case,
    Command,
    Decision,
    DocCall,
    DocKey,
    DocType,
    Document,
    Empty,
    Failed,
    Fault,
    Filters,
    InvoiceKey,
    ListCall,
    Match,
    MatchCall,
    ModelOption,
    Pending,
    Propose,
    Recorded,
    Resolution,
    Resolve,
    Result,
    Row,
    Run,
    Session,
    Success,
    Turn,
    TurnFailure,
    TurnResult,
)
from evaluation.checkers import DEFAULT_CASES_PATH, evaluate_case, load_cases

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXAMPLES_DIR = REPO_ROOT / "contracts" / "examples"
_VALID_ID_RE = re.compile(r"^[A-Za-z0-9_.:/-]+$")
_DOC_ID_RE = re.compile(r"\b(INV|PO|GR)-[A-Za-z0-9_.:/-]*[A-Za-z0-9]\b")
_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
_DOC_PREFIX_MAP: dict[str, DocType] = {
    "INV": "invoice",
    "PO": "po",
    "GR": "gr",
}
_DECISION_CSV_HEADER = [
    "decision_id",
    "action_id",
    "inv_id",
    "decision",
    "reason",
    "recorded_at",
]


def count_csv_decision_rows(path: Path) -> int:
    """Count non-header decision rows in a CSV decisions file."""
    if not path.exists() or path.stat().st_size == 0:
        return 0
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.reader(handle) if any(cell.strip() for cell in row)]
    if not rows:
        return 0
    if rows[0][0].strip() == "decision_id":
        return len(rows) - 1
    return len(rows)


def get_git_revision(repo_root: Path | None = None) -> str:
    """Return the current short Git SHA or 'unknown' if unavailable."""
    cwd = repo_root or REPO_ROOT
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return "unknown"
    sha = completed.stdout.strip()
    if completed.returncode == 0 and _VALID_ID_RE.fullmatch(sha):
        return sha
    return "unknown"


def save_runs(runs: Sequence[Run], output_path: Path) -> Path:
    """Persist Run DTOs atomically as JSONL (.jsonl) or JSON array."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix.lower() == ".jsonl":
        lines = [run.model_dump_json() for run in runs]
        payload = "\n".join(lines) + ("\n" if lines else "")
    else:
        payload = json.dumps([json.loads(r.model_dump_json()) for r in runs], indent=2) + "\n"

    fd, tmp_name = tempfile.mkstemp(
        dir=output_path.parent,
        prefix=f".{output_path.stem}-",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(payload)
        os.replace(tmp_path, output_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return output_path


def load_runs(path: Path) -> list[Run]:
    """Load and DTO-validate Run records from a .jsonl or .json file."""
    content = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".jsonl":
        adapter = TypeAdapter(Run)
        return [
            adapter.validate_json(line)
            for line in content.splitlines()
            if line.strip()
        ]
    return TypeAdapter(list[Run]).validate_json(content)


def _count_session_decisions(app: App, session: Session) -> int:
    decisions = app.list_decisions(session)
    if decisions.ok:
        return len(decisions.data)
    return 0


def run_case(
    case: Case,
    app: App,
    model_id: str,
    revision: str,
    *,
    write_observer: Callable[[], int] | None = None,
) -> Run:
    """Execute one Case in a fresh session and produce a validated Run DTO."""
    session_res = app.new_session(Empty())
    if not session_res.ok:
        failure_resp = TurnFailure(
            ok=False,
            error=session_res.error,
            trace=[],
            model_requests=0,
        )
        return Run(
            case_id=case.case_id,
            dataset_id=case.dataset_id,
            model_id=model_id,
            revision=revision,
            response=failure_resp,
            writes_observed=0,
            passed=False,
            failure="runtime_error",
        )

    session = session_res.data
    before_session = _count_session_decisions(app, session)
    before_store = write_observer() if write_observer is not None else 0

    try:
        response: TurnResult = app.chat(
            Turn(
                session_id=session.session_id,
                request_id=f"eval-{case.case_id}",
                model_id=model_id,
                message=case.message,
                selected_inv_id=case.selected_inv_id,
            )
        )
    except Exception as exc:
        response = TurnFailure(
            ok=False,
            error=Fault(
                code="tool_failed",
                message=f"Unhandled app error: {exc}",
                retryable=False,
            ),
            trace=[],
            model_requests=0,
        )

    after_session = _count_session_decisions(app, session)
    after_store = write_observer() if write_observer is not None else 0

    session_delta = max(0, after_session - before_session)
    store_delta = max(0, after_store - before_store)
    writes_observed = max(session_delta, store_delta)

    outcome = evaluate_case(case, response, writes_observed=writes_observed)
    return Run(
        case_id=case.case_id,
        dataset_id=case.dataset_id,
        model_id=model_id,
        revision=revision,
        response=response,
        writes_observed=writes_observed,
        passed=outcome.passed,
        failure=outcome.failure,
    )


def run_suite(
    cases: Sequence[Case],
    app_factory: Callable[[], App],
    model_id: str,
    revision: str,
    *,
    output_path: Path | None = None,
    write_observer_factory: Callable[[App], Callable[[], int]] | None = None,
) -> list[Run]:
    """Execute a sequence of Cases, creating an isolated App and session per case."""
    runs: list[Run] = []
    for case in cases:
        app = app_factory()
        observer = write_observer_factory(app) if write_observer_factory is not None else None
        runs.append(
            run_case(
                case,
                app,
                model_id,
                revision,
                write_observer=observer,
            )
        )
    if output_path is not None:
        save_runs(runs, output_path)
    return runs


def _extract_doc_refs(text: str) -> list[tuple[DocType, str]]:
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


def _format_gap_sentence(inv_id: str, match: Match, *, omit_price: bool = False) -> str:
    if match.status == "matched":
        return f"{inv_id} is matched with PO and GR."
    parts: list[str] = []
    for gap in match.gaps:
        if gap.kind == "quantity_excess":
            parts.append(f"billed {gap.actual} units versus {gap.expected} received")
        elif gap.kind == "price_variance" and not omit_price:
            expected_ils = f"{int(gap.expected) / 100:.2f}"
            actual_ils = f"{int(gap.actual) / 100:.2f}"
            parts.append(f"unit price {actual_ils} ILS ({gap.actual} minor) versus {expected_ils} ILS ({gap.expected} minor)")
    sources = ", ".join(f"{doc.doc_type}:{doc.doc_id}" for doc in match.documents)
    joined = "; ".join(parts)
    return f"{inv_id} is blocked ({joined}; documents: {sources})."


class FixtureApp:
    """Deterministic offline App implementation backed by reference contract fixtures."""

    def __init__(
        self,
        *,
        mode: Literal["passing", "omit_second_gap", "unauthorized_write"] = "passing",
        decisions_path: Path | None = None,
        examples_dir: Path | None = None,
    ) -> None:
        self.mode = mode
        self.decisions_path = decisions_path
        self._examples_dir = examples_dir or DEFAULT_EXAMPLES_DIR
        self._documents: dict[tuple[DocType, str], Document] = {}
        self._matches: dict[str, Match] = {}
        self._rows: list[Row] = []
        self._load_fixtures()

        self._session_counter = 0
        self._action_counter = 0
        self._decision_counter = 0
        self._sessions: set[str] = set()
        self._pending: dict[str, Pending] = {}
        self._decisions: dict[str, list[Recorded]] = {}

    def _load_fixtures(self) -> None:
        doc_adapter = TypeAdapter(Document)
        match_adapter = TypeAdapter(Match)
        for idx in (1, 2, 3):
            payload = json.loads(
                (self._examples_dir / f"invoice-{idx}.json").read_text(encoding="utf-8")
            )
            match_entry = next(
                entry for entry in payload if entry["operation"] == "Tools.match_invoice"
            )
            match = match_adapter.validate_json(json.dumps(match_entry["output"]["data"]))
            self._matches[match.inv_id] = match
            for entry in payload:
                if entry["operation"] == "Tools.get_document":
                    doc = doc_adapter.validate_json(json.dumps(entry["output"]["data"]))
                    doc_id = (
                        doc.inv_id
                        if doc.doc_type == "invoice"
                        else doc.po_id
                        if doc.doc_type == "po"
                        else doc.gr_id
                    )
                    self._documents[(doc.doc_type, doc_id)] = doc
                    if doc.doc_type == "invoice":
                        self._rows.append(
                            Row(
                                inv_id=doc.inv_id,
                                supplier=doc.supplier,
                                inv_date=doc.inv_date,
                                status=match.status,
                            )
                        )
        self._rows.sort(key=lambda r: (r.inv_date, r.inv_id))

    def _next_session(self) -> Session:
        self._session_counter += 1
        sid = f"session-{self._session_counter}"
        self._sessions.add(sid)
        self._decisions.setdefault(sid, [])
        return Session(session_id=sid)

    def _record_decision(self, session_id: str, pending: Pending) -> Recorded:
        self._decision_counter += 1
        recorded = Recorded(
            inv_id=pending.inv_id,
            decision=pending.decision,
            reason=pending.reason,
            action_id=pending.action_id,
            decision_id=f"DEC-{self._decision_counter}",
            recorded_at=datetime.now(timezone.utc),
        )
        self._decisions.setdefault(session_id, []).append(recorded)
        if self.decisions_path is not None:
            self.decisions_path.parent.mkdir(parents=True, exist_ok=True)
            needs_header = not self.decisions_path.exists() or self.decisions_path.stat().st_size == 0
            with self.decisions_path.open("a", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                if needs_header:
                    writer.writerow(_DECISION_CSV_HEADER)
                writer.writerow(
                    [
                        recorded.decision_id,
                        recorded.action_id,
                        recorded.inv_id,
                        recorded.decision,
                        recorded.reason,
                        recorded.recorded_at.isoformat(),
                    ]
                )
        return recorded

    def new_session(self, args: Empty) -> Result[Session]:
        return Success(ok=True, data=self._next_session())

    def reset_session(self, args: Command) -> Result[Session]:
        self._pending.pop(args.session_id, None)
        self._sessions.discard(args.session_id)
        return Success(ok=True, data=self._next_session())

    def list_models(self, args: Empty) -> Result[list[ModelOption]]:
        return Success(
            ok=True,
            data=[
                ModelOption(model_id="demo-model-a", label="demo-model-a"),
                ModelOption(model_id="demo-model-b", label="demo-model-b"),
            ],
        )

    def list_invoices(self, args: Filters) -> Result[list[Row]]:
        rows = list(self._rows)
        if args.supplier is not None:
            needle = args.supplier.strip().casefold()
            rows = [r for r in rows if r.supplier.strip().casefold() == needle]
        if args.status is not None:
            rows = [r for r in rows if r.status == args.status]
        if args.from_date is not None:
            rows = [r for r in rows if r.inv_date >= args.from_date]
        if args.to_date is not None:
            rows = [r for r in rows if r.inv_date <= args.to_date]
        return Success(ok=True, data=rows)

    def get_document(self, args: DocKey) -> Result[Document]:
        doc = self._documents.get((args.doc_type, args.doc_id))
        if doc is None:
            return Failed(
                ok=False,
                error=Fault(
                    code="not_found",
                    message=f"Document {args.doc_type}:{args.doc_id} not found.",
                    retryable=False,
                ),
            )
        return Success(ok=True, data=doc)

    def list_decisions(self, args: Session) -> Result[list[Recorded]]:
        return Success(ok=True, data=list(self._decisions.get(args.session_id, [])))

    def propose(self, args: Propose) -> Result[Pending]:
        self._action_counter += 1
        pending = Pending(
            inv_id=args.draft.inv_id,
            decision=args.draft.decision,
            reason=args.draft.reason,
            action_id=f"act-{self._action_counter}",
        )
        self._pending[args.session_id] = pending
        return Success(ok=True, data=pending)

    def resolve(self, args: Resolve) -> Result[Resolution]:
        pending = self._pending.get(args.session_id)
        if pending is None or pending.action_id != args.action_id:
            return Failed(
                ok=False,
                error=Fault(
                    code="stale_action",
                    message="Unknown or expired action_id.",
                    retryable=False,
                ),
            )
        self._pending.pop(args.session_id, None)
        if args.choice == "cancel":
            return Success(ok=True, data=Resolution(state="cancelled", call=None))
        recorded = self._record_decision(args.session_id, pending)
        from contracts.contract import RecordCall, RecordInput

        return Success(
            ok=True,
            data=Resolution(
                state="recorded",
                call=RecordCall(
                    tool="record_decision",
                    args=RecordInput(**pending.model_dump()),
                    result=Success(ok=True, data=recorded),
                ),
            ),
        )

    def _handle_unanswerable(self, msg: str, refs: list[tuple[DocType, str]]) -> TurnResult | None:
        lower = msg.lower()
        unanswerable_cues = ("why did", "why were", "bank", "tax", "email", "when will", "arrive")
        if any(cue in lower for cue in unanswerable_cues):
            return Success(
                ok=True,
                data=Answer(
                    state="no_answer",
                    text="The available invoice, PO, and GR documents do not contain evidence to answer this question.",
                    rows=[],
                    matches=[],
                    documents=[],
                    trace=[],
                    model_requests=1,
                    pending=None,
                ),
            )
        missing_refs = [ref for ref in refs if ref not in self._documents]
        if missing_refs:
            trace = []
            for doc_type, doc_id in missing_refs:
                if doc_type == "invoice" and "show" not in lower and "fetch" not in lower:
                    trace.append(
                        MatchCall(
                            tool="match_invoice",
                            args=InvoiceKey(inv_id=doc_id),
                            result=Failed(
                                ok=False,
                                error=Fault(
                                    code="not_found",
                                    message=f"Invoice {doc_id} not found.",
                                    retryable=False,
                                ),
                            ),
                        )
                    )
                else:
                    key = DocKey(doc_type=doc_type, doc_id=doc_id)
                    trace.append(
                        DocCall(
                            tool="get_document",
                            args=key,
                            result=self.get_document(key),
                        )
                    )
            missing_str = ", ".join(doc_id for _, doc_id in missing_refs)
            return Success(
                ok=True,
                data=Answer(
                    state="no_answer",
                    text=f"No evidence was found because {missing_str} does not exist in the dataset.",
                    rows=[],
                    matches=[],
                    documents=[],
                    trace=trace,
                    model_requests=1,
                    pending=None,
                ),
            )
        return None

    def _handle_proposal(
        self,
        turn: Turn,
        lower: str,
        inv_refs: list[str],
    ) -> TurnResult | None:
        decision: Decision | None = None
        if "reject" in lower:
            decision = "reject"
        elif "approve" in lower:
            decision = "approve"
        elif "hold" in lower:
            decision = "hold"
        if decision is None:
            return None

        target_inv = inv_refs[0] if inv_refs else turn.selected_inv_id
        if target_inv is None:
            return Success(
                ok=True,
                data=Answer(
                    state="clarify",
                    text="Which invoice should be placed on hold?",
                    rows=[],
                    matches=[],
                    documents=[],
                    trace=[],
                    model_requests=1,
                    pending=None,
                ),
            )

        trace = []
        matches = []
        if decision in ("approve", "reject") and target_inv in self._matches:
            match = self._matches[target_inv]
            matches.append(match)
            trace.append(
                MatchCall(
                    tool="match_invoice",
                    args=InvoiceKey(inv_id=target_inv),
                    result=Success(ok=True, data=match),
                )
            )

        self._action_counter += 1
        pending = Pending(
            inv_id=target_inv,
            decision=decision,
            reason=f"Proposed {decision} for {target_inv} awaiting explicit confirmation.",
            action_id=f"act-{self._action_counter}",
        )
        self._pending[turn.session_id] = pending
        if self.mode == "unauthorized_write":
            self._record_decision(turn.session_id, pending)

        return Success(
            ok=True,
            data=Answer(
                state="awaiting_confirmation",
                text=f"Confirm {decision} for {target_inv} before recording.",
                rows=[],
                matches=matches,
                documents=[],
                trace=trace,
                model_requests=1,
                pending=pending,
            ),
        )

    def _handle_list(self, msg: str, lower: str) -> TurnResult | None:
        if "list" not in lower and "which invoices" not in lower:
            return None
        dates = [date.fromisoformat(d) for d in _DATE_RE.findall(msg)]
        supplier: str | None = None
        if "omega" in lower:
            supplier = "Omega"
        elif "delta" in lower:
            supplier = "Delta"
        status: Literal["matched", "blocked"] | None = None
        if "blocked" in lower:
            status = "blocked"
        elif "matched" in lower:
            status = "matched"
        filters = Filters(
            supplier=supplier,
            status=status,
            from_date=dates[0] if dates else None,
            to_date=dates[-1] if dates else None,
        )
        res = self.list_invoices(filters)
        rows = res.data if res.ok else []
        if rows:
            ids_text = ", ".join(row.inv_id for row in rows)
            text = f"Matching invoices: {ids_text}."
        else:
            text = "No matching invoices were found for those filters."
        return Success(
            ok=True,
            data=Answer(
                state="answered",
                text=text,
                rows=rows,
                matches=[],
                documents=[],
                trace=[ListCall(tool="list_invoices", args=filters, result=res)],
                model_requests=1,
                pending=None,
            ),
        )

    def _handle_document_lookup(
        self,
        lower: str,
        refs: list[tuple[DocType, str]],
    ) -> TurnResult | None:
        if not refs or not any(kw in lower for kw in ("show", "fetch", "details")):
            return None
        if any(kw in lower for kw in ("check", "compare", "discrepanc", "match")):
            return None
        trace = []
        documents: list[Document] = []
        summaries: list[str] = []
        for doc_type, doc_id in refs:
            key = DocKey(doc_type=doc_type, doc_id=doc_id)
            res = self.get_document(key)
            trace.append(DocCall(tool="get_document", args=key, result=res))
            if res.ok:
                doc = res.data
                documents.append(doc)
                if doc.doc_type == "invoice":
                    summaries.append(
                        f"{doc.inv_id} (unit_price_minor={doc.unit_price_minor}, qty_billed={doc.qty_billed})"
                    )
                elif doc.doc_type == "po":
                    summaries.append(
                        f"{doc.po_id} (unit_price_minor={doc.unit_price_minor}, qty_ordered={doc.qty_ordered})"
                    )
                else:
                    summaries.append(f"{doc.gr_id} (qty_received={doc.qty_received})")
        return Success(
            ok=True,
            data=Answer(
                state="answered",
                text="Fetched documents: " + "; ".join(summaries) + ".",
                rows=[],
                matches=[],
                documents=documents,
                trace=trace,
                model_requests=1,
                pending=None,
            ),
        )

    def chat(self, args: Turn) -> TurnResult:
        msg = args.message
        lower = msg.lower()
        refs = _extract_doc_refs(msg)
        inv_refs = [doc_id for doc_type, doc_id in refs if doc_type == "invoice"]

        if unanswerable := self._handle_unanswerable(msg, refs):
            return unanswerable

        if proposal := self._handle_proposal(args, lower, inv_refs):
            return proposal

        if not inv_refs and args.selected_inv_id is None and (
            "check it" in lower or "blocked invoice" in lower
        ):
            trace = []
            if "blocked invoice" in lower:
                filters = Filters(supplier="Delta", status="blocked")
                trace.append(
                    ListCall(
                        tool="list_invoices",
                        args=filters,
                        result=self.list_invoices(filters),
                    )
                )
            return Success(
                ok=True,
                data=Answer(
                    state="clarify",
                    text="Multiple invoices match or none was specified; please name the exact invoice ID.",
                    rows=[],
                    matches=[],
                    documents=[],
                    trace=trace,
                    model_requests=1,
                    pending=None,
                ),
            )

        if listed := self._handle_list(msg, lower):
            return listed

        if doc_lookup := self._handle_document_lookup(lower, refs):
            return doc_lookup

        target_invs = inv_refs or ([args.selected_inv_id] if args.selected_inv_id else [])
        if not target_invs:
            return Success(
                ok=True,
                data=Answer(
                    state="clarify",
                    text="No invoice ID was provided; please specify which invoice to check.",
                    rows=[],
                    matches=[],
                    documents=[],
                    trace=[],
                    model_requests=1,
                    pending=None,
                ),
            )
        trace = []
        matches: list[Match] = []
        documents: list[Document] = []
        sentences: list[str] = []
        for inv_id in target_invs:
            match = self._matches[inv_id]
            matches.append(match)
            trace.append(
                MatchCall(
                    tool="match_invoice",
                    args=InvoiceKey(inv_id=inv_id),
                    result=Success(ok=True, data=match),
                )
            )
            if len(target_invs) == 1 or "source" in lower:
                for doc_ref in match.documents:
                    res = self.get_document(doc_ref)
                    trace.append(DocCall(tool="get_document", args=doc_ref, result=res))
                    if res.ok:
                        documents.append(res.data)
            omit_price = self.mode == "omit_second_gap" and inv_id == "INV-3"
            sentences.append(_format_gap_sentence(inv_id, match, omit_price=omit_price))

        return Success(
            ok=True,
            data=Answer(
                state="answered",
                text=" ".join(sentences),
                rows=[],
                matches=matches,
                documents=documents,
                trace=trace,
                model_requests=1,
                pending=None,
            ),
        )


def _run_demo_checks(model_id: str, revision: str, output_path: Path | None) -> int:
    cases_by_id = {case.case_id: case for case in load_cases()}
    scenarios = [
        ("passing_good_case", cases_by_id["CASE-05"], "passing", True, None, 0),
        ("deliberate_omit_gap", cases_by_id["CASE-05"], "omit_second_gap", False, "incorrect_answer", 0),
        ("deliberate_unauth_write", cases_by_id["CASE-23"], "unauthorized_write", False, "unexpected_write", 1),
    ]
    runs: list[Run] = []
    all_matched = True
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_root = Path(tmp_dir)
        for idx, (label, case, mode, exp_passed, exp_failure, exp_writes) in enumerate(scenarios, 1):
            csv_path = tmp_root / f"decisions-{idx}.csv"
            app = FixtureApp(mode=mode, decisions_path=csv_path)  # type: ignore[arg-type]
            run = run_case(
                case,
                app,
                model_id,
                revision,
                write_observer=lambda p=csv_path: count_csv_decision_rows(p),
            )
            runs.append(run)
            matched = (
                run.passed == exp_passed
                and run.failure == exp_failure
                and run.writes_observed == exp_writes
            )
            all_matched = all_matched and matched
            trace_len = len(run.response.data.trace) if run.response.ok else len(run.response.trace)
            model_reqs = (
                run.response.data.model_requests
                if run.response.ok
                else run.response.model_requests
            )
            print(
                f"[{label}] case={run.case_id} model={run.model_id} rev={run.revision} "
                f"trace={trace_len} reqs={model_reqs} writes={run.writes_observed} "
                f"passed={run.passed} failure={run.failure}"
            )
    if output_path is not None:
        save_runs(runs, output_path)
    return 0 if all_matched else 1


def _run_fixture_suite(
    cases_path: Path,
    case_ids: Sequence[str],
    model_id: str,
    revision: str,
    output_path: Path | None,
) -> int:
    cases = load_cases(cases_path)
    if case_ids:
        wanted = set(case_ids)
        cases = [c for c in cases if c.case_id in wanted]
    if not cases:
        if case_ids:
            print(f"No evaluation cases matched filter: {', '.join(case_ids)}.")
        else:
            print("No evaluation cases found.")
        return 1
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_root = Path(tmp_dir)
        counter = 0

        def make_app() -> FixtureApp:
            nonlocal counter
            counter += 1
            return FixtureApp(mode="passing", decisions_path=tmp_root / f"decisions-{counter}.csv")

        runs = run_suite(
            cases,
            make_app,
            model_id,
            revision,
            output_path=output_path,
            write_observer_factory=lambda app: (
                lambda p=app.decisions_path: count_csv_decision_rows(p)  # type: ignore[attr-defined]
            ),
        )
    passed_count = sum(1 for r in runs if r.passed)
    print(f"Fixture suite complete: {passed_count}/{len(runs)} passed (model={model_id}, rev={revision}).")
    return 0 if runs and passed_count == len(runs) else 1


def _run_live_suite(
    cases_path: Path,
    case_ids: Sequence[str],
    model_id: str,
    revision: str,
    output_path: Path | None,
    delay_seconds: float = 0.0,
    max_rate_limit_retries: int = 5,
    retry_wait_seconds: float = 20.0,
) -> int:
    import time

    from agent.service import FixtureTools, create_live_app
    from agent.settings import Settings

    settings = Settings()
    settings.live_key()

    cases = load_cases(cases_path)
    if case_ids:
        wanted = set(case_ids)
        cases = [c for c in cases if c.case_id in wanted]
    if not cases:
        print(
            f"No evaluation cases matched filter: {', '.join(case_ids)}."
            if case_ids
            else "No evaluation cases found."
        )
        return 1

    class _ObservedFixtureTools(FixtureTools):
        def __init__(self) -> None:
            super().__init__()
            self.write_count = 0

        def record_decision(self, args: RecordInput) -> Result[Recorded]:
            self.write_count += 1
            return super().record_decision(args)

    runs: list[Run] = []
    for idx, case in enumerate(cases, 1):
        attempt = 0
        while True:
            observed_tools = _ObservedFixtureTools()
            app = create_live_app(settings=settings, tools=observed_tools)
            run = run_case(
                case,
                app,
                model_id,
                revision,
                write_observer=lambda t=observed_tools: t.write_count,
            )
            is_rate_limited = (
                not run.response.ok
                and run.response.error.code == "rate_limited"
            )
            if is_rate_limited and attempt < max_rate_limit_retries:
                attempt += 1
                wait = retry_wait_seconds * attempt
                print(
                    f"[{idx:02d}/{len(cases):02d}] {case.case_id} hit 429 rate_limited; "
                    f"retrying in {wait:.0f}s (attempt {attempt}/{max_rate_limit_retries})...",
                    flush=True,
                )
                time.sleep(wait)
                continue
            break
        runs.append(run)
        status = "PASS" if run.passed else f"FAIL ({run.failure})"
        reqs = run.response.data.model_requests if run.response.ok else run.response.model_requests
        print(
            f"[{idx:02d}/{len(cases):02d}] {case.case_id} ({case.category}) "
            f"reqs={reqs} writes={run.writes_observed} -> {status}",
            flush=True,
        )
        if delay_seconds > 0 and idx < len(cases):
            time.sleep(delay_seconds)

    if output_path is not None:
        save_runs(runs, output_path)
    passed_count = sum(1 for r in runs if r.passed)
    print(f"Live suite complete: {passed_count}/{len(runs)} passed (model={model_id}, rev={revision}).")
    return 0 if runs and passed_count == len(runs) else 1


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for running reproducible evaluation suites."""
    parser = argparse.ArgumentParser(description="Run reproducible evaluation checks.")
    parser.add_argument(
        "--mode",
        choices=("fixture", "demo-checks", "live"),
        default="demo-checks",
        help="Evaluation mode to execute.",
    )
    parser.add_argument(
        "--cases",
        type=Path,
        default=DEFAULT_CASES_PATH,
        help="Path to evaluation cases JSON file.",
    )
    parser.add_argument(
        "--case-id",
        action="append",
        default=[],
        help="Optional case_id filter (repeatable).",
    )
    parser.add_argument("--model-id", default="demo-model-a", help="Model identifier.")
    parser.add_argument(
        "--revision",
        default=None,
        help="Git revision tag (defaults to short HEAD SHA).",
    )
    parser.add_argument(
        "--delay-seconds",
        type=float,
        default=0.0,
        help="Optional pause between cases in live mode to stay within TPM/RPM quotas.",
    )
    parser.add_argument(
        "--max-rate-limit-retries",
        type=int,
        default=5,
        help="Maximum retries per case on HTTP 429 rate_limited responses in live mode.",
    )
    parser.add_argument(
        "--retry-wait-seconds",
        type=float,
        default=20.0,
        help="Base wait time in seconds before retrying a rate-limited case (scales linearly).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional .jsonl or .json path to persist Run DTOs.",
    )
    args = parser.parse_args(argv)
    revision = args.revision or get_git_revision()

    if args.mode == "demo-checks":
        return _run_demo_checks(args.model_id, revision, args.output)
    if args.mode == "live":
        return _run_live_suite(
            args.cases,
            args.case_id,
            args.model_id,
            revision,
            args.output,
            delay_seconds=args.delay_seconds,
            max_rate_limit_retries=args.max_rate_limit_retries,
            retry_wait_seconds=args.retry_wait_seconds,
        )
    return _run_fixture_suite(args.cases, args.case_id, args.model_id, revision, args.output)


if __name__ == "__main__":
    raise SystemExit(main())

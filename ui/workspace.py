"""Workspace state, sample questions, and fixture-backed App for Epic 3 Task 1."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import TypeAdapter

from contracts.contract import (
    Answer,
    App,
    Command,
    DocKey,
    Document,
    Empty,
    Failed,
    Fault,
    Filters,
    ModelOption,
    Pending,
    Propose,
    Recorded,
    Resolve,
    Resolution,
    Result,
    Row,
    Session,
    Success,
    Turn,
    TurnFailure,
    TurnResult,
)

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "contracts" / "examples"

SAMPLE_QUESTIONS: tuple[str, ...] = (
    "בדוק את INV-1",
    "בדוק את INV-2",
    "בדוק את INV-3",
    "אילו חשבוניות חסומות כרגע?",
)

_INV_ID_PATTERN = re.compile(r"\b(INV-\d+)\b", re.IGNORECASE)


def _load_examples(filename: str) -> list[dict[str, Any]]:
    return json.loads((EXAMPLES_DIR / filename).read_text(encoding="utf-8"))


class FixtureApp:
    """Deterministic fixture-backed implementation of the App protocol."""

    def __init__(self, examples_dir: Path | None = None) -> None:
        self._examples_dir = examples_dir or EXAMPLES_DIR
        self._session_counter = 0
        self._sessions: set[str] = set()
        self._models = self._load_models()
        self._rows, self._documents, self._chat_by_inv = self._load_invoice_fixtures()

    def _read_json(self, filename: str) -> list[dict[str, Any]]:
        return json.loads((self._examples_dir / filename).read_text(encoding="utf-8"))

    def _load_models(self) -> list[ModelOption]:
        entries = self._read_json("session.json")
        for entry in entries:
            if entry.get("operation") == "App.list_models":
                res = TypeAdapter(Result[list[ModelOption]]).validate_json(
                    json.dumps(entry["output"])
                )
                if res.ok:
                    return res.data
        return [ModelOption(model_id="demo-model-a", label="demo-model-a")]

    def _load_invoice_fixtures(
        self,
    ) -> tuple[list[Row], dict[tuple[str, str], Document], dict[str, Answer]]:
        rows_by_id: dict[str, Row] = {}
        docs_by_key: dict[tuple[str, str], Document] = {}
        chat_by_inv: dict[str, Answer] = {}

        list_entries = self._read_json("lists.json")
        for entry in list_entries:
            if entry.get("operation") == "App.list_invoices":
                res = TypeAdapter(Result[list[Row]]).validate_json(json.dumps(entry["output"]))
                if res.ok:
                    for row in res.data:
                        rows_by_id[row.inv_id] = row

        for idx in (1, 2, 3):
            entries = self._read_json(f"invoice-{idx}.json")
            for entry in entries:
                if entry.get("operation") == "App.chat":
                    turn_res = TypeAdapter(TurnResult).validate_json(json.dumps(entry["output"]))
                    if turn_res.ok:
                        inv_id = entry["input"].get("selected_inv_id") or f"INV-{idx}"
                        chat_by_inv[inv_id] = turn_res.data
                        for doc in turn_res.data.documents:
                            doc_id = (
                                doc.inv_id
                                if doc.doc_type == "invoice"
                                else doc.po_id
                                if doc.doc_type == "po"
                                else doc.gr_id
                            )
                            docs_by_key[(doc.doc_type, doc_id)] = doc
                            if doc.doc_type == "invoice" and doc.inv_id not in rows_by_id:
                                status = (
                                    turn_res.data.matches[0].status
                                    if turn_res.data.matches
                                    else "matched"
                                )
                                rows_by_id[doc.inv_id] = Row(
                                    inv_id=doc.inv_id,
                                    supplier=doc.supplier,
                                    inv_date=doc.inv_date,
                                    status=status,
                                )

        sorted_rows = sorted(rows_by_id.values(), key=lambda r: (r.inv_date, r.inv_id))
        return sorted_rows, docs_by_key, chat_by_inv

    def new_session(self, args: Empty) -> Result[Session]:
        self._session_counter += 1
        session_id = f"session-{self._session_counter}"
        self._sessions.add(session_id)
        return Success(ok=True, data=Session(session_id=session_id))

    def reset_session(self, args: Command) -> Result[Session]:
        self._sessions.discard(args.session_id)
        return self.new_session(Empty())

    def list_models(self, args: Empty) -> Result[list[ModelOption]]:
        return Success(ok=True, data=list(self._models))

    def list_invoices(self, args: Filters) -> Result[list[Row]]:
        filtered = []
        for row in self._rows:
            if args.supplier and args.supplier.strip().casefold() not in row.supplier.casefold():
                continue
            if args.from_date and row.inv_date < args.from_date:
                continue
            if args.to_date and row.inv_date > args.to_date:
                continue
            if args.status and row.status != args.status:
                continue
            filtered.append(row)
        return Success(ok=True, data=filtered)

    def get_document(self, args: DocKey) -> Result[Document]:
        doc = self._documents.get((args.doc_type, args.doc_id))
        if doc is None:
            return Failed(
                ok=False,
                error=Fault(
                    code="not_found",
                    message=f"Document {args.doc_type}:{args.doc_id} not found",
                    retryable=False,
                ),
            )
        return Success(ok=True, data=doc)

    def list_decisions(self, args: Session) -> Result[list[Recorded]]:
        return Success(ok=True, data=[])

    def chat(self, args: Turn) -> TurnResult:
        if args.session_id not in self._sessions:
            return TurnFailure(
                ok=False,
                error=Fault(
                    code="not_found",
                    message=f"Unknown session {args.session_id}",
                    retryable=False,
                ),
                trace=[],
                model_requests=0,
            )

        if not any(m.model_id == args.model_id for m in self._models):
            return TurnFailure(
                ok=False,
                error=Fault(
                    code="invalid_input",
                    message=f"Unknown model {args.model_id}",
                    retryable=False,
                ),
                trace=[],
                model_requests=0,
            )

        inv_id = args.selected_inv_id
        if inv_id is None:
            match = _INV_ID_PATTERN.search(args.message)
            if match:
                inv_id = match.group(1).upper()

        if inv_id and inv_id in self._chat_by_inv:
            return Success(ok=True, data=self._chat_by_inv[inv_id])

        if "חסומ" in args.message or "blocked" in args.message.casefold():
            blocked_rows = [r for r in self._rows if r.status == "blocked"]
            ids = ", ".join(r.inv_id for r in blocked_rows)
            text = (
                f"החשבוניות החסומות כרגע הן: {ids}."
                if blocked_rows
                else "אין חשבוניות חסומות כרגע."
            )
            return Success(
                ok=True,
                data=Answer(
                    state="answered",
                    text=text,
                    rows=blocked_rows,
                    matches=[],
                    documents=[],
                    trace=[],
                    model_requests=1,
                    pending=None,
                ),
            )

        return Success(
            ok=True,
            data=Answer(
                state="clarify",
                text="בחרו חשבונית מהטבלה או ציינו מזהה חשבונית (למשל INV-2) כדי לבדוק התאמה.",
                rows=[],
                matches=[],
                documents=[],
                trace=[],
                model_requests=1,
                pending=None,
            ),
        )

    def propose(self, args: Propose) -> Result[Pending]:
        return Failed(
            ok=False,
            error=Fault(
                code="invalid_input",
                message="Proposal actions are not enabled in the workspace fixture",
                retryable=False,
            ),
        )

    def resolve(self, args: Resolve) -> Result[Resolution]:
        return Failed(
            ok=False,
            error=Fault(
                code="stale_action",
                message="No pending action in workspace fixture",
                retryable=False,
            ),
        )


@dataclass
class ChatMessage:
    """Single chat message rendered in the workspace conversation history."""

    role: str
    text: str
    model_id: str | None = None
    selected_inv_id: str | None = None
    answer: Answer | None = None


@dataclass
class WorkspaceState:
    """In-memory UI state for the invoices and chat workspace."""

    session_id: str
    models: list[ModelOption]
    selected_model_id: str
    selected_inv_id: str | None = None
    draft_question: str = ""
    messages: list[ChatMessage] = field(default_factory=list)
    request_counter: int = 0

    def next_request_id(self, prefix: str = "req") -> str:
        self.request_counter += 1
        return f"{prefix}-{self.request_counter}"


def init_workspace(app: App) -> WorkspaceState:
    """Initialize a fresh workspace session and available model list."""
    session_res = app.new_session(Empty())
    if not session_res.ok:
        raise RuntimeError(session_res.error.message)

    models_res = app.list_models(Empty())
    if not models_res.ok or not models_res.data:
        raise RuntimeError("No models available")

    return WorkspaceState(
        session_id=session_res.data.session_id,
        models=models_res.data,
        selected_model_id=models_res.data[0].model_id,
    )


def select_invoice(state: WorkspaceState, inv_id: str) -> None:
    """Select an invoice row and pre-fill the question input with its ID."""
    state.selected_inv_id = inv_id
    state.draft_question = f"בדוק את {inv_id}"


def select_sample_question(state: WorkspaceState, question: str) -> None:
    """Pre-fill the question input from a sample question button."""
    state.draft_question = question
    match = _INV_ID_PATTERN.search(question)
    state.selected_inv_id = match.group(1).upper() if match else None


def send_question(app: App, state: WorkspaceState, message: str) -> TurnResult:
    """Send a question through App.chat and append the turn to chat history."""
    cleaned = message.strip()
    if not cleaned:
        raise ValueError("Question must not be empty")

    turn = Turn(
        session_id=state.session_id,
        request_id=state.next_request_id("turn"),
        model_id=state.selected_model_id,
        message=cleaned,
        selected_inv_id=state.selected_inv_id,
    )
    state.messages.append(
        ChatMessage(
            role="user",
            text=cleaned,
            model_id=state.selected_model_id,
            selected_inv_id=state.selected_inv_id,
        )
    )
    result = app.chat(turn)
    if result.ok:
        state.messages.append(
            ChatMessage(
                role="assistant",
                text=result.data.text,
                model_id=state.selected_model_id,
                selected_inv_id=state.selected_inv_id,
                answer=result.data,
            )
        )
    else:
        state.messages.append(
            ChatMessage(
                role="assistant",
                text=f"שגיאה ({result.error.code}): {result.error.message}",
                model_id=state.selected_model_id,
                selected_inv_id=state.selected_inv_id,
            )
        )
    state.draft_question = ""
    return result


def start_new_conversation(app: App, state: WorkspaceState) -> Result[Session]:
    """Reset the active session and clear conversation history and selection."""
    res = app.reset_session(
        Command(session_id=state.session_id, request_id=state.next_request_id("reset"))
    )
    if res.ok:
        state.session_id = res.data.session_id
        state.messages.clear()
        state.selected_inv_id = None
        state.draft_question = ""
    return res

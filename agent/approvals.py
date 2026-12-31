"""Session-bound decision proposal and explicit user confirmation coordinator."""
from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from threading import RLock
from typing import Any, Literal, Protocol
from uuid import uuid4

from pydantic import TypeAdapter, ValidationError

from agent.models import AssistantMessage, ProviderError, ToolCall, complete
from agent.prompts import confirmation_text, parse_final_text
from agent.settings import Settings
from contracts.contract import (
    Answer,
    Call,
    Command,
    DocCall,
    DocKey,
    Document,
    Draft,
    Empty,
    Failed,
    Fault,
    Filters,
    InvoiceKey,
    ListCall,
    Match,
    MatchCall,
    Pending,
    Propose,
    RecordCall,
    RecordInput,
    Recorded,
    Resolution,
    Resolve,
    Result,
    Row,
    Session,
    Success,
    Tools,
    Turn,
    TurnFailure,
    TurnResult,
)

DEFAULT_MAX_STEPS = 6
DEMO_MODEL_IDS = ("demo-model-a", "demo-model-b")
_WRITE_TOOL_NAMES = frozenset({"record_decision", "propose_decision"})

APPROVAL_SYSTEM_PROMPT = (
    "You are an invoice verification assistant for accounts payable.\n"
    "Use the read-only tools to inspect invoices, purchase orders, receipts, and "
    "three-way match results. Ground every claim in tool outputs.\n"
    "When the user asks to approve, hold, or reject an invoice, call record_decision "
    "with the invoice ID, decision, and grounded reason to propose the action.\n"
    "Never claim that a decision has been recorded until the user explicitly confirms "
    "the pending action outside the chat turn."
)

APPROVAL_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_invoices",
            "description": "List invoices matching optional filters (supplier, from_date, to_date, status).",
            "parameters": Filters.model_json_schema(),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_document",
            "description": "Retrieve an invoice, purchase order (po), or goods receipt (gr) by type and ID.",
            "parameters": DocKey.model_json_schema(),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "match_invoice",
            "description": "Run a deterministic three-way match check for an invoice by its exact invoice ID.",
            "parameters": InvoiceKey.model_json_schema(),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "record_decision",
            "description": (
                "Propose an invoice decision (approve, hold, or reject) with a grounded reason. "
                "The proposal pauses for explicit user confirmation before any write occurs."
            ),
            "parameters": Draft.model_json_schema(),
        },
    },
]

_VALIDATORS: dict[Any, TypeAdapter[Any]] = {}


def _validate(schema: Any, raw: Any) -> tuple[Any | None, Fault | None]:
    adapter = _VALIDATORS.get(schema)
    if adapter is None:
        adapter = TypeAdapter(schema)
        _VALIDATORS[schema] = adapter
    try:
        return adapter.validate_python(raw), None
    except ValidationError:
        return None, Fault(code="invalid_input", message="Invalid input.", retryable=False)


def _fault_result(fault: Fault) -> Failed:
    return Failed(ok=False, error=fault)


def _invoke_read_tool(name: str, fn: Callable[[Any], Any], args: Any) -> Any:
    try:
        return fn(args)
    except Exception as exc:
        return _fault_result(
            Fault(
                code="tool_failed",
                message=f"Tool '{name}' failed: {exc}",
                retryable=True,
            )
        )


def _turn_failure(
    fault: Fault,
    *,
    trace: list[Call] | None = None,
    model_requests: int = 0,
) -> TurnFailure:
    return TurnFailure(
        ok=False,
        error=fault,
        trace=list(trace or []),
        model_requests=model_requests,
    )


def _doc_key(doc: Document) -> tuple[str, str]:
    if doc.doc_type == "invoice":
        return (doc.doc_type, doc.inv_id)
    if doc.doc_type == "po":
        return (doc.doc_type, doc.po_id)
    return (doc.doc_type, doc.gr_id)


def _tool_error_message(call_id: str, name: str, fault: Fault) -> dict[str, Any]:
    payload = {"ok": False, "error": fault.model_dump(mode="json")}
    return {
        "role": "tool",
        "tool_call_id": call_id,
        "name": name,
        "content": json.dumps(payload, ensure_ascii=False),
    }


class DecisionRepository(Protocol):
    """Persistence port compatible with DecisionStore, Tools, and test doubles."""

    def record_decision(self, args: RecordInput) -> Result[Recorded]: ...


class CompleteFn(Protocol):
    """Callable matching agent.models.complete for dependency injection in tests."""

    def __call__(
        self,
        settings: Settings,
        messages: list[dict],
        tools: list[dict],
        *,
        model_id: str | None = None,
        client: Any | None = None,
    ) -> AssistantMessage: ...


class InMemoryDecisionStore:
    """Thread-safe in-memory decision store mirroring DecisionStore semantics."""

    def __init__(self, valid_inv_ids: Iterable[str] | None = None) -> None:
        self._valid_inv_ids = set(valid_inv_ids) if valid_inv_ids is not None else None
        self._rows: list[Recorded] = []
        self._by_action_id: dict[str, Recorded] = {}
        self._next_decision = 1
        self._lock = RLock()

    def record_decision(self, args: RecordInput) -> Result[Recorded]:
        validated, fault = _validate(RecordInput, args)
        if fault is not None:
            return _fault_result(fault)
        assert validated is not None

        if self._valid_inv_ids is not None and validated.inv_id not in self._valid_inv_ids:
            return _fault_result(
                Fault(
                    code="not_found",
                    message=f"Invoice {validated.inv_id} was not found.",
                    retryable=False,
                )
            )

        with self._lock:
            existing = self._by_action_id.get(validated.action_id)
            if existing is not None:
                same_content = (
                    existing.inv_id == validated.inv_id
                    and existing.decision == validated.decision
                    and existing.reason == validated.reason
                )
                if same_content:
                    return Success[Recorded](ok=True, data=existing.model_copy(deep=True))
                return _fault_result(
                    Fault(
                        code="conflict",
                        message=f"action_id {validated.action_id} already exists with different content.",
                        retryable=False,
                    )
                )

            recorded = Recorded(
                inv_id=validated.inv_id,
                decision=validated.decision,
                reason=validated.reason,
                action_id=validated.action_id,
                decision_id=f"DEC-{self._next_decision}",
                recorded_at=datetime.now(timezone.utc),
            )
            self._next_decision += 1
            self._rows.append(recorded)
            self._by_action_id[validated.action_id] = recorded
            return Success[Recorded](ok=True, data=recorded.model_copy(deep=True))

    def list_decisions(self) -> list[Recorded]:
        with self._lock:
            return [row.model_copy(deep=True) for row in self._rows]

    def get_by_action_id(self, action_id: str) -> Recorded | None:
        with self._lock:
            found = self._by_action_id.get(action_id)
            return found.model_copy(deep=True) if found is not None else None


@dataclass
class _CachedRequest:
    fingerprint: tuple[str, Any]
    result: Any


@dataclass
class _ActionRecord:
    session_id: str
    pending: Pending
    status: Literal["pending", "recorded", "cancelled", "superseded"] = "pending"
    resolution: Result[Resolution] | None = None


@dataclass
class _SessionState:
    session_id: str
    active: bool = True
    history: list[dict[str, Any]] = field(default_factory=list)
    pending: Pending | None = None
    decisions: list[Recorded] = field(default_factory=list)
    requests: dict[str, _CachedRequest] = field(default_factory=dict)
    lock: RLock = field(default_factory=RLock)


class ApprovalCoordinator:
    """Manages session-bound proposals, write-tool interception, and explicit confirmation."""

    def __init__(
        self,
        *,
        decision_store: DecisionRepository | None = None,
        tools: Tools | None = None,
        settings: Settings | None = None,
        complete_fn: CompleteFn = complete,
        client: Any | None = None,
        max_steps: int = DEFAULT_MAX_STEPS,
        allow_demo_models: bool = False,
        system_prompt: Callable[[], str] | None = None,
    ) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1")
        if decision_store is not None:
            self._decision_store: DecisionRepository = decision_store
        elif tools is not None:
            self._decision_store = tools
        else:
            self._decision_store = InMemoryDecisionStore()
        self._tools = tools
        self._settings = settings if settings is not None else Settings()
        self._complete_fn = complete_fn
        self._client = client
        self._max_steps = max_steps
        self._allow_demo_models = allow_demo_models
        self._system_prompt = system_prompt or (lambda: APPROVAL_SYSTEM_PROMPT)
        self._sessions: dict[str, _SessionState] = {}
        self._actions: dict[str, _ActionRecord] = {}
        self._next_session = 1
        self._lock = RLock()

    def _allocate_session(self) -> _SessionState:
        session_id = f"session-{self._next_session}"
        self._next_session += 1
        state = _SessionState(session_id=session_id)
        self._sessions[session_id] = state
        return state

    def _allocate_action_id(self) -> str:
        action_id = f"act-{uuid4().hex[:12]}"
        while action_id in self._actions:
            action_id = f"act-{uuid4().hex[:12]}"
        return action_id

    def _get_session(self, session_id: str) -> _SessionState | None:
        with self._lock:
            return self._sessions.get(session_id)

    def _register_pending(self, session: _SessionState, draft: Draft) -> Pending:
        with self._lock:
            if session.pending is not None:
                previous = self._actions.get(session.pending.action_id)
                if previous is not None and previous.status == "pending":
                    previous.status = "superseded"
            pending = Pending(
                inv_id=draft.inv_id,
                decision=draft.decision,
                reason=draft.reason,
                action_id=self._allocate_action_id(),
            )
            self._actions[pending.action_id] = _ActionRecord(
                session_id=session.session_id,
                pending=pending,
            )
        session.pending = pending
        return pending

    def _begin_command(
        self,
        session: _SessionState,
        request_id: str,
        fingerprint: tuple[str, Any],
    ) -> tuple[Any | None, Fault | None]:
        cached = session.requests.get(request_id)
        if cached is not None:
            if cached.fingerprint == fingerprint:
                return cached.result.model_copy(deep=True), None
            return None, Fault(
                code="conflict",
                message="Request ID was already used for different content.",
                retryable=False,
            )
        return None, None

    @staticmethod
    def _cache(
        session: _SessionState,
        request_id: str,
        fingerprint: tuple[str, Any],
        result: Any,
    ) -> Any:
        session.requests[request_id] = _CachedRequest(
            fingerprint=fingerprint,
            result=result.model_copy(deep=True),
        )
        return result

    def _allowed_model_ids(self) -> set[str]:
        allowed = {self._settings.primary_model, self._settings.comparison_model}
        if self._allow_demo_models:
            allowed.update(DEMO_MODEL_IDS)
        return allowed

    def new_session(self, args: Empty | dict[str, Any] = Empty()) -> Result[Session]:
        """Create a new isolated session."""
        _, fault = _validate(Empty, args)
        if fault is not None:
            return _fault_result(fault)
        with self._lock:
            state = self._allocate_session()
            return Success[Session](ok=True, data=Session(session_id=state.session_id))

    def reset_session(self, args: Command | dict[str, Any]) -> Result[Session]:
        """Invalidate the current session and any pending proposal, returning a fresh session."""
        validated, fault = _validate(Command, args)
        if fault is not None:
            return _fault_result(fault)
        assert validated is not None
        fingerprint = ("reset_session", validated.model_dump(mode="json"))

        session = self._get_session(validated.session_id)
        if session is None:
            return _fault_result(
                Fault(
                    code="not_found",
                    message=f"Session '{validated.session_id}' was not found.",
                    retryable=False,
                )
            )

        with session.lock:
            cached_result, err_fault = self._begin_command(
                session, validated.request_id, fingerprint
            )
            if err_fault is not None:
                return _fault_result(err_fault)
            if cached_result is not None:
                return cached_result

            if not session.active:
                return self._cache(
                    session,
                    validated.request_id,
                    fingerprint,
                    _fault_result(
                        Fault(
                            code="not_found",
                            message=f"Session '{validated.session_id}' is no longer active.",
                            retryable=False,
                        )
                    ),
                )

            session.active = False
            pending_action_id = session.pending.action_id if session.pending is not None else None
            session.pending = None
            with self._lock:
                if pending_action_id is not None:
                    action_record = self._actions.get(pending_action_id)
                    if action_record is not None and action_record.status == "pending":
                        action_record.status = "superseded"
                new_state = self._allocate_session()
                # A new conversation keeps the decisions already recorded.
                new_state.decisions = [item.model_copy(deep=True) for item in session.decisions]

            return self._cache(
                session,
                validated.request_id,
                fingerprint,
                Success[Session](ok=True, data=Session(session_id=new_state.session_id)),
            )

    def propose(self, args: Propose | dict[str, Any]) -> Result[Pending]:
        """Register a session-bound pending decision without writing to storage."""
        validated, fault = _validate(Propose, args)
        if fault is not None:
            return _fault_result(fault)
        assert validated is not None
        fingerprint = ("propose", validated.model_dump(mode="json"))

        session = self._get_session(validated.session_id)
        if session is None:
            return _fault_result(
                Fault(
                    code="not_found",
                    message=f"Session '{validated.session_id}' was not found.",
                    retryable=False,
                )
            )

        with session.lock:
            cached_result, err_fault = self._begin_command(
                session, validated.request_id, fingerprint
            )
            if err_fault is not None:
                return _fault_result(err_fault)
            if cached_result is not None:
                return cached_result

            if not session.active:
                return self._cache(
                    session,
                    validated.request_id,
                    fingerprint,
                    _fault_result(
                        Fault(
                            code="not_found",
                            message=f"Session '{validated.session_id}' is no longer active.",
                            retryable=False,
                        )
                    ),
                )

            pending = self._register_pending(session, validated.draft)
            return self._cache(
                session,
                validated.request_id,
                fingerprint,
                Success[Pending](ok=True, data=pending.model_copy(deep=True)),
            )

    def resolve(self, args: Resolve | dict[str, Any]) -> Result[Resolution]:
        """Confirm or cancel a pending action using only the stored proposal content."""
        validated, fault = _validate(Resolve, args)
        if fault is not None:
            return _fault_result(fault)
        assert validated is not None
        fingerprint = ("resolve", validated.model_dump(mode="json"))

        session = self._get_session(validated.session_id)
        if session is None:
            return _fault_result(
                Fault(
                    code="not_found",
                    message=f"Session '{validated.session_id}' was not found.",
                    retryable=False,
                )
            )

        with session.lock:
            cached_result, err_fault = self._begin_command(
                session, validated.request_id, fingerprint
            )
            if err_fault is not None:
                return _fault_result(err_fault)
            if cached_result is not None:
                return cached_result

            with self._lock:
                action_record = self._actions.get(validated.action_id)
            if (
                action_record is None
                or action_record.session_id != validated.session_id
                or not session.active
                or action_record.status == "superseded"
            ):
                return self._cache(
                    session,
                    validated.request_id,
                    fingerprint,
                    _fault_result(
                        Fault(
                            code="stale_action",
                            message="Requested action is stale or belongs to another session.",
                            retryable=False,
                        )
                    ),
                )

            if action_record.status in ("recorded", "cancelled"):
                expected_choice = "confirm" if action_record.status == "recorded" else "cancel"
                if validated.choice == expected_choice and action_record.resolution is not None:
                    return self._cache(
                        session,
                        validated.request_id,
                        fingerprint,
                        action_record.resolution.model_copy(deep=True),
                    )
                return self._cache(
                    session,
                    validated.request_id,
                    fingerprint,
                    _fault_result(
                        Fault(
                            code="conflict",
                            message="Cannot reverse an already completed resolution.",
                            retryable=False,
                        )
                    ),
                )

            if validated.choice == "cancel":
                action_record.status = "cancelled"
                session.pending = None
                cancelled: Result[Resolution] = Success[Resolution](
                    ok=True,
                    data=Resolution(state="cancelled", call=None),
                )
                action_record.resolution = cancelled
                return self._cache(session, validated.request_id, fingerprint, cancelled)

            record_input = RecordInput(
                inv_id=action_record.pending.inv_id,
                decision=action_record.pending.decision,
                reason=action_record.pending.reason,
                action_id=action_record.pending.action_id,
            )
            try:
                tool_result = self._decision_store.record_decision(record_input)
            except Exception as exc:
                tool_result = _fault_result(
                    Fault(
                        code="tool_failed",
                        message=f"Failed to record decision: {exc}",
                        retryable=True,
                    )
                )

            if not tool_result.ok:
                failed = _fault_result(tool_result.error)
                if not tool_result.error.retryable:
                    return self._cache(session, validated.request_id, fingerprint, failed)
                return failed

            record_call = RecordCall(
                tool="record_decision",
                args=record_input,
                result=tool_result,
            )
            action_record.status = "recorded"
            session.pending = None
            if not any(item.action_id == tool_result.data.action_id for item in session.decisions):
                session.decisions.append(tool_result.data.model_copy(deep=True))
            recorded_res: Result[Resolution] = Success[Resolution](
                ok=True,
                data=Resolution(state="recorded", call=record_call),
            )
            action_record.resolution = recorded_res
            return self._cache(session, validated.request_id, fingerprint, recorded_res)

    def list_decisions(self, args: Session | dict[str, Any]) -> Result[list[Recorded]]:
        """List confirmed decisions recorded in the specified active session."""
        validated, fault = _validate(Session, args)
        if fault is not None:
            return _fault_result(fault)
        assert validated is not None
        session = self._get_session(validated.session_id)
        if session is None:
            return _fault_result(
                Fault(
                    code="not_found",
                    message=f"Session '{validated.session_id}' was not found or is inactive.",
                    retryable=False,
                )
            )
        with session.lock:
            if not session.active:
                return _fault_result(
                    Fault(
                        code="not_found",
                        message=f"Session '{validated.session_id}' was not found or is inactive.",
                        retryable=False,
                    )
                )
            return Success[list[Recorded]](
                ok=True,
                data=[item.model_copy(deep=True) for item in session.decisions],
            )

    def get_pending(self, session_id: str) -> Pending | None:
        """Return the active pending proposal for an active session, if any."""
        session = self._get_session(session_id)
        if session is None:
            return None
        with session.lock:
            if not session.active or session.pending is None:
                return None
            return session.pending.model_copy(deep=True)

    def chat(self, args: Turn | dict[str, Any]) -> TurnResult:
        """Run one chat turn, intercepting write tool calls into awaiting_confirmation."""
        validated, fault = _validate(Turn, args)
        if fault is not None:
            return _turn_failure(fault)
        assert validated is not None
        fingerprint = ("chat", validated.model_dump(mode="json"))

        session = self._get_session(validated.session_id)
        if session is None:
            return _turn_failure(
                Fault(
                    code="not_found",
                    message=f"Session '{validated.session_id}' was not found.",
                    retryable=False,
                )
            )

        with session.lock:
            cached_result, err_fault = self._begin_command(
                session, validated.request_id, fingerprint
            )
            if err_fault is not None:
                return _turn_failure(err_fault)
            if cached_result is not None:
                return cached_result

            if not session.active:
                return self._cache(
                    session,
                    validated.request_id,
                    fingerprint,
                    _turn_failure(
                        Fault(
                            code="not_found",
                            message=f"Session '{validated.session_id}' is no longer active.",
                            retryable=False,
                        )
                    ),
                )

            if validated.model_id not in self._allowed_model_ids():
                return self._cache(
                    session,
                    validated.request_id,
                    fingerprint,
                    _turn_failure(
                        Fault(
                            code="invalid_input",
                            message=f"Unsupported model_id '{validated.model_id}'.",
                            retryable=False,
                        )
                    ),
                )

            return self._run_chat_turn(session, validated, fingerprint)

    def _run_chat_turn(
        self,
        session: _SessionState,
        turn: Turn,
        fingerprint: tuple[str, Any],
    ) -> TurnResult:
        user_content = turn.message
        if turn.selected_inv_id:
            user_content = f"Selected invoice: {turn.selected_inv_id}\n\n{turn.message}"

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self._system_prompt()},
            *(dict(entry) for entry in session.history),
            {"role": "user", "content": user_content},
        ]
        trace: list[Call] = []
        rows_by_id: dict[str, Row] = {}
        matches_by_id: dict[str, Match] = {}
        docs_by_key: dict[tuple[str, str], Document] = {}
        model_requests = 0

        for _ in range(self._max_steps):
            model_requests += 1
            try:
                assistant_msg = self._complete_fn(
                    self._settings,
                    messages,
                    APPROVAL_TOOL_SCHEMAS,
                    model_id=turn.model_id,
                    client=self._client,
                )
            except ProviderError as exc:
                return _turn_failure(exc.fault, trace=trace, model_requests=model_requests)
            except Exception as exc:
                message = str(exc).strip() or "Model request failed unexpectedly."
                return _turn_failure(
                    Fault(
                        code="model_unavailable",
                        message=message,
                        retryable=False,
                    ),
                    trace=trace,
                    model_requests=model_requests,
                )

            messages.append(assistant_msg.history_entry())

            if not assistant_msg.tool_calls:
                text = (assistant_msg.content or "").strip()
                final = parse_final_text(text) if text else None
                if final is None or not final.text:
                    return _turn_failure(
                        Fault(
                            code="model_unavailable",
                            message="Model returned an empty response.",
                            retryable=True,
                        ),
                        trace=trace,
                        model_requests=model_requests,
                    )
                session.history.append({"role": "user", "content": user_content})
                session.history.append({"role": "assistant", "content": final.text})
                return self._cache(
                    session,
                    turn.request_id,
                    fingerprint,
                    Success[Answer](
                        ok=True,
                        data=Answer(
                            state=final.state,
                            text=final.text,
                            rows=list(rows_by_id.values()),
                            matches=list(matches_by_id.values()),
                            documents=list(docs_by_key.values()),
                            trace=trace,
                            model_requests=model_requests,
                            pending=None,
                            recommended=final.recommended,
                        ),
                    ),
                )

            write_calls: list[ToolCall] = []
            for tool_call in assistant_msg.tool_calls:
                if tool_call.function.name in _WRITE_TOOL_NAMES:
                    write_calls.append(tool_call)
                    continue
                messages.append(
                    self._execute_read_tool(
                        tool_call,
                        trace,
                        rows_by_id,
                        matches_by_id,
                        docs_by_key,
                    )
                )

            if write_calls:
                drafts: list[Draft] = []
                tool_errors: list[dict[str, Any]] = []
                for write_call in write_calls:
                    draft, draft_fault = _parse_draft(
                        self._canonical_arguments("record_decision", write_call.function.arguments),
                        default_inv_id=turn.selected_inv_id,
                    )
                    if draft is not None:
                        draft_fault = self._unknown_invoice_fault(draft.inv_id)
                    if draft is not None and draft_fault is None:
                        if all(item.inv_id != draft.inv_id for item in drafts):
                            drafts.append(draft)
                    else:
                        assert draft_fault is not None
                        tool_errors.append(
                            _tool_error_message(write_call.id, write_call.function.name, draft_fault)
                        )
                if tool_errors:
                    # Let the model see what was wrong (bad arguments or an invoice that
                    # does not exist) and answer the user, instead of proposing part of a batch.
                    for write_call in write_calls:
                        if all(err["tool_call_id"] != write_call.id for err in tool_errors):
                            tool_errors.append(
                                _tool_error_message(
                                    write_call.id,
                                    write_call.function.name,
                                    Fault(
                                        code="conflict",
                                        message="Not proposed because another proposal in this step was invalid.",
                                        retryable=False,
                                    ),
                                )
                            )
                    messages.extend(tool_errors)
                    continue

                # One proposal is active at a time; the rest wait in `queued` and each
                # needs its own confirmation.
                pending = self._register_pending(session, drafts[0])
                queued = drafts[1:]
                prompt = confirmation_text(pending, queued)
                session.history.append({"role": "user", "content": user_content})
                session.history.append({"role": "assistant", "content": prompt})
                return self._cache(
                    session,
                    turn.request_id,
                    fingerprint,
                    Success[Answer](
                        ok=True,
                        data=Answer(
                            state="awaiting_confirmation",
                            text=prompt,
                            rows=list(rows_by_id.values()),
                            matches=list(matches_by_id.values()),
                            documents=list(docs_by_key.values()),
                            trace=trace,
                            model_requests=model_requests,
                            pending=pending.model_copy(deep=True),
                            queued=queued,
                        ),
                    ),
                )

        return _turn_failure(
            Fault(
                code="step_limit",
                message=f"Exceeded maximum step limit ({self._max_steps}).",
                retryable=False,
            ),
            trace=trace,
            model_requests=model_requests,
        )

    def _unknown_invoice_fault(self, inv_id: str) -> Fault | None:
        """Return a not_found fault when a proposal names an invoice that does not exist."""
        if self._tools is None:
            return None
        try:
            found = self._tools.get_document(DocKey(doc_type="invoice", doc_id=inv_id))
        except Exception:
            return None
        if found.ok or found.error.code != "not_found":
            return None
        return Fault(
            code="not_found",
            message=f"Invoice {inv_id} was not found, so no decision can be proposed for it.",
            retryable=False,
        )

    def _canonical_arguments(self, name: str, raw_args: str) -> str:
        """Rewrite a loosely written document ID ("2", "INV-2", "invoice 2") to the real one.

        Done before validation, so the trace shows the ID the tool actually used.
        Anything that cannot be resolved is passed through for the tool to report.
        """
        resolve = getattr(self._tools, "canonical_id", None)
        if resolve is None:
            return raw_args
        try:
            payload = json.loads(raw_args)
        except json.JSONDecodeError:
            return raw_args
        if not isinstance(payload, dict):
            return raw_args
        changed = False
        if name in ("match_invoice", "record_decision") and payload.get("inv_id") is not None:
            resolved = resolve("invoice", str(payload["inv_id"]))
            changed = resolved != payload["inv_id"]
            payload["inv_id"] = resolved
        elif name == "get_document" and payload.get("doc_id") is not None:
            doc_type = str(payload.get("doc_type", "")).strip().lower()
            resolved = resolve(doc_type, str(payload["doc_id"]))
            changed = resolved != payload["doc_id"]
            payload["doc_id"] = resolved
        return json.dumps(payload, ensure_ascii=False) if changed else raw_args

    def _execute_read_tool(
        self,
        tool_call: ToolCall,
        trace: list[Call],
        rows_by_id: dict[str, Row],
        matches_by_id: dict[str, Match],
        docs_by_key: dict[tuple[str, str], Document],
    ) -> dict[str, Any]:
        name = tool_call.function.name
        raw_args = self._canonical_arguments(name, tool_call.function.arguments)

        tools = self._tools
        if tools is None:
            return _tool_error_message(
                tool_call.id,
                name,
                Fault(
                    code="tool_failed",
                    message=f"Read tool '{name}' is not configured.",
                    retryable=False,
                ),
            )

        if name == "list_invoices":
            try:
                args = Filters.model_validate_json(raw_args)
            except ValidationError as exc:
                return _tool_error_message(
                    tool_call.id,
                    name,
                    Fault(
                        code="invalid_input",
                        message=f"Invalid arguments for list_invoices: {exc.errors()[0]['msg']}",
                        retryable=False,
                    ),
                )
            result = _invoke_read_tool(name, tools.list_invoices, args)
            trace.append(ListCall(tool="list_invoices", args=args, result=result))
            if result.ok:
                for row in result.data:
                    rows_by_id[row.inv_id] = row
            return {
                "role": "tool",
                "tool_call_id": tool_call.id,
                "name": name,
                "content": result.model_dump_json(),
            }

        if name == "get_document":
            try:
                args = DocKey.model_validate_json(raw_args)
            except ValidationError as exc:
                return _tool_error_message(
                    tool_call.id,
                    name,
                    Fault(
                        code="invalid_input",
                        message=f"Invalid arguments for get_document: {exc.errors()[0]['msg']}",
                        retryable=False,
                    ),
                )
            result = _invoke_read_tool(name, tools.get_document, args)
            trace.append(DocCall(tool="get_document", args=args, result=result))
            if result.ok:
                docs_by_key[_doc_key(result.data)] = result.data
            return {
                "role": "tool",
                "tool_call_id": tool_call.id,
                "name": name,
                "content": result.model_dump_json(),
            }

        if name == "match_invoice":
            try:
                args = InvoiceKey.model_validate_json(raw_args)
            except ValidationError as exc:
                return _tool_error_message(
                    tool_call.id,
                    name,
                    Fault(
                        code="invalid_input",
                        message=f"Invalid arguments for match_invoice: {exc.errors()[0]['msg']}",
                        retryable=False,
                    ),
                )
            result = _invoke_read_tool(name, tools.match_invoice, args)
            trace.append(MatchCall(tool="match_invoice", args=args, result=result))
            if result.ok:
                matches_by_id[result.data.inv_id] = result.data
            return {
                "role": "tool",
                "tool_call_id": tool_call.id,
                "name": name,
                "content": result.model_dump_json(),
            }

        return _tool_error_message(
            tool_call.id,
            name,
            Fault(
                code="invalid_input",
                message=f"Tool '{name}' is not available in this turn.",
                retryable=False,
            ),
        )


def _parse_draft(raw_args: str, *, default_inv_id: str | None = None) -> tuple[Draft | None, Fault | None]:
    try:
        payload = json.loads(raw_args)
    except json.JSONDecodeError as exc:
        return None, Fault(
            code="invalid_input",
            message=f"Invalid JSON arguments for decision proposal: {exc.msg}",
            retryable=False,
        )
    if not isinstance(payload, dict):
        return None, Fault(
            code="invalid_input",
            message="Decision proposal arguments must be a JSON object.",
            retryable=False,
        )

    candidate = {
        "inv_id": payload.get("inv_id") or default_inv_id,
        "decision": payload.get("decision"),
        "reason": payload.get("reason"),
    }
    try:
        return Draft.model_validate(candidate), None
    except ValidationError as exc:
        return None, Fault(
            code="invalid_input",
            message=f"Invalid decision proposal: {exc.errors()[0]['msg']}",
            retryable=False,
        )

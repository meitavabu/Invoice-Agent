"""Shared wire DTOs and in-process ports. Python 3.11+."""
from datetime import date
from typing import Annotated, Generic, Literal, Protocol, TypeVar
from typing_extensions import TypeAliasType
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, NonNegativeInt, PositiveInt, model_validator

VERSION = "1.1.0"
Id = Annotated[str, Field(min_length=1, pattern=r"^[A-Za-z0-9_.@:/-]+$")]
Text = Annotated[str, Field(min_length=1)]
Status = Literal["matched", "blocked"]
Decision = Literal["approve", "hold", "reject"]
DocType = Literal["invoice", "po", "gr"]
GapKind = Literal["quantity_excess", "price_variance", "missing_po", "missing_gr",
                  "duplicate_invoice", "item_mismatch"]
T = TypeVar("T")


class DTO(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Fault(DTO):
    code: Literal["not_found", "invalid_input", "rate_limited", "tool_failed",
                  "model_unavailable", "step_limit", "conflict", "stale_action"]
    message: Text
    retryable: bool


class Failed(DTO):
    ok: Literal[False]
    error: Fault


class Success(DTO, Generic[T]):
    ok: Literal[True]
    data: T


Result = TypeAliasType("Result", Annotated[Success[T] | Failed, Field(discriminator="ok")], type_params=(T,))


class Empty(DTO):
    pass


class Session(DTO):
    session_id: Id


class ModelOption(DTO):
    model_id: Id
    label: Text


class Filters(DTO):
    supplier: Text | None = None
    from_date: date | None = None
    to_date: date | None = None
    status: Status | None = None

    @model_validator(mode="after")
    def ordered(self):
        if self.from_date and self.to_date and self.from_date > self.to_date:
            raise ValueError("from_date exceeds to_date")
        return self


class InvoiceKey(DTO):
    inv_id: Id


class DocKey(DTO):
    doc_type: DocType
    doc_id: Id


class Invoice(InvoiceKey):
    doc_type: Literal["invoice"]
    po_id: Id
    supplier: Text
    item: Text
    qty_billed: PositiveInt
    unit_price_minor: NonNegativeInt
    inv_date: date


class PurchaseOrder(DTO):
    doc_type: Literal["po"]
    po_id: Id
    supplier: Text
    item: Text
    qty_ordered: PositiveInt
    unit_price_minor: NonNegativeInt
    po_date: date


class Receipt(DTO):
    doc_type: Literal["gr"]
    gr_id: Id
    po_id: Id
    item: Text
    qty_received: NonNegativeInt
    gr_date: date


Document = Annotated[Invoice | PurchaseOrder | Receipt, Field(discriminator="doc_type")]


class Gap(DTO):
    kind: GapKind
    field: Text
    expected: int | str | None
    actual: int | str | None
    unit: Literal["items", "ILS_minor", "id", "text"]
    sources: Annotated[list[DocKey], Field(min_length=1)]
    # v1.1: arithmetic done by the tool so the model never has to calculate.
    delta: int | None = None            # actual - expected, in `unit` (numeric gaps only)
    delta_pct: float | None = None      # 100 * delta / expected, rounded to 2 decimals
    tolerance_pct: float | None = None  # allowed deviation for this gap kind, if any


class Match(InvoiceKey):
    status: Status
    gaps: list[Gap]
    documents: Annotated[list[DocKey], Field(min_length=1)]

    @model_validator(mode="after")
    def check_status(self):
        if (self.status == "blocked") != bool(self.gaps):
            raise ValueError("blocked iff gaps are present")
        return self


class Row(InvoiceKey):
    supplier: Text
    inv_date: date
    status: Status
    # v1.1: lets a list answer say why an invoice is blocked without one call per invoice.
    issues: list[GapKind] = Field(default_factory=list)
    total_minor: NonNegativeInt | None = None  # qty_billed * unit_price_minor


class Draft(InvoiceKey):
    decision: Decision
    reason: Text


class Pending(Draft):
    action_id: Id


class RecordInput(Pending):
    pass


class Recorded(Pending):
    decision_id: Id
    recorded_at: AwareDatetime


class ListCall(DTO):
    tool: Literal["list_invoices"]
    args: Filters
    result: Result[list[Row]]


class DocCall(DTO):
    tool: Literal["get_document"]
    args: DocKey
    result: Result[Document]


class MatchCall(DTO):
    tool: Literal["match_invoice"]
    args: InvoiceKey
    result: Result[Match]


class RecordCall(DTO):
    tool: Literal["record_decision"]
    args: RecordInput
    result: Result[Recorded]


Call = Annotated[ListCall | DocCall | MatchCall | RecordCall, Field(discriminator="tool")]


class Command(Session):
    request_id: Id


class Turn(Command):
    model_id: Id
    message: Text
    selected_inv_id: Id | None = None


class Propose(Command):
    draft: Draft


class Resolve(Command):
    action_id: Id
    choice: Literal["confirm", "cancel"]


class Answer(DTO):
    state: Literal["answered", "clarify", "no_answer", "awaiting_confirmation"]
    text: Text
    rows: list[Row]
    matches: list[Match]
    documents: list[Document]
    trace: list[Call]
    model_requests: NonNegativeInt
    pending: Pending | None
    # v1.1: the agent's recommended decision, and further proposals from the same turn
    # that still need their own confirmation after `pending` is resolved.
    recommended: Decision | None = None
    queued: list[Draft] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_pending(self):
        if (self.state == "awaiting_confirmation") != (self.pending is not None):
            raise ValueError("pending only for awaiting_confirmation")
        if any(call.tool == "record_decision" for call in self.trace):
            raise ValueError("a turn cannot write a decision")
        if self.queued and self.pending is None:
            raise ValueError("queued proposals require an active pending proposal")
        return self


class Resolution(DTO):
    state: Literal["recorded", "cancelled"]
    call: RecordCall | None

    @model_validator(mode="after")
    def check_record(self):
        if self.state == "cancelled" and self.call is not None:
            raise ValueError("cancellation cannot write")
        if self.state == "recorded" and (self.call is None or not self.call.result.ok):
            raise ValueError("recorded requires a successful write")
        return self


class TurnFailure(Failed):
    trace: list[Call]
    model_requests: NonNegativeInt


TurnResult = Annotated[Success[Answer] | TurnFailure, Field(discriminator="ok")]


class Case(DTO):
    case_id: Id
    category: Literal["normal", "edge", "unanswerable"]
    dataset_id: Id
    message: Text
    selected_inv_id: Id | None = None
    expected_state: Literal["answered", "clarify", "no_answer", "awaiting_confirmation"]
    expected_matches: list[Match]
    expected_rows: list[Id] | None
    required_tools: list[Literal["list_invoices", "get_document", "match_invoice"]]
    expected_draft: Draft | None
    checker_id: Id
    # v1.1: invoices expected in Answer.queued after expected_draft (batch requests).
    expected_queue: list[Id] = Field(default_factory=list)


class Run(DTO):
    case_id: Id
    dataset_id: Id
    model_id: Id
    revision: Id
    response: TurnResult
    writes_observed: NonNegativeInt
    passed: bool
    failure: Literal["no_tool", "wrong_tool", "wrong_arguments", "fabrication",
                     "incorrect_answer", "unexpected_write", "runtime_error"] | None

    @model_validator(mode="after")
    def check_failure(self):
        if self.passed != (self.failure is None):
            raise ValueError("failed runs require a failure category")
        return self


class Tools(Protocol):
    def list_invoices(self, args: Filters) -> Result[list[Row]]: ...
    def get_document(self, args: DocKey) -> Result[Document]: ...
    def match_invoice(self, args: InvoiceKey) -> Result[Match]: ...
    def record_decision(self, args: RecordInput) -> Result[Recorded]: ...


class App(Protocol):
    def new_session(self, args: Empty) -> Result[Session]: ...
    def reset_session(self, args: Command) -> Result[Session]: ...
    def list_models(self, args: Empty) -> Result[list[ModelOption]]: ...
    def list_invoices(self, args: Filters) -> Result[list[Row]]: ...
    def get_document(self, args: DocKey) -> Result[Document]: ...
    def list_decisions(self, args: Session) -> Result[list[Recorded]]: ...
    def chat(self, args: Turn) -> TurnResult: ...
    def propose(self, args: Propose) -> Result[Pending]: ...
    def resolve(self, args: Resolve) -> Result[Resolution]: ...

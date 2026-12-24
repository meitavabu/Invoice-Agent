"""The live App: local tools, the approval-gated agent loop and the system prompt.

There is one agent loop (``agent.approvals.ApprovalCoordinator``) and one prompt
(``agent.prompts``). ``LiveApp`` wires them to the tools and exposes the ``App`` port
that both the Streamlit UI and the evaluation runner call.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
import json
from pathlib import Path
from threading import RLock
from typing import Any

from pydantic import TypeAdapter, ValidationError

from agent.approvals import ApprovalCoordinator, CompleteFn
from agent.models import complete as provider_complete, list_models as model_options_result
from agent.prompts import build_system_prompt
from agent.settings import Settings
from data.generate import DEFAULT_OUTPUT_DIR as GENERATED_DATA_DIR, load_dataset
from tools.decisions import DecisionStore
from tools.ids import canonical_id
from tools.matching import InvoiceMatcher
from tools.queries import DocumentQueries
from contracts.contract import (
    App,
    Command,
    DocKey,
    Document,
    Empty,
    Failed,
    Fault,
    Filters,
    Invoice,
    InvoiceKey,
    Match,
    ModelOption,
    Pending,
    Propose,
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

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "contracts" / "examples"
DEFAULT_DECISIONS_PATH = Path(__file__).resolve().parents[1] / "data" / "decisions.csv"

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


def _turn_failure(fault: Fault, *, trace: list[Any] | None = None, model_requests: int = 0) -> TurnFailure:
    return TurnFailure(ok=False, error=fault, trace=trace or [], model_requests=model_requests)


class FixtureTools:
    """Offline fixture-backed Tools implementation loaded from contracts/examples."""

    def __init__(self, examples_dir: Path = EXAMPLES_DIR) -> None:
        self._documents: dict[tuple[str, str], Document] = {}
        self._matches: dict[str, Match] = {}
        self._invoices: list[Invoice] = []
        self._decisions: dict[str, Recorded] = {}
        self._next_decision = 1
        self._lock = RLock()

        doc_adapter = TypeAdapter(Document)
        match_adapter = TypeAdapter(Match)
        for path in sorted(examples_dir.glob("invoice-*.json")):
            for item in json.loads(path.read_text(encoding="utf-8")):
                op = item.get("operation")
                output = item.get("output") or {}
                if not output.get("ok"):
                    continue
                if op == "Tools.get_document":
                    doc = doc_adapter.validate_json(json.dumps(output["data"]))
                    doc_id = (
                        doc.inv_id if doc.doc_type == "invoice"
                        else doc.po_id if doc.doc_type == "po"
                        else doc.gr_id
                    )
                    key = (doc.doc_type, doc_id)
                    if key not in self._documents:
                        self._documents[key] = doc
                        if doc.doc_type == "invoice":
                            self._invoices.append(doc)
                elif op == "Tools.match_invoice":
                    match = match_adapter.validate_json(json.dumps(output["data"]))
                    self._matches[match.inv_id] = match

    def canonical_id(self, doc_type: str, raw: str) -> str:
        """Resolve "2", "INV-2" or "invoice 2" to the ID in this data set (see tools.ids)."""
        return canonical_id(doc_type, raw, (doc_id for kind, doc_id in self._documents if kind == doc_type))

    def list_invoices(self, args: Filters) -> Result[list[Row]]:
        validated, fault = _validate(Filters, args)
        if fault is not None:
            return _fault_result(fault)
        supplier_filter = validated.supplier.strip().casefold() if validated.supplier is not None else None
        rows: list[tuple[Any, str, Row]] = []
        for inv in self._invoices:
            if supplier_filter is not None and inv.supplier.strip().casefold() != supplier_filter:
                continue
            if validated.from_date is not None and inv.inv_date < validated.from_date:
                continue
            if validated.to_date is not None and inv.inv_date > validated.to_date:
                continue
            match = self._matches.get(inv.inv_id)
            status = match.status if match is not None else "blocked"
            if validated.status is not None and status != validated.status:
                continue
            rows.append((inv.inv_date, inv.inv_id, Row(
                inv_id=inv.inv_id,
                supplier=inv.supplier,
                inv_date=inv.inv_date,
                status=status,
                issues=list(dict.fromkeys(gap.kind for gap in match.gaps)) if match is not None else [],
                total_minor=inv.qty_billed * inv.unit_price_minor,
            )))
        rows.sort(key=lambda entry: (entry[0], entry[1]))
        return Success[list[Row]](ok=True, data=[entry[2] for entry in rows])

    def get_document(self, args: DocKey) -> Result[Document]:
        validated, fault = _validate(DocKey, args)
        if fault is not None:
            return _fault_result(fault)
        doc = self._documents.get((validated.doc_type, validated.doc_id))
        if doc is None:
            return _fault_result(Fault(
                code="not_found",
                message=f"Document {validated.doc_type}:{validated.doc_id} was not found.",
                retryable=False,
            ))
        return Success[Document](ok=True, data=doc.model_copy(deep=True))

    def match_invoice(self, args: InvoiceKey) -> Result[Match]:
        validated, fault = _validate(InvoiceKey, args)
        if fault is not None:
            return _fault_result(fault)
        match = self._matches.get(validated.inv_id)
        if match is None:
            return _fault_result(Fault(
                code="not_found",
                message=f"Invoice '{validated.inv_id}' was not found.",
                retryable=False,
            ))
        return Success[Match](ok=True, data=match.model_copy(deep=True))

    def record_decision(self, args: RecordInput) -> Result[Recorded]:
        validated, fault = _validate(RecordInput, args)
        if fault is not None:
            return _fault_result(fault)
        with self._lock:
            existing = self._decisions.get(validated.action_id)
            if existing is not None:
                return Success[Recorded](ok=True, data=existing.model_copy(deep=True))
            recorded = Recorded(
                inv_id=validated.inv_id,
                decision=validated.decision,
                reason=validated.reason,
                action_id=validated.action_id,
                decision_id=f"DEC-{self._next_decision}",
                recorded_at=datetime.now(timezone.utc),
            )
            self._next_decision += 1
            self._decisions[validated.action_id] = recorded
            return Success[Recorded](ok=True, data=recorded.model_copy(deep=True))


class LocalTools:
    """Real Tools implementation backed by data/generated CSVs and atomic decisions.csv."""

    def __init__(
        self,
        *,
        data_dir: Path = GENERATED_DATA_DIR,
        decisions_path: Path = DEFAULT_DECISIONS_PATH,
    ) -> None:
        purchase_orders, receipts, invoices = load_dataset(data_dir)
        self._matcher = InvoiceMatcher(
            invoices=invoices,
            purchase_orders=purchase_orders,
            receipts=receipts,
        )
        self._queries = DocumentQueries(
            invoices=invoices,
            purchase_orders=purchase_orders,
            receipts=receipts,
            match_fn=self._matcher.match_invoice,
        )
        self._decisions = DecisionStore(
            path=decisions_path,
            valid_inv_ids=(inv.inv_id for inv in invoices),
        )
        self._known_ids: dict[str, set[str]] = {
            "invoice": {inv.inv_id for inv in invoices},
            "po": {po.po_id for po in purchase_orders},
            "gr": {gr.gr_id for gr in receipts},
        }
        latest = max((inv.inv_date for inv in invoices), default=None)
        self._scenario_date = latest + timedelta(days=2) if latest is not None else None

    @property
    def scenario_date(self) -> date | None:
        """The date the synthetic scenario takes place: two days after the latest invoice."""
        return self._scenario_date

    @property
    def decisions_path(self) -> Path:
        return self._decisions.path

    def canonical_id(self, doc_type: str, raw: str) -> str:
        """Resolve "2", "INV-2" or "invoice 2" to the ID in this data set (see tools.ids)."""
        return canonical_id(doc_type, raw, self._known_ids.get(doc_type, ()))

    def list_invoices(self, args: Filters) -> Result[list[Row]]:
        validated, fault = _validate(Filters, args)
        if fault is not None:
            return _fault_result(fault)
        return self._queries.list_invoices(validated)

    def get_document(self, args: DocKey) -> Result[Document]:
        validated, fault = _validate(DocKey, args)
        if fault is not None:
            return _fault_result(fault)
        return self._queries.get_document(validated)

    def match_invoice(self, args: InvoiceKey) -> Result[Match]:
        validated, fault = _validate(InvoiceKey, args)
        if fault is not None:
            return _fault_result(fault)
        return self._matcher.match_invoice(validated)

    def record_decision(self, args: RecordInput) -> Result[Recorded]:
        validated, fault = _validate(RecordInput, args)
        if fault is not None:
            return _fault_result(fault)
        return self._decisions.record_decision(validated)


class LiveApp:
    """The App port backed by the model provider, the tools and the approval gate."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        tools: Tools | None = None,
        data_dir: Path = GENERATED_DATA_DIR,
        decisions_path: Path = DEFAULT_DECISIONS_PATH,
        complete_fn: CompleteFn = provider_complete,
        client: Any | None = None,
        max_steps: int = 6,
    ) -> None:
        self._settings = settings if settings is not None else Settings()
        if tools is not None:
            self._tools: Tools = tools
            self.decisions_path: Path | None = getattr(tools, "decisions_path", None)
        else:
            local_tools = LocalTools(data_dir=data_dir, decisions_path=decisions_path)
            self._tools = local_tools
            self.decisions_path = local_tools.decisions_path
        self._coordinator = ApprovalCoordinator(
            decision_store=self._tools,
            tools=self._tools,
            settings=self._settings,
            complete_fn=complete_fn,
            client=client,
            max_steps=max_steps,
            allow_demo_models=False,
            system_prompt=lambda: build_system_prompt(self.today),
        )

    @property
    def today(self) -> date:
        """The date the agent treats as today (see ``Settings.agent_today``)."""
        if self._settings.agent_today is not None:
            return self._settings.agent_today
        return getattr(self._tools, "scenario_date", None) or date.today()

    @property
    def provider_name(self) -> str:
        return self._settings.active_provider_name()

    def new_session(self, args: Empty) -> Result[Session]:
        return self._coordinator.new_session(args)

    def reset_session(self, args: Command) -> Result[Session]:
        return self._coordinator.reset_session(args)

    def list_models(self, args: Empty) -> Result[list[ModelOption]]:
        _, fault = _validate(Empty, args)
        if fault is not None:
            return _fault_result(fault)
        return model_options_result(self._settings)

    def list_invoices(self, args: Filters) -> Result[list[Row]]:
        validated, fault = _validate(Filters, args)
        if fault is not None:
            return _fault_result(fault)
        return self._tools.list_invoices(validated)

    def get_document(self, args: DocKey) -> Result[Document]:
        validated, fault = _validate(DocKey, args)
        if fault is not None:
            return _fault_result(fault)
        return self._tools.get_document(validated)

    def list_decisions(self, args: Session) -> Result[list[Recorded]]:
        return self._coordinator.list_decisions(args)

    def chat(self, args: Turn) -> TurnResult:
        """Run one agent turn. The trace holds exactly the tool calls the model made."""
        validated, fault = _validate(Turn, args)
        if fault is not None:
            return _turn_failure(fault)
        return self._coordinator.chat(validated)

    def propose(self, args: Propose) -> Result[Pending]:
        return self._coordinator.propose(args)

    def resolve(self, args: Resolve) -> Result[Resolution]:
        return self._coordinator.resolve(args)


def create_live_app(**kwargs: Any) -> App:
    """Factory returning the live App."""
    return LiveApp(**kwargs)

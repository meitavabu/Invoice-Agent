"""Bounded multi-step tool-calling loop for invoice verification turns."""
from __future__ import annotations

from collections.abc import Callable
import json
from typing import Any, Protocol

from pydantic import ValidationError

from agent.models import AssistantMessage, ProviderError, ToolCall, complete
from agent.settings import Settings
from contracts.contract import (
    Answer,
    Call,
    DocCall,
    DocKey,
    Document,
    Failed,
    Fault,
    Filters,
    InvoiceKey,
    ListCall,
    Match,
    MatchCall,
    Result,
    Row,
    Success,
    Tools,
    TurnFailure,
    TurnResult,
)

DEFAULT_MAX_STEPS = 6

SYSTEM_PROMPT = (
    "You are an invoice verification assistant for accounts payable.\n"
    "Use the available read-only tools to search invoices, run three-way matching "
    "(invoice vs. purchase order vs. goods receipt), and inspect source documents.\n"
    "Rules:\n"
    "- Ground every claim, invoice ID, quantity, and price in tool outputs.\n"
    "- When an invoice has multiple discrepancies (gaps), report all of them with "
    "their exact expected and actual values.\n"
    "- Never record or claim to have recorded an approval, hold, or rejection; "
    "decisions require explicit user confirmation outside this loop.\n"
    "- Keep answers concise and accurate."
)

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_invoices",
            "description": (
                "List invoices matching optional filters (supplier, from_date, "
                "to_date, status)."
            ),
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
]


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


def build_messages(
    message: str,
    *,
    history: list[dict[str, Any]] | None = None,
    selected_inv_id: str | None = None,
    system_prompt: str = SYSTEM_PROMPT,
) -> list[dict[str, Any]]:
    """Build the initial chat completion message list with system prompt, history, and user turn."""
    messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    if history:
        messages.extend(dict(entry) for entry in history)
    user_content = message
    if selected_inv_id:
        user_content = f"Selected invoice: {selected_inv_id}\n\n{message}"
    messages.append({"role": "user", "content": user_content})
    return messages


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


def _format_validation_error(tool_name: str, exc: ValidationError) -> str:
    first = exc.errors()[0]
    loc = ".".join(str(part) for part in first.get("loc", ()))
    msg = first["msg"]
    if loc:
        return f"Invalid arguments for {tool_name} ({loc}): {msg}"
    return f"Invalid arguments for {tool_name}: {msg}"


def _invoke_tool(tool_name: str, fn: Callable[[], Result[Any]]) -> Result[Any]:
    try:
        return fn()
    except Exception:
        return Failed(
            ok=False,
            error=Fault(
                code="tool_failed",
                message=f"Tool '{tool_name}' failed unexpectedly.",
                retryable=False,
            ),
        )


def _execute_tool_call(
    tool_call: ToolCall,
    tools: Tools,
    trace: list[Call],
    rows_by_id: dict[str, Row],
    matches_by_id: dict[str, Match],
    docs_by_key: dict[tuple[str, str], Document],
) -> dict[str, Any]:
    name = tool_call.function.name
    raw_args = tool_call.function.arguments

    if name == "list_invoices":
        normalized_args = raw_args if raw_args.strip() else "{}"
        try:
            args = Filters.model_validate_json(normalized_args)
        except ValidationError as exc:
            return _tool_error_message(
                tool_call.id,
                name,
                Fault(
                    code="invalid_input",
                    message=_format_validation_error(name, exc),
                    retryable=False,
                ),
            )
        result = _invoke_tool(name, lambda: tools.list_invoices(args))
        trace.append(ListCall(tool="list_invoices", args=args, result=result))
        if result.ok:
            for row in result.data:
                rows_by_id[row.inv_id] = row
        content = result.model_dump_json()

    elif name == "get_document":
        try:
            args = DocKey.model_validate_json(raw_args)
        except ValidationError as exc:
            return _tool_error_message(
                tool_call.id,
                name,
                Fault(
                    code="invalid_input",
                    message=_format_validation_error(name, exc),
                    retryable=False,
                ),
            )
        result = _invoke_tool(name, lambda: tools.get_document(args))
        trace.append(DocCall(tool="get_document", args=args, result=result))
        if result.ok:
            docs_by_key[_doc_key(result.data)] = result.data
        content = result.model_dump_json()

    elif name == "match_invoice":
        try:
            args = InvoiceKey.model_validate_json(raw_args)
        except ValidationError as exc:
            return _tool_error_message(
                tool_call.id,
                name,
                Fault(
                    code="invalid_input",
                    message=_format_validation_error(name, exc),
                    retryable=False,
                ),
            )
        result = _invoke_tool(name, lambda: tools.match_invoice(args))
        trace.append(MatchCall(tool="match_invoice", args=args, result=result))
        if result.ok:
            matches_by_id[result.data.inv_id] = result.data
        content = result.model_dump_json()

    else:
        return _tool_error_message(
            tool_call.id,
            name,
            Fault(
                code="invalid_input",
                message=f"Tool '{name}' is not available in this turn.",
                retryable=False,
            ),
        )

    return {
        "role": "tool",
        "tool_call_id": tool_call.id,
        "name": name,
        "content": content,
    }


def run_turn(
    *,
    settings: Settings,
    tools: Tools,
    message: str,
    history: list[dict[str, Any]] | None = None,
    selected_inv_id: str | None = None,
    model_id: str | None = None,
    max_steps: int = DEFAULT_MAX_STEPS,
    complete_fn: CompleteFn = complete,
    client: Any | None = None,
    system_prompt: str = SYSTEM_PROMPT,
) -> TurnResult:
    """Run one bounded tool-calling turn until the model answers or hits a limit/fault."""
    if max_steps < 1:
        raise ValueError("max_steps must be at least 1")

    messages = build_messages(
        message,
        history=history,
        selected_inv_id=selected_inv_id,
        system_prompt=system_prompt,
    )
    trace: list[Call] = []
    rows_by_id: dict[str, Row] = {}
    matches_by_id: dict[str, Match] = {}
    docs_by_key: dict[tuple[str, str], Document] = {}
    model_requests = 0

    for _ in range(max_steps):
        model_requests += 1
        try:
            assistant_msg = complete_fn(
                settings,
                messages,
                TOOL_SCHEMAS,
                model_id=model_id,
                client=client,
            )
        except ProviderError as exc:
            return TurnFailure(
                ok=False,
                error=exc.fault,
                trace=trace,
                model_requests=model_requests,
            )

        messages.append(assistant_msg.history_entry())

        if not assistant_msg.tool_calls:
            text = (assistant_msg.content or "").strip()
            if not text:
                return TurnFailure(
                    ok=False,
                    error=Fault(
                        code="model_unavailable",
                        message="Model returned an empty response.",
                        retryable=True,
                    ),
                    trace=trace,
                    model_requests=model_requests,
                )
            answer = Answer(
                state="answered",
                text=text,
                rows=list(rows_by_id.values()),
                matches=list(matches_by_id.values()),
                documents=list(docs_by_key.values()),
                trace=trace,
                model_requests=model_requests,
                pending=None,
            )
            return Success[Answer](ok=True, data=answer)

        if model_requests >= max_steps:
            break

        for tool_call in assistant_msg.tool_calls:
            tool_msg = _execute_tool_call(
                tool_call,
                tools,
                trace,
                rows_by_id,
                matches_by_id,
                docs_by_key,
            )
            messages.append(tool_msg)

    return TurnFailure(
        ok=False,
        error=Fault(
            code="step_limit",
            message=f"Exceeded maximum step limit ({max_steps}).",
            retryable=False,
        ),
        trace=trace,
        model_requests=model_requests,
    )

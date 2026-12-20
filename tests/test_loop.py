"""Unit tests for the bounded multi-step tool-calling loop in agent.loop."""
from __future__ import annotations

import json
from pathlib import Path
import unittest

from pydantic import TypeAdapter

from agent.loop import DEFAULT_MAX_STEPS, TOOL_SCHEMAS, run_turn
from agent.models import AssistantMessage, FunctionCall, ProviderError, ToolCall
from agent.settings import Settings
from contracts.contract import (
    DocKey,
    Document,
    Failed,
    Fault,
    Filters,
    InvoiceKey,
    Match,
    RecordInput,
    Recorded,
    Result,
    Row,
    Success,
)

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "contracts" / "examples"


class StubTools:
    """In-memory Tools implementation backed by contracts/examples fixtures."""

    def __init__(self) -> None:
        self.record_calls: list[RecordInput] = []
        self.match_calls: list[InvoiceKey] = []
        self._documents: dict[tuple[str, str], Document] = {}
        self._matches: dict[str, Match] = {}
        self._rows: list[Row] = []

        doc_adapter = TypeAdapter(Document)
        match_adapter = TypeAdapter(Match)
        row_adapter = TypeAdapter(Row)

        lists_data = json.loads((EXAMPLES_DIR / "lists.json").read_text(encoding="utf-8"))
        for entry in lists_data:
            if entry["operation"] == "Tools.list_invoices" and entry["output"]["ok"]:
                self._rows = [row_adapter.validate_json(json.dumps(item)) for item in entry["output"]["data"]]

        for path in sorted(EXAMPLES_DIR.glob("invoice-*.json")):
            for entry in json.loads(path.read_text(encoding="utf-8")):
                output = entry.get("output") or {}
                if not output.get("ok"):
                    continue
                if entry["operation"] == "Tools.get_document":
                    doc = doc_adapter.validate_json(json.dumps(output["data"]))
                    doc_id = (
                        doc.inv_id if doc.doc_type == "invoice"
                        else doc.po_id if doc.doc_type == "po"
                        else doc.gr_id
                    )
                    self._documents[(doc.doc_type, doc_id)] = doc
                elif entry["operation"] == "Tools.match_invoice":
                    match = match_adapter.validate_json(json.dumps(output["data"]))
                    self._matches[match.inv_id] = match

    def list_invoices(self, args: Filters) -> Result[list[Row]]:
        rows = self._rows
        if args.supplier is not None:
            rows = [r for r in rows if r.supplier.casefold() == args.supplier.casefold()]
        if args.status is not None:
            rows = [r for r in rows if r.status == args.status]
        if args.from_date is not None:
            rows = [r for r in rows if r.inv_date >= args.from_date]
        if args.to_date is not None:
            rows = [r for r in rows if r.inv_date <= args.to_date]
        return Success[list[Row]](ok=True, data=rows)

    def get_document(self, args: DocKey) -> Result[Document]:
        doc = self._documents.get((args.doc_type, args.doc_id))
        if doc is None:
            return Failed(
                ok=False,
                error=Fault(code="not_found", message=f"Document {args.doc_id} not found.", retryable=False),
            )
        return Success[Document](ok=True, data=doc)

    def match_invoice(self, args: InvoiceKey) -> Result[Match]:
        self.match_calls.append(args)
        match = self._matches.get(args.inv_id)
        if match is None:
            return Failed(
                ok=False,
                error=Fault(code="not_found", message=f"Invoice {args.inv_id} not found.", retryable=False),
            )
        return Success[Match](ok=True, data=match)

    def record_decision(self, args: RecordInput) -> Result[Recorded]:
        self.record_calls.append(args)
        raise AssertionError("record_decision must never be called inside run_turn")


class ScriptedModel:
    """Deterministic model double that records incoming messages and returns scripted replies."""

    def __init__(self, steps: list[AssistantMessage | ProviderError]) -> None:
        self._steps = list(steps)
        self.seen_messages: list[list[dict]] = []
        self.seen_tools: list[list[dict]] = []

    def __call__(self, settings, messages, tools, *, model_id=None, client=None):
        self.seen_messages.append([dict(m) for m in messages])
        self.seen_tools.append(list(tools))
        if not self._steps:
            raise AssertionError("ScriptedModel ran out of responses")
        step = self._steps.pop(0)
        if isinstance(step, ProviderError):
            raise step
        return step


def _tool_call(call_id: str, name: str, args: dict | str) -> ToolCall:
    arguments = args if isinstance(args, str) else json.dumps(args)
    return ToolCall(id=call_id, type="function", function=FunctionCall(name=name, arguments=arguments))


class LoopTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = Settings(_env_file=None)
        self.tools = StubTools()

    def test_tool_schemas_are_read_only(self) -> None:
        names = [schema["function"]["name"] for schema in TOOL_SCHEMAS]
        self.assertEqual(["list_invoices", "get_document", "match_invoice"], names)
        self.assertNotIn("record_decision", names)

    def test_multistep_search_match_and_document_trace(self) -> None:
        history = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "How can I help?"},
        ]
        model = ScriptedModel([
            AssistantMessage(
                role="assistant",
                tool_calls=[
                    _tool_call("c1", "list_invoices", {"supplier": "Delta", "status": "blocked"}),
                ],
            ),
            AssistantMessage(
                role="assistant",
                tool_calls=[
                    _tool_call("c2", "match_invoice", {"inv_id": "INV-2"}),
                    _tool_call("c3", "get_document", {"doc_type": "gr", "doc_id": "GR-2"}),
                ],
            ),
            AssistantMessage(
                role="assistant",
                content="INV-2 is blocked: billed 100 items vs received 80 items (gap 20).",
            ),
        ])

        result = run_turn(
            settings=self.settings,
            tools=self.tools,
            message="Which Delta invoices are blocked? Check the first one.",
            history=history,
            selected_inv_id="INV-2",
            complete_fn=model,
        )

        self.assertTrue(result.ok)
        self.assertEqual(3, result.data.model_requests)
        self.assertEqual(["list_invoices", "match_invoice", "get_document"], [c.tool for c in result.data.trace])
        self.assertEqual("Delta", result.data.trace[0].args.supplier)
        self.assertEqual("blocked", result.data.trace[0].args.status)
        self.assertTrue(result.data.trace[0].result.ok)
        self.assertEqual(["INV-2", "INV-3"], [r.inv_id for r in result.data.trace[0].result.data])
        self.assertEqual(["INV-2", "INV-3"], [r.inv_id for r in result.data.rows])
        self.assertEqual("INV-2", result.data.trace[1].args.inv_id)
        self.assertTrue(result.data.trace[1].result.ok)
        self.assertEqual("INV-2", result.data.trace[1].result.data.inv_id)
        self.assertEqual("blocked", result.data.trace[1].result.data.status)
        self.assertEqual(80, result.data.trace[1].result.data.gaps[0].expected)
        self.assertEqual(100, result.data.trace[1].result.data.gaps[0].actual)
        self.assertEqual(100, result.data.matches[0].gaps[0].actual)
        self.assertEqual(80, result.data.matches[0].gaps[0].expected)
        self.assertTrue(result.data.trace[2].result.ok)
        self.assertEqual("GR-2", result.data.trace[2].result.data.gr_id)
        self.assertEqual(80, result.data.trace[2].result.data.qty_received)
        self.assertEqual("GR-2", result.data.documents[0].gr_id)
        self.assertEqual(80, result.data.documents[0].qty_received)
        self.assertEqual([], self.tools.record_calls)

        # Verify request builder includes system prompt, history, and selected invoice.
        first_request = model.seen_messages[0]
        self.assertEqual("system", first_request[0]["role"])
        self.assertEqual("Hello", first_request[1]["content"])
        self.assertIn("Selected invoice: INV-2", first_request[-1]["content"])

        # Verify tool messages fed back to the model on subsequent requests.
        second_tool_msgs = [m for m in model.seen_messages[1] if m["role"] == "tool"]
        self.assertEqual(1, len(second_tool_msgs))
        self.assertEqual("c1", second_tool_msgs[0]["tool_call_id"])
        self.assertEqual("list_invoices", second_tool_msgs[0]["name"])
        list_payload = json.loads(second_tool_msgs[0]["content"])
        self.assertTrue(list_payload["ok"])
        self.assertEqual(["INV-2", "INV-3"], [r["inv_id"] for r in list_payload["data"]])

        third_tool_msgs = [m for m in model.seen_messages[2] if m["role"] == "tool"]
        # seen_messages[2] retains all earlier tool messages; verify the latest two match c2 and c3.
        self.assertEqual(3, len(third_tool_msgs))
        match_msg, doc_msg = third_tool_msgs[1], third_tool_msgs[2]
        self.assertEqual("c2", match_msg["tool_call_id"])
        self.assertEqual("match_invoice", match_msg["name"])
        match_payload = json.loads(match_msg["content"])
        self.assertTrue(match_payload["ok"])
        self.assertEqual("INV-2", match_payload["data"]["inv_id"])
        self.assertEqual("blocked", match_payload["data"]["status"])
        self.assertEqual(80, match_payload["data"]["gaps"][0]["expected"])
        self.assertEqual(100, match_payload["data"]["gaps"][0]["actual"])

        self.assertEqual("c3", doc_msg["tool_call_id"])
        self.assertEqual("get_document", doc_msg["name"])
        doc_payload = json.loads(doc_msg["content"])
        self.assertTrue(doc_payload["ok"])
        self.assertEqual("GR-2", doc_payload["data"]["gr_id"])
        self.assertEqual(80, doc_payload["data"]["qty_received"])

    def test_two_gaps_preserved_with_values(self) -> None:
        model = ScriptedModel([
            AssistantMessage(
                role="assistant",
                tool_calls=[_tool_call("c1", "match_invoice", {"inv_id": "INV-3"})],
            ),
            AssistantMessage(
                role="assistant",
                content=(
                    "INV-3 is blocked with 2 gaps: "
                    "quantity_excess (billed 100 vs received 80 items) and "
                    "price_variance (billed 1050 vs ordered 1000 ILS_minor)."
                ),
            ),
        ])

        result = run_turn(
            settings=self.settings,
            tools=self.tools,
            message="Check INV-3",
            complete_fn=model,
        )

        self.assertTrue(result.ok)
        self.assertEqual(2, result.data.model_requests)
        gaps = result.data.matches[0].gaps
        self.assertEqual(["quantity_excess", "price_variance"], [g.kind for g in gaps])
        self.assertEqual([(80, 100), (1000, 1050)], [(g.expected, g.actual) for g in gaps])
        for token in ("100", "80", "1050", "1000"):
            self.assertIn(token, result.data.text)

    def test_step_limit_enforced(self) -> None:
        model = ScriptedModel([
            AssistantMessage(
                role="assistant",
                tool_calls=[_tool_call("c1", "match_invoice", {"inv_id": "INV-2"})],
            ),
            AssistantMessage(
                role="assistant",
                tool_calls=[_tool_call("c2", "match_invoice", {"inv_id": "INV-3"})],
            ),
        ])

        result = run_turn(
            settings=self.settings,
            tools=self.tools,
            message="Loop forever",
            max_steps=2,
            complete_fn=model,
        )

        self.assertFalse(result.ok)
        self.assertEqual("step_limit", result.error.code)
        self.assertEqual(2, result.model_requests)
        self.assertEqual(1, len(result.trace))
        self.assertEqual("INV-2", result.trace[0].args.inv_id)
        self.assertEqual(["INV-2"], [c.inv_id for c in self.tools.match_calls])
        self.assertGreaterEqual(DEFAULT_MAX_STEPS, 2)

    def test_invalid_arguments_and_write_tool_blocked(self) -> None:
        model = ScriptedModel([
            AssistantMessage(
                role="assistant",
                tool_calls=[
                    _tool_call("bad-json", "match_invoice", "{not-json"),
                    _tool_call("write-attempt", "record_decision", {"inv_id": "INV-2"}),
                ],
            ),
            AssistantMessage(
                role="assistant",
                content="I could not call those tools and no decision was recorded.",
            ),
        ])

        result = run_turn(
            settings=self.settings,
            tools=self.tools,
            message="Try invalid and write calls",
            complete_fn=model,
        )

        self.assertTrue(result.ok)
        self.assertEqual(2, result.data.model_requests)
        self.assertEqual([], result.data.trace)
        self.assertEqual([], self.tools.record_calls)

        second_request = model.seen_messages[1]
        tool_msgs = [m for m in second_request if m["role"] == "tool"]
        self.assertEqual(2, len(tool_msgs))
        for msg in tool_msgs:
            payload = json.loads(msg["content"])
            self.assertFalse(payload["ok"])
            self.assertEqual("invalid_input", payload["error"]["code"])

    def test_provider_error_preserves_trace_and_count(self) -> None:
        model = ScriptedModel([
            AssistantMessage(
                role="assistant",
                tool_calls=[_tool_call("c1", "match_invoice", {"inv_id": "INV-2"})],
            ),
            ProviderError(Fault(code="rate_limited", message="Rate limit exceeded.", retryable=True)),
        ])

        result = run_turn(
            settings=self.settings,
            tools=self.tools,
            message="Check INV-2",
            complete_fn=model,
        )

        self.assertFalse(result.ok)
        self.assertEqual("rate_limited", result.error.code)
        self.assertEqual(2, result.model_requests)
        self.assertEqual(1, len(result.trace))
        self.assertEqual("match_invoice", result.trace[0].tool)

    def test_filters_date_strings_validate_in_strict_mode(self) -> None:
        model = ScriptedModel([
            AssistantMessage(
                role="assistant",
                tool_calls=[
                    _tool_call(
                        "c1",
                        "list_invoices",
                        {"from_date": "2026-11-01", "to_date": "2026-12-31"},
                    ),
                ],
            ),
            AssistantMessage(role="assistant", content="Found 2 blocked invoices."),
        ])

        result = run_turn(
            settings=self.settings,
            tools=self.tools,
            message="List invoices in late 2026",
            complete_fn=model,
        )

        self.assertTrue(result.ok)
        self.assertEqual(2, len(result.data.rows))

    def test_list_invoices_empty_arguments_normalized(self) -> None:
        model = ScriptedModel([
            AssistantMessage(
                role="assistant",
                tool_calls=[
                    _tool_call("c1", "list_invoices", ""),
                    _tool_call("c2", "list_invoices", "   "),
                ],
            ),
            AssistantMessage(role="assistant", content="Listed all invoices."),
        ])

        result = run_turn(
            settings=self.settings,
            tools=self.tools,
            message="List all invoices",
            complete_fn=model,
        )

        self.assertTrue(result.ok)
        self.assertEqual(2, len(result.data.trace))
        for call in result.data.trace:
            self.assertEqual("list_invoices", call.tool)
            self.assertEqual(Filters(), call.args)
            self.assertTrue(call.result.ok)
        self.assertEqual([r.inv_id for r in self.tools._rows], [r.inv_id for r in result.data.rows])

    def test_validation_error_includes_argument_location(self) -> None:
        model = ScriptedModel([
            AssistantMessage(
                role="assistant",
                tool_calls=[
                    _tool_call("bad-loc", "get_document", {"doc_type": "unknown", "doc_id": "X-1"}),
                ],
            ),
            AssistantMessage(role="assistant", content="Invalid document type."),
        ])

        result = run_turn(
            settings=self.settings,
            tools=self.tools,
            message="Fetch invalid document",
            complete_fn=model,
        )

        self.assertTrue(result.ok)
        self.assertEqual([], result.data.trace)
        tool_msgs = [m for m in model.seen_messages[1] if m["role"] == "tool"]
        self.assertEqual(1, len(tool_msgs))
        payload = json.loads(tool_msgs[0]["content"])
        self.assertFalse(payload["ok"])
        self.assertEqual("invalid_input", payload["error"]["code"])
        self.assertIn("(doc_type)", payload["error"]["message"])

    def test_unexpected_tool_exception_recorded_as_tool_failed(self) -> None:
        class FailingTools(StubTools):
            def list_invoices(self, args: Filters) -> Result[list[Row]]:
                raise RuntimeError("secret internal error detail")

            def get_document(self, args: DocKey) -> Result[Document]:
                raise RuntimeError("secret internal error detail")

            def match_invoice(self, args: InvoiceKey) -> Result[Match]:
                raise RuntimeError("secret internal error detail")

        model = ScriptedModel([
            AssistantMessage(
                role="assistant",
                tool_calls=[
                    _tool_call("c1", "list_invoices", {}),
                    _tool_call("c2", "get_document", {"doc_type": "gr", "doc_id": "GR-2"}),
                    _tool_call("c3", "match_invoice", {"inv_id": "INV-2"}),
                ],
            ),
            AssistantMessage(role="assistant", content="All three tools failed unexpectedly."),
        ])

        result = run_turn(
            settings=self.settings,
            tools=FailingTools(),
            message="Run tools that raise",
            complete_fn=model,
        )

        self.assertTrue(result.ok)
        self.assertEqual(2, result.data.model_requests)
        self.assertEqual(3, len(result.data.trace))
        self.assertEqual([], result.data.rows)
        self.assertEqual([], result.data.matches)
        self.assertEqual([], result.data.documents)
        for call in result.data.trace:
            self.assertFalse(call.result.ok)
            self.assertEqual("tool_failed", call.result.error.code)
            self.assertFalse(call.result.error.retryable)
            self.assertNotIn("secret internal error detail", call.result.error.message)

        tool_msgs = [m for m in model.seen_messages[1] if m["role"] == "tool"]
        self.assertEqual(3, len(tool_msgs))
        for msg in tool_msgs:
            self.assertNotIn("secret internal error detail", msg["content"])
            payload = json.loads(msg["content"])
            self.assertFalse(payload["ok"])
            self.assertEqual("tool_failed", payload["error"]["code"])
            self.assertFalse(payload["error"]["retryable"])

    def test_tool_returning_failed_recorded_in_trace_without_polluting_data(self) -> None:
        model = ScriptedModel([
            AssistantMessage(
                role="assistant",
                tool_calls=[
                    _tool_call("c1", "match_invoice", {"inv_id": "INV-404"}),
                    _tool_call("c2", "get_document", {"doc_type": "gr", "doc_id": "GR-404"}),
                ],
            ),
            AssistantMessage(role="assistant", content="Neither record was found."),
        ])

        result = run_turn(
            settings=self.settings,
            tools=self.tools,
            message="Look up missing records",
            complete_fn=model,
        )

        self.assertTrue(result.ok)
        self.assertEqual(2, len(result.data.trace))
        for call in result.data.trace:
            self.assertFalse(call.result.ok)
            self.assertEqual("not_found", call.result.error.code)
        self.assertEqual([], result.data.rows)
        self.assertEqual([], result.data.matches)
        self.assertEqual([], result.data.documents)

        tool_msgs = [m for m in model.seen_messages[1] if m["role"] == "tool"]
        self.assertEqual(2, len(tool_msgs))
        for msg in tool_msgs:
            payload = json.loads(msg["content"])
            self.assertFalse(payload["ok"])
            self.assertEqual("not_found", payload["error"]["code"])

    def test_valid_json_failing_schema_constraints(self) -> None:
        model = ScriptedModel([
            AssistantMessage(
                role="assistant",
                tool_calls=[
                    _tool_call(
                        "bad-range",
                        "list_invoices",
                        {"from_date": "2026-12-31", "to_date": "2026-11-01"},
                    ),
                    _tool_call(
                        "extra-field",
                        "match_invoice",
                        {"inv_id": "INV-2", "unexpected": True},
                    ),
                ],
            ),
            AssistantMessage(role="assistant", content="Those arguments violated the schema."),
        ])

        result = run_turn(
            settings=self.settings,
            tools=self.tools,
            message="Try schema-invalid JSON arguments",
            complete_fn=model,
        )

        self.assertTrue(result.ok)
        self.assertEqual([], result.data.trace)
        self.assertEqual([], self.tools.match_calls)

        tool_msgs = [m for m in model.seen_messages[1] if m["role"] == "tool"]
        self.assertEqual(2, len(tool_msgs))
        range_payload = json.loads(tool_msgs[0]["content"])
        extra_payload = json.loads(tool_msgs[1]["content"])
        self.assertFalse(range_payload["ok"])
        self.assertEqual("invalid_input", range_payload["error"]["code"])
        self.assertIn("from_date", range_payload["error"]["message"])
        self.assertIn("to_date", range_payload["error"]["message"])
        self.assertFalse(extra_payload["ok"])
        self.assertEqual("invalid_input", extra_payload["error"]["code"])
        self.assertIn("unexpected", extra_payload["error"]["message"])

    def test_empty_assistant_reply_returns_model_unavailable(self) -> None:
        model = ScriptedModel([
            AssistantMessage(
                role="assistant",
                tool_calls=[_tool_call("c1", "match_invoice", {"inv_id": "INV-2"})],
            ),
            AssistantMessage(role="assistant", content="   "),
        ])

        result = run_turn(
            settings=self.settings,
            tools=self.tools,
            message="Check INV-2",
            complete_fn=model,
        )

        self.assertFalse(result.ok)
        self.assertEqual("model_unavailable", result.error.code)
        self.assertTrue(result.error.retryable)
        self.assertEqual(2, result.model_requests)
        self.assertEqual(1, len(result.trace))
        self.assertEqual("match_invoice", result.trace[0].tool)
        self.assertTrue(result.trace[0].result.ok)

    def test_max_steps_must_be_positive(self) -> None:
        with self.assertRaises(ValueError):
            run_turn(
                settings=self.settings,
                tools=self.tools,
                message="Hello",
                max_steps=0,
                complete_fn=ScriptedModel([]),
            )


if __name__ == "__main__":
    unittest.main()

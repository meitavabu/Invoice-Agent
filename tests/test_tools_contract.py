"""Contract verification tests for the Tools protocol and reference examples."""
import inspect
import json
import unittest
from pathlib import Path
from typing import get_type_hints

from pydantic import TypeAdapter, ValidationError

from contracts import contract as c

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "contracts" / "examples"


def _load_examples(filename: str) -> list[dict]:
    """Load a JSON array of contract examples from contracts/examples."""
    return json.loads((EXAMPLES_DIR / filename).read_text(encoding="utf-8"))


class ToolsContractTests(unittest.TestCase):
    """Verify the four Tools signatures, reference fixtures, and invariants."""

    def test_tools_protocol_signatures(self):
        """Tools exposes exactly the four expected methods with contract types."""
        members = {
            name: fn
            for name, fn in inspect.getmembers(c.Tools, inspect.isfunction)
            if not name.startswith("_")
        }
        expected = {
            "list_invoices": (c.Filters, c.Result[list[c.Row]]),
            "get_document": (c.DocKey, c.Result[c.Document]),
            "match_invoice": (c.InvoiceKey, c.Result[c.Match]),
            "record_decision": (c.RecordInput, c.Result[c.Recorded]),
        }
        self.assertEqual(set(expected), set(members))
        for name, (expected_arg, expected_ret) in expected.items():
            with self.subTest(method=name):
                hints = get_type_hints(members[name], include_extras=True)
                self.assertEqual(expected_arg, hints["args"])
                self.assertEqual(expected_ret, hints["return"])

        # App shares the read signatures used directly by the UI/evaluation consumers.
        for shared_name in ("list_invoices", "get_document"):
            app_hints = get_type_hints(getattr(c.App, shared_name), include_extras=True)
            tool_hints = get_type_hints(getattr(c.Tools, shared_name), include_extras=True)
            self.assertEqual(tool_hints["args"], app_hints["args"])
            self.assertEqual(tool_hints["return"], app_hints["return"])

    def test_reference_invoices_load_with_expected_types(self):
        """All three reference invoice fixtures validate against contract DTOs."""
        adapters = {
            "Tools.match_invoice": (c.InvoiceKey, c.Result[c.Match]),
            "Tools.get_document": (c.DocKey, c.Result[c.Document]),
            "App.get_document": (c.DocKey, c.Result[c.Document]),
            "App.chat": (c.Turn, c.TurnResult),
        }
        expected_docs = {
            "invoice-1.json": ("INV-1", "matched", []),
            "invoice-2.json": ("INV-2", "blocked", ["quantity_excess"]),
            "invoice-3.json": ("INV-3", "blocked", ["quantity_excess", "price_variance"]),
        }

        for filename, (inv_id, expected_status, expected_gaps) in expected_docs.items():
            with self.subTest(fixture=filename):
                entries = _load_examples(filename)
                for entry in entries:
                    op = entry["operation"]
                    arg_type, ret_type = adapters[op]
                    TypeAdapter(arg_type).validate_json(json.dumps(entry["input"]))
                    TypeAdapter(ret_type).validate_json(json.dumps(entry["output"]))

                match_entry = next(e for e in entries if e["operation"] == "Tools.match_invoice")
                match_res = TypeAdapter(c.Result[c.Match]).validate_json(
                    json.dumps(match_entry["output"])
                )
                self.assertTrue(match_res.ok)
                self.assertIsInstance(match_res.data, c.Match)
                self.assertEqual(inv_id, match_res.data.inv_id)
                self.assertEqual(expected_status, match_res.data.status)
                self.assertEqual(expected_gaps, [gap.kind for gap in match_res.data.gaps])

                chat_entry = next(e for e in entries if e["operation"] == "App.chat")
                chat_res = TypeAdapter(c.TurnResult).validate_json(json.dumps(chat_entry["output"]))
                self.assertTrue(chat_res.ok)
                self.assertEqual(1, len(chat_res.data.matches))
                self.assertEqual(expected_gaps, [g.kind for g in chat_res.data.matches[0].gaps])
                self.assertEqual(3, len(chat_res.data.documents))
                self.assertIsInstance(chat_res.data.documents[0], c.Invoice)
                self.assertIsInstance(chat_res.data.documents[1], c.PurchaseOrder)
                self.assertIsInstance(chat_res.data.documents[2], c.Receipt)

    def test_invoice_3_preserves_price_and_quantity_gaps(self):
        """Reference example 3 preserves both quantity_excess and price_variance together."""
        entries = _load_examples("invoice-3.json")
        match_entry = next(e for e in entries if e["operation"] == "Tools.match_invoice")
        match_res = TypeAdapter(c.Result[c.Match]).validate_json(json.dumps(match_entry["output"]))
        self.assertTrue(match_res.ok)

        gaps_by_kind = {gap.kind: gap for gap in match_res.data.gaps}
        self.assertEqual({"quantity_excess", "price_variance"}, set(gaps_by_kind))

        qty_gap = gaps_by_kind["quantity_excess"]
        self.assertEqual("qty_billed", qty_gap.field)
        self.assertEqual(80, qty_gap.expected)
        self.assertEqual(100, qty_gap.actual)
        self.assertEqual("items", qty_gap.unit)
        self.assertEqual(
            [("invoice", "INV-3"), ("gr", "GR-3")],
            [(src.doc_type, src.doc_id) for src in qty_gap.sources],
        )

        price_gap = gaps_by_kind["price_variance"]
        self.assertEqual("unit_price_minor", price_gap.field)
        self.assertEqual(1000, price_gap.expected)
        self.assertEqual(1050, price_gap.actual)
        self.assertEqual("ILS_minor", price_gap.unit)
        self.assertEqual(
            [("invoice", "INV-3"), ("po", "PO-3")],
            [(src.doc_type, src.doc_id) for src in price_gap.sources],
        )

    def test_list_and_record_tool_examples_load(self):
        """Reference examples for list_invoices and record_decision validate."""
        list_entries = _load_examples("lists.json")
        tool_list = next(e for e in list_entries if e["operation"] == "Tools.list_invoices")
        TypeAdapter(c.Filters).validate_json(json.dumps(tool_list["input"]))
        list_res = TypeAdapter(c.Result[list[c.Row]]).validate_json(json.dumps(tool_list["output"]))
        self.assertTrue(list_res.ok)
        self.assertEqual(["INV-2", "INV-3"], [row.inv_id for row in list_res.data])

        action_entries = _load_examples("actions.json")
        tool_record = next(e for e in action_entries if e["operation"] == "Tools.record_decision")
        TypeAdapter(c.RecordInput).validate_json(json.dumps(tool_record["input"]))
        rec_res = TypeAdapter(c.Result[c.Recorded]).validate_json(json.dumps(tool_record["output"]))
        self.assertTrue(rec_res.ok)
        self.assertIsInstance(rec_res.data, c.Recorded)
        self.assertEqual("DEC-1", rec_res.data.decision_id)

    def test_blocked_with_empty_gaps_is_rejected(self):
        """A Match or Tools.match_invoice output with blocked status and empty gaps fails."""
        invalid_payload = {
            "ok": True,
            "data": {
                "inv_id": "INV-1",
                "status": "blocked",
                "gaps": [],
                "documents": [{"doc_type": "invoice", "doc_id": "INV-1"}],
            },
        }
        with self.assertRaises(ValidationError):
            TypeAdapter(c.Result[c.Match]).validate_json(json.dumps(invalid_payload))

        with self.assertRaises(ValidationError):
            c.Match(
                inv_id="INV-1",
                status="blocked",
                gaps=[],
                documents=[c.DocKey(doc_type="invoice", doc_id="INV-1")],
            )

        rejected = _load_examples("rejected.json")
        blocked_empty = next(
            e
            for e in rejected
            if e["operation"] == "Tools.match_invoice" and e.get("invalid") == "output"
        )
        self.assertEqual("blocked", blocked_empty["output"]["data"]["status"])
        self.assertEqual([], blocked_empty["output"]["data"]["gaps"])
        with self.assertRaises(ValidationError):
            TypeAdapter(c.Result[c.Match]).validate_json(json.dumps(blocked_empty["output"]))

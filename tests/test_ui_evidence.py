"""Tests for the evidence view models and HTML (gaps, side-by-side documents, tool steps)."""
from __future__ import annotations

import json
import unittest
from datetime import date
from pathlib import Path

from pydantic import TypeAdapter

from contracts.contract import Answer, DocKey, Gap, Invoice, Match, PurchaseOrder, Row, TurnResult
from ui.evidence import (
    build_gap_summaries,
    build_match_cards,
    build_rows_table,
    build_trace_entries,
    comparison_html,
    default_reason,
    delta_text,
    fetch_match_documents,
    filter_answer_rows,
    format_ils_minor,
    gaps_html,
    issues_text,
    trace_result_summary,
)
from ui.workspace import FixtureApp

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "contracts" / "examples"


def _load_chat_answer(filename: str) -> Answer:
    entries = json.loads((EXAMPLES_DIR / filename).read_text(encoding="utf-8"))
    for entry in entries:
        if entry.get("operation") == "App.chat":
            res = TypeAdapter(TurnResult).validate_json(json.dumps(entry["output"]))
            assert res.ok
            return res.data
    raise AssertionError(f"No App.chat example in {filename}")


def _cards(answer: Answer):
    match = answer.matches[0]
    documents = fetch_match_documents(FixtureApp(), match)
    return {card.doc_type: card for card in build_match_cards(match, documents)}, match


class EvidenceTests(unittest.TestCase):
    def test_format_ils_minor(self) -> None:
        self.assertEqual("10.50 ₪", format_ils_minor(1050))
        self.assertEqual("0.05 ₪", format_ils_minor(5))

    def test_documents_are_loaded_from_the_app_not_from_the_trace(self) -> None:
        """The view works when the model only called match_invoice."""
        answer = _load_chat_answer("invoice-3.json").model_copy(update={"documents": [], "trace": []})
        cards, _ = _cards(answer)
        self.assertEqual({"po", "gr", "invoice"}, set(cards))
        self.assertTrue(all(not card.missing for card in cards.values()))

    def test_matched_invoice_has_no_highlights(self) -> None:
        cards, match = _cards(_load_chat_answer("invoice-1.json"))
        self.assertTrue(all(not f.highlighted for c in cards.values() for f in c.fields))
        self.assertEqual([], build_gap_summaries([match]))
        self.assertEqual("", gaps_html([]))
        self.assertIn("תואמת", default_reason(match))

    def test_two_gaps_highlight_price_and_quantity(self) -> None:
        cards, match = _cards(_load_chat_answer("invoice-3.json"))
        inv = {f.key: f for f in cards["invoice"].fields}
        po = {f.key: f for f in cards["po"].fields}
        gr = {f.key: f for f in cards["gr"].fields}
        self.assertTrue(inv["qty_billed"].highlighted and inv["unit_price_minor"].highlighted)
        self.assertFalse(inv["supplier"].highlighted)
        self.assertTrue(po["unit_price_minor"].highlighted)
        self.assertTrue(gr["qty_received"].highlighted)

        summaries = {s.kind: s for s in build_gap_summaries([match])}
        self.assertEqual("+0.50 ₪ (+5%)", summaries["price_variance"].delta_text)
        self.assertEqual("2%", summaries["price_variance"].tolerance_text)
        self.assertEqual("+20 (+25%)", summaries["quantity_excess"].delta_text)

        html = gaps_html(list(summaries.values()))
        self.assertIn("הסף המותר", html)
        self.assertIn("10.50 ₪", html)

        table = comparison_html(list(cards.values()))
        self.assertEqual(4, table.count('class="ia-hl"'))  # 2 quantity cells + 2 price cells
        self.assertIn("PO-3", table)
        self.assertIn("GR-3", table)

        reason = default_reason(match)
        self.assertIn("100 יחידות מול 80 יחידות", reason)
        self.assertIn("10.50 ₪ מול 10.00 ₪", reason)

    def test_missing_document_fills_its_column(self) -> None:
        inv = Invoice(doc_type="invoice", inv_id="INV-9", po_id="PO-9", supplier="Alpha", item="SKU-X",
                      qty_billed=50, unit_price_minor=1200, inv_date=date(2026, 12, 2))
        po = PurchaseOrder(doc_type="po", po_id="PO-9", supplier="Alpha", item="SKU-X",
                           qty_ordered=50, unit_price_minor=1200, po_date=date(2026, 11, 25))
        match = Match(
            inv_id="INV-9", status="blocked",
            gaps=[Gap(kind="missing_gr", field="po_id", expected="PO-9", actual=None, unit="id",
                      sources=[DocKey(doc_type="invoice", doc_id="INV-9"), DocKey(doc_type="po", doc_id="PO-9")])],
            documents=[DocKey(doc_type="invoice", doc_id="INV-9"), DocKey(doc_type="po", doc_id="PO-9")],
        )
        cards = {c.doc_type: c for c in build_match_cards(match, [inv, po])}
        self.assertTrue(cards["gr"].missing)
        self.assertIn("PO-9", cards["gr"].missing_reason)
        table = comparison_html(list(cards.values()))
        self.assertIn('class="ia-missing"', table)
        self.assertIn("02.12.2026", table)
        self.assertEqual("", delta_text(match.gaps[0]))

    def test_values_are_escaped(self) -> None:
        inv = Invoice(doc_type="invoice", inv_id="INV-9", po_id="PO-9", supplier="<b>Evil</b>", item="SKU-X",
                      qty_billed=1, unit_price_minor=1, inv_date=date(2026, 12, 2))
        match = Match(inv_id="INV-9", status="matched", gaps=[],
                      documents=[DocKey(doc_type="invoice", doc_id="INV-9")])
        table = comparison_html(build_match_cards(match, [inv]))
        self.assertNotIn("<b>Evil</b>", table)
        self.assertIn("&lt;b&gt;Evil&lt;/b&gt;", table)

    def test_rows_table_shows_reason_then_decision(self) -> None:
        rows = [Row(inv_id="INV-2", supplier="Delta", inv_date=date(2026, 12, 1), status="blocked",
                    issues=["quantity_excess", "price_variance"], total_minor=105000)]
        table = build_rows_table(rows)
        self.assertEqual("INV-2", table[0]["חשבונית"])
        self.assertEqual("סותרת", table[0]["סטטוס"])
        self.assertEqual("כמות, מחיר", table[0]["סיבה / החלטה"])
        self.assertEqual("1050.00 ₪", table[0]["סכום"])
        self.assertEqual("01.12.2026", table[0]["תאריך"])
        decided = build_rows_table(rows, {"INV-2": "⏸️ הושהתה"}, with_date=False)
        self.assertEqual("⏸️ הושהתה", decided[0]["סיבה / החלטה"])
        self.assertNotIn("תאריך", decided[0])
        self.assertEqual("כפולה", issues_text(["duplicate_invoice"]))

    def test_filter_answer_rows_narrows_to_mentioned_invoices(self) -> None:
        rows = [
            Row(inv_id="INV-001", supplier="Alpha", inv_date=date(2026, 12, 1), status="matched"),
            Row(inv_id="INV-005", supplier="Delta", inv_date=date(2026, 12, 1), status="blocked", issues=["duplicate_invoice"]),
            Row(inv_id="INV-006", supplier="Delta", inv_date=date(2026, 12, 1), status="blocked", issues=["duplicate_invoice"]),
            Row(inv_id="INV-050", supplier="Omega", inv_date=date(2026, 12, 1), status="blocked", issues=["missing_po"]),
        ]
        reply = "כפילויות: INV-5/INV\u2011006."
        self.assertEqual(["INV-005", "INV-006"], [row.inv_id for row in filter_answer_rows(rows, reply, "answered")])
        non_matching = "מוזכרות INV-006, INV-00500 ו-PO-005."
        self.assertEqual(["INV-006"], [row.inv_id for row in filter_answer_rows(rows, non_matching, "answered")])

    def test_filter_answer_rows_fallback_and_non_answered_states(self) -> None:
        rows = [
            Row(inv_id="INV-001", supplier="Alpha", inv_date=date(2026, 12, 1), status="matched"),
            Row(inv_id="INV-002", supplier="Delta", inv_date=date(2026, 12, 1), status="blocked", issues=["quantity_excess"]),
        ]
        self.assertEqual(rows, filter_answer_rows(rows, "בסך הכול נמצאו 2 חשבוניות.", "answered"))
        self.assertEqual([], filter_answer_rows(rows, "המידע לא קיים. INV-001", "no_answer"))
        self.assertEqual([], filter_answer_rows(rows, "לאיזו חשבונית הכוונה? INV-001", "clarify"))

    def test_trace_entries_and_summaries(self) -> None:
        answer = _load_chat_answer("invoice-3.json")
        entries = build_trace_entries(answer.trace)
        self.assertEqual("match_invoice", entries[0].tool)
        self.assertEqual({"inv_id": "INV-3"}, entries[0].args)
        self.assertEqual("סותרת, 2 פערים", trace_result_summary(entries[0]))
        self.assertEqual("המסמך נמצא", trace_result_summary(entries[1]))


if __name__ == "__main__":
    unittest.main()

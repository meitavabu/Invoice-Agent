"""Tests for Epic 3 Task 2 evidence, document comparison, and trace view."""
from __future__ import annotations

import json
import unittest
from datetime import date
from pathlib import Path

from pydantic import TypeAdapter
from streamlit.testing.v1 import AppTest

from contracts.contract import (
    Answer,
    DocKey,
    Gap,
    Invoice,
    Match,
    PurchaseOrder,
    Receipt,
    Row,
    TurnResult,
)
from ui.app import _latest_answer
from ui.workspace import FixtureApp
from ui.evidence import (
    build_document_cards,
    build_gap_summaries,
    build_rows_table,
    build_trace_entries,
    format_ils_minor,
)

from ui.workspace import ChatMessage, WorkspaceState

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES_DIR = ROOT / "contracts" / "examples"


def _load_chat_answer(filename: str) -> Answer:
    entries = json.loads((EXAMPLES_DIR / filename).read_text(encoding="utf-8"))
    for entry in entries:
        if entry.get("operation") == "App.chat":
            res = TypeAdapter(TurnResult).validate_json(json.dumps(entry["output"]))
            assert res.ok
            return res.data
    raise AssertionError(f"No App.chat example in {filename}")


def _make_missing_gr_answer() -> Answer:
    inv = Invoice(
        doc_type="invoice",
        inv_id="INV-9",
        po_id="PO-9",
        supplier="Alpha",
        item="SKU-X",
        qty_billed=50,
        unit_price_minor=1200,
        inv_date=date(2026, 12, 2),
    )
    po = PurchaseOrder(
        doc_type="po",
        po_id="PO-9",
        supplier="Alpha",
        item="SKU-X",
        qty_ordered=50,
        unit_price_minor=1200,
        po_date=date(2026, 11, 25),
    )
    match = Match(
        inv_id="INV-9",
        status="blocked",
        gaps=[
            Gap(
                kind="missing_gr",
                field="po_id",
                expected="PO-9",
                actual=None,
                unit="id",
                sources=[
                    DocKey(doc_type="invoice", doc_id="INV-9"),
                    DocKey(doc_type="po", doc_id="PO-9"),
                ],
            )
        ],
        documents=[
            DocKey(doc_type="invoice", doc_id="INV-9"),
            DocKey(doc_type="po", doc_id="PO-9"),
        ],
    )
    return Answer(
        state="answered",
        text="חסרה קבלת סחורה עבור INV-9.",
        rows=[],
        matches=[match],
        documents=[inv, po],
        trace=[],
        model_requests=1,
        pending=None,
    )


class EvidenceUnitTests(unittest.TestCase):
    def test_format_ils_minor(self) -> None:
        self.assertEqual("10.50 ₪", format_ils_minor(1050))
        self.assertEqual("10.00 ₪", format_ils_minor(1000))
        self.assertEqual("0.05 ₪", format_ils_minor(5))
        self.assertEqual("0.00 ₪", format_ils_minor(0))

    def test_valid_matched_invoice_1(self) -> None:
        answer = _load_chat_answer("invoice-1.json")
        cards = build_document_cards(answer)
        self.assertEqual(["invoice", "po", "gr"], [c.doc_type for c in cards])
        self.assertTrue(all(not c.missing for c in cards))
        self.assertTrue(all(not f.highlighted for c in cards for f in c.fields))
        self.assertEqual([], build_gap_summaries(answer.matches))

        trace = build_trace_entries(answer.trace)
        self.assertEqual(4, len(trace))
        self.assertEqual("match_invoice", trace[0].tool)
        self.assertEqual({"inv_id": "INV-1"}, trace[0].args)
        self.assertTrue(trace[0].ok)

    def test_two_gaps_invoice_3_highlights_price_and_quantity(self) -> None:
        answer = _load_chat_answer("invoice-3.json")
        cards = {c.doc_type: c for c in build_document_cards(answer)}

        inv_fields = {f.key: f for f in cards["invoice"].fields}
        self.assertTrue(inv_fields["qty_billed"].highlighted)
        self.assertEqual("100", inv_fields["qty_billed"].value)
        self.assertTrue(inv_fields["unit_price_minor"].highlighted)
        self.assertEqual("10.50 ₪", inv_fields["unit_price_minor"].value)
        self.assertFalse(inv_fields["supplier"].highlighted)

        po_fields = {f.key: f for f in cards["po"].fields}
        self.assertTrue(po_fields["unit_price_minor"].highlighted)
        self.assertEqual("10.00 ₪", po_fields["unit_price_minor"].value)

        gr_fields = {f.key: f for f in cards["gr"].fields}
        self.assertTrue(gr_fields["qty_received"].highlighted)
        self.assertEqual("80", gr_fields["qty_received"].value)

        summaries = build_gap_summaries(answer.matches)
        self.assertEqual(2, len(summaries))
        self.assertEqual({"quantity_excess", "price_variance"}, {s.kind for s in summaries})
        price_summary = next(s for s in summaries if s.kind == "price_variance")
        self.assertEqual("10.00 ₪", price_summary.expected_text)
        self.assertEqual("10.50 ₪", price_summary.actual_text)

    def test_missing_document_indicator(self) -> None:
        answer = _make_missing_gr_answer()
        cards = {c.doc_type: c for c in build_document_cards(answer)}

        self.assertFalse(cards["invoice"].missing)
        self.assertFalse(cards["po"].missing)
        self.assertTrue(cards["gr"].missing)
        self.assertEqual("קבלת סחורה חסרה", cards["gr"].missing_reason)
        inv_fields = {f.key: f for f in cards["invoice"].fields}
        po_fields = {f.key: f for f in cards["po"].fields}
        self.assertTrue(inv_fields["po_id"].highlighted)
        self.assertTrue(po_fields["po_id"].highlighted)

    def test_rows_table_mapping(self) -> None:
        rows = [
            Row(inv_id="INV-2", supplier="Delta", inv_date=date(2026, 12, 1), status="blocked"),
        ]
        table = build_rows_table(rows)
        self.assertEqual(1, len(table))
        self.assertEqual("INV-2", table[0]["מזהה חשבונית"])
        self.assertEqual("חסומה", table[0]["סטטוס"])

    def test_latest_answer_returns_none_after_failed_turn(self) -> None:
        answer = _load_chat_answer("invoice-1.json")
        state = WorkspaceState(
            session_id="sess-1",
            models=[],
            selected_model_id="demo",
            messages=[
                ChatMessage(role="user", text="בדוק את INV-1"),
                ChatMessage(role="assistant", text=answer.text, answer=answer),
                ChatMessage(role="user", text="בדוק את INV-999"),
                ChatMessage(role="assistant", text="שגיאה", answer=None),
            ],
        )
        self.assertIsNone(_latest_answer(state))

    def test_multiple_documents_of_same_type_are_all_kept(self) -> None:
        inv = Invoice(
            doc_type="invoice",
            inv_id="INV-10",
            po_id="PO-10",
            supplier="Alpha",
            item="SKU-X",
            qty_billed=100,
            unit_price_minor=1000,
            inv_date=date(2026, 12, 2),
        )
        po = PurchaseOrder(
            doc_type="po",
            po_id="PO-10",
            supplier="Alpha",
            item="SKU-X",
            qty_ordered=100,
            unit_price_minor=1000,
            po_date=date(2026, 11, 25),
        )
        gr1 = Receipt(
            doc_type="gr",
            gr_id="GR-10A",
            po_id="PO-10",
            item="SKU-X",
            qty_received=60,
            gr_date=date(2026, 11, 27),
        )
        gr2 = Receipt(
            doc_type="gr",
            gr_id="GR-10B",
            po_id="PO-10",
            item="SKU-X",
            qty_received=40,
            gr_date=date(2026, 11, 28),
        )
        answer = Answer(
            state="answered",
            text="תואמת.",
            rows=[],
            matches=[
                Match(
                    inv_id="INV-10",
                    status="matched",
                    gaps=[],
                    documents=[
                        DocKey(doc_type="invoice", doc_id="INV-10"),
                        DocKey(doc_type="po", doc_id="PO-10"),
                        DocKey(doc_type="gr", doc_id="GR-10A"),
                        DocKey(doc_type="gr", doc_id="GR-10B"),
                    ],
                )
            ],
            documents=[inv, po, gr1, gr2],
            trace=[],
            model_requests=1,
            pending=None,
        )
        cards = {c.doc_type: c for c in build_document_cards(answer)}
        self.assertEqual(["GR-10A", "GR-10B"], [d.doc_id for d in cards["gr"].documents])

    def test_gap_highlighting_matches_doc_id_not_only_doc_type(self) -> None:
        gr1 = Receipt(
            doc_type="gr",
            gr_id="GR-11A",
            po_id="PO-11",
            item="SKU-X",
            qty_received=50,
            gr_date=date(2026, 11, 27),
        )
        gr2 = Receipt(
            doc_type="gr",
            gr_id="GR-11B",
            po_id="PO-11",
            item="SKU-Y",
            qty_received=50,
            gr_date=date(2026, 11, 28),
        )
        answer = Answer(
            state="answered",
            text="אי-התאמת פריט ב-GR-11B.",
            rows=[],
            matches=[
                Match(
                    inv_id="INV-11",
                    status="blocked",
                    gaps=[
                        Gap(
                            kind="item_mismatch",
                            field="item",
                            expected="SKU-X",
                            actual="SKU-Y",
                            unit="text",
                            sources=[DocKey(doc_type="gr", doc_id="GR-11B")],
                        )
                    ],
                    documents=[
                        DocKey(doc_type="gr", doc_id="GR-11A"),
                        DocKey(doc_type="gr", doc_id="GR-11B"),
                    ],
                )
            ],
            documents=[gr1, gr2],
            trace=[],
            model_requests=1,
            pending=None,
        )
        cards = {c.doc_type: c for c in build_document_cards(answer)}
        gr_entries = {e.doc_id: {f.key: f for f in e.fields} for e in cards["gr"].documents}
        self.assertFalse(gr_entries["GR-11A"]["item"].highlighted)
        self.assertTrue(gr_entries["GR-11B"]["item"].highlighted)


class StreamlitEvidenceTests(unittest.TestCase):
    def test_app_renders_inv3_evidence_and_trace_expander(self) -> None:
        at = AppTest.from_file(str(ROOT / "ui" / "app.py"), default_timeout=15)
        at.session_state["invoice_app"] = FixtureApp()
        at.run()
        self.assertFalse(at.exception)

        inv3_btn = next(b for b in at.button if b.label == "בדוק את INV-3")
        inv3_btn.click().run()
        submit_btn = next(b for b in at.button if "שלח" in b.label)
        submit_btn.click().run()
        self.assertFalse(at.exception)

        markdown_values = [m.value for m in at.markdown]
        self.assertTrue(any("10.50 ₪" in v and "⚠️" in v for v in markdown_values))
        self.assertTrue(any("100" in v and "⚠️" in v for v in markdown_values))
        self.assertTrue(any("80" in v and "⚠️" in v for v in markdown_values))

        self.assertGreaterEqual(len(at.expander), 1)
        trace_expander = at.expander[0]
        expander_md = [m.value for m in trace_expander.markdown]
        self.assertTrue(any("match_invoice" in v for v in expander_md))
        self.assertTrue(any("get_document" in v for v in expander_md))
        self.assertGreaterEqual(len(trace_expander.json), 2)

    def test_app_renders_blocked_rows_table(self) -> None:
        at = AppTest.from_file(str(ROOT / "ui" / "app.py"), default_timeout=15)
        at.session_state["invoice_app"] = FixtureApp()
        at.run()
        self.assertFalse(at.exception)

        blocked_btn = next(b for b in at.button if "חסומות" in b.label)
        blocked_btn.click().run()
        submit_btn = next(b for b in at.button if "שלח" in b.label)
        submit_btn.click().run()
        self.assertFalse(at.exception)

        # Workspace table + evidence rows table
        self.assertEqual(2, len(at.dataframe))

    def test_render_evidence_missing_document_and_matched_states(self) -> None:
        def _run_missing_gr() -> None:
            from tests.test_ui_evidence import _make_missing_gr_answer
            from ui.evidence import render_evidence

            render_evidence(_make_missing_gr_answer())

        at_missing = AppTest.from_function(_run_missing_gr, default_timeout=15)
        at_missing.run()
        self.assertFalse(at_missing.exception)
        self.assertTrue(any("קבלת סחורה חסרה" in w.value for w in at_missing.warning))

        def _run_matched() -> None:
            from pathlib import Path
            import json
            from pydantic import TypeAdapter
            from contracts.contract import TurnResult
            from ui.evidence import render_evidence

            entries = json.loads(
                (Path("contracts/examples/invoice-1.json")).read_text(encoding="utf-8")
            )
            ans = next(
                TypeAdapter(TurnResult).validate_json(json.dumps(e["output"])).data
                for e in entries
                if e.get("operation") == "App.chat"
            )
            render_evidence(ans)

        at_matched = AppTest.from_function(_run_matched, default_timeout=15)
        at_matched.run()
        self.assertFalse(at_matched.exception)
        self.assertTrue(any("תואמת" in s.value for s in at_matched.success))
        self.assertEqual(0, len(at_matched.warning))

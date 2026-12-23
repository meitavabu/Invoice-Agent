"""Unit and integration tests for list_invoices and get_document."""
import json
import unittest
from datetime import date
from pathlib import Path

from pydantic import TypeAdapter

from contracts.contract import (
    DocKey,
    Document,
    Filters,
    Gap,
    Invoice,
    InvoiceKey,
    Match,
    PurchaseOrder,
    Receipt,
    Result,
    Row,
    Success,
)
from tools.queries import DocumentQueries, get_document, list_invoices

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "contracts" / "examples"


def _po(po_id: str, *, unit_price_minor: int = 1000) -> PurchaseOrder:
    return PurchaseOrder(
        doc_type="po",
        po_id=po_id,
        supplier="Delta",
        item="SKU-A",
        qty_ordered=100,
        unit_price_minor=unit_price_minor,
        po_date=date(2026, 11, 20),
    )


def _gr(gr_id: str, *, po_id: str, qty_received: int = 100) -> Receipt:
    return Receipt(
        doc_type="gr",
        gr_id=gr_id,
        po_id=po_id,
        item="SKU-A",
        qty_received=qty_received,
        gr_date=date(2026, 11, 30),
    )


def _inv(
    inv_id: str,
    *,
    po_id: str = "PO-1",
    supplier: str = "Delta",
    inv_date: date = date(2026, 12, 1),
    qty_billed: int = 100,
) -> Invoice:
    return Invoice(
        doc_type="invoice",
        inv_id=inv_id,
        po_id=po_id,
        supplier=supplier,
        item="SKU-A",
        qty_billed=qty_billed,
        unit_price_minor=1000,
        inv_date=inv_date,
    )


class QueriesTests(unittest.TestCase):
    """Verify filtering, sorting, document retrieval, and matcher integration."""

    def test_combined_filters_inclusive_dates_sorting_and_empty(self):
        invoices = [
            _inv("INV-10", po_id="PO-10", supplier="Delta", inv_date=date(2026, 12, 5), qty_billed=100),
            _inv("INV-02", po_id="PO-2", supplier="Delta", inv_date=date(2026, 12, 1), qty_billed=120),
            _inv("INV-01", po_id="PO-1", supplier="Delta", inv_date=date(2026, 12, 1), qty_billed=100),
            _inv("INV-03", po_id="PO-3", supplier="Beta", inv_date=date(2026, 12, 1), qty_billed=120),
            _inv("INV-99", po_id="PO-99", supplier="Delta", inv_date=date(2026, 12, 10), qty_billed=100),
        ]
        pos = [_po("PO-1"), _po("PO-2"), _po("PO-3"), _po("PO-10"), _po("PO-99")]
        grs = [
            _gr("GR-1", po_id="PO-1", qty_received=100),
            _gr("GR-2", po_id="PO-2", qty_received=80),
            _gr("GR-10", po_id="PO-10", qty_received=100),
            _gr("GR-99", po_id="PO-99", qty_received=100),
        ]

        queries = DocumentQueries(invoices=invoices, purchase_orders=pos, receipts=grs)

        # Combined filter: supplier (case/whitespace normalized), inclusive date range, status=matched
        res = queries.list_invoices(
            Filters(
                supplier="  delta ",
                from_date=date(2026, 12, 1),
                to_date=date(2026, 12, 5),
                status="matched",
            )
        )
        self.assertTrue(res.ok)
        self.assertEqual(["INV-01", "INV-10"], [row.inv_id for row in res.data])

        # Same date sorts by inv_id ascending
        res_all_dec1 = queries.list_invoices(
            Filters(from_date=date(2026, 12, 1), to_date=date(2026, 12, 1))
        )
        self.assertTrue(res_all_dec1.ok)
        self.assertEqual(["INV-01", "INV-02", "INV-03"], [row.inv_id for row in res_all_dec1.data])

        # A known supplier with no invoice in the range -> empty list
        res_empty = list_invoices(
            Filters(supplier="Beta", from_date=date(2026, 12, 2)),
            invoices=invoices,
            purchase_orders=pos,
            receipts=grs,
        )
        self.assertTrue(res_empty.ok)
        self.assertEqual([], res_empty.data)

    def test_supplier_name_is_resolved_or_reported(self):
        invoices = [
            _inv("INV-01", po_id="PO-1", supplier="Delta", inv_date=date(2026, 12, 1), qty_billed=100),
            _inv("INV-02", po_id="PO-2", supplier="Alpha Logistics", inv_date=date(2026, 12, 1), qty_billed=120),
            _inv("INV-03", po_id="PO-3", supplier="Alpha Office", inv_date=date(2026, 12, 2), qty_billed=100),
        ]
        pos = [_po("PO-1"), _po("PO-2"), _po("PO-3")]
        grs = [
            _gr("GR-1", po_id="PO-1", qty_received=100),
            _gr("GR-2", po_id="PO-2", qty_received=80),
            _gr("GR-3", po_id="PO-3", qty_received=100),
        ]
        queries = DocumentQueries(invoices=invoices, purchase_orders=pos, receipts=grs)

        # Suffix, punctuation and a one-letter typo all resolve to the same supplier.
        for written in ("Delta Ltd.", "DELTA", "Dellta", 'דלתא בע"מ Delta'):
            with self.subTest(written=written):
                res = queries.list_invoices(Filters(supplier=written))
                self.assertTrue(res.ok)
                self.assertEqual(["INV-01"], [row.inv_id for row in res.data])

        # A partial name that fits exactly one supplier resolves to it.
        res = queries.list_invoices(Filters(supplier="logistics"))
        self.assertTrue(res.ok)
        self.assertEqual(["Alpha Logistics"], [row.supplier for row in res.data])

        # A partial name that fits two suppliers is reported, with the candidates.
        ambiguous = queries.list_invoices(Filters(supplier="Alpha"))
        self.assertFalse(ambiguous.ok)
        self.assertEqual("invalid_input", ambiguous.error.code)
        self.assertIn("Alpha Logistics", ambiguous.error.message)
        self.assertIn("Alpha Office", ambiguous.error.message)

        # An unknown supplier is an error that lists the known names, not an empty list.
        unknown = queries.list_invoices(Filters(supplier="NonExistent"))
        self.assertFalse(unknown.ok)
        self.assertEqual("not_found", unknown.error.code)
        self.assertIn("Delta", unknown.error.message)

    def test_supplier_with_only_legal_suffixes_does_not_match_unrelated_queries(self):
        invoices = [
            _inv("INV-01", po_id="PO-1", supplier="Delta", inv_date=date(2026, 12, 1), qty_billed=100),
            _inv("INV-02", po_id="PO-2", supplier="Company Ltd.", inv_date=date(2026, 12, 1), qty_billed=100),
            _inv("INV-03", po_id="PO-3", supplier="Co.", inv_date=date(2026, 12, 2), qty_billed=100),
        ]
        pos = [_po("PO-1"), _po("PO-2"), _po("PO-3")]
        grs = [
            _gr("GR-1", po_id="PO-1", qty_received=100),
            _gr("GR-2", po_id="PO-2", qty_received=100),
            _gr("GR-3", po_id="PO-3", qty_received=100),
        ]
        queries = DocumentQueries(invoices=invoices, purchase_orders=pos, receipts=grs)

        unknown = queries.list_invoices(Filters(supplier="NonExistent"))
        self.assertFalse(unknown.ok)
        self.assertEqual("not_found", unknown.error.code)

        fuzzy = queries.list_invoices(Filters(supplier="Dellta"))
        self.assertTrue(fuzzy.ok)
        self.assertEqual(["INV-01"], [row.inv_id for row in fuzzy.data])

    def test_rows_carry_issue_kinds_and_total(self):
        invoices = [
            _inv("INV-01", po_id="PO-1", supplier="Delta", inv_date=date(2026, 12, 1), qty_billed=100),
            _inv("INV-02", po_id="PO-2", supplier="Delta", inv_date=date(2026, 12, 1), qty_billed=120),
        ]
        pos = [_po("PO-1"), _po("PO-2")]
        grs = [_gr("GR-1", po_id="PO-1", qty_received=100), _gr("GR-2", po_id="PO-2", qty_received=80)]
        rows = DocumentQueries(invoices=invoices, purchase_orders=pos, receipts=grs).list_invoices(Filters()).data
        by_id = {row.inv_id: row for row in rows}
        self.assertEqual([], by_id["INV-01"].issues)
        self.assertEqual(["quantity_excess"], by_id["INV-02"].issues)
        self.assertEqual(
            invoices[1].qty_billed * invoices[1].unit_price_minor, by_id["INV-02"].total_minor
        )

    def test_injected_match_result_controls_row_status(self):
        invoices = [_inv("INV-1"), _inv("INV-2")]

        def fake_match(key: InvoiceKey) -> Result[Match]:
            if key.inv_id == "INV-2":
                return Success(
                    ok=True,
                    data=Match(
                        inv_id="INV-2",
                        status="blocked",
                        gaps=[
                            Gap(
                                kind="missing_po",
                                field="po_id",
                                expected="PO-1",
                                actual=None,
                                unit="id",
                                sources=[DocKey(doc_type="invoice", doc_id="INV-2")],
                            )
                        ],
                        documents=[DocKey(doc_type="invoice", doc_id="INV-2")],
                    ),
                )
            return Success(
                ok=True,
                data=Match(
                    inv_id=key.inv_id,
                    status="matched",
                    gaps=[],
                    documents=[DocKey(doc_type="invoice", doc_id=key.inv_id)],
                ),
            )

        queries = DocumentQueries(invoices=invoices, purchase_orders=[], receipts=[], match_fn=fake_match)
        res = queries.list_invoices(Filters())
        self.assertTrue(res.ok)
        self.assertEqual([("INV-1", "matched"), ("INV-2", "blocked")], [(r.inv_id, r.status) for r in res.data])

    def test_get_document_all_types_and_not_found(self):
        inv = _inv("INV-1")
        po = _po("PO-1")
        gr = _gr("GR-1", po_id="PO-1")
        queries = DocumentQueries(invoices=[inv], purchase_orders=[po], receipts=[gr])

        for doc_type, doc_id, expected in [("invoice", "INV-1", inv), ("po", "PO-1", po), ("gr", "GR-1", gr)]:
            with self.subTest(doc_type=doc_type):
                res = queries.get_document(DocKey(doc_type=doc_type, doc_id=doc_id))
                self.assertTrue(res.ok)
                self.assertEqual(expected, res.data)

        missing = get_document(
            DocKey(doc_type="po", doc_id="PO-MISSING"),
            invoices=[inv],
            purchase_orders=[po],
            receipts=[gr],
        )
        self.assertFalse(missing.ok)
        self.assertEqual("not_found", missing.error.code)

    def test_reference_examples_and_matching_integration(self):
        all_invs: list[Invoice] = []
        all_pos: list[PurchaseOrder] = []
        all_grs: list[Receipt] = []
        doc_examples: list[dict] = []

        for idx in (1, 2, 3):
            entries = json.loads((EXAMPLES_DIR / f"invoice-{idx}.json").read_text(encoding="utf-8"))
            chat_out = next(e["output"]["data"] for e in entries if e["operation"] == "App.chat")
            docs = TypeAdapter(list[Document]).validate_json(json.dumps(chat_out["documents"]))
            for doc in docs:
                if isinstance(doc, Invoice):
                    all_invs.append(doc)
                elif isinstance(doc, PurchaseOrder):
                    all_pos.append(doc)
                elif isinstance(doc, Receipt):
                    all_grs.append(doc)
            doc_examples.extend(e for e in entries if e["operation"] == "Tools.get_document")

        queries = DocumentQueries(invoices=all_invs, purchase_orders=all_pos, receipts=all_grs)

        for ex in doc_examples:
            key = TypeAdapter(DocKey).validate_json(json.dumps(ex["input"]))
            expected_doc = TypeAdapter(Result[Document]).validate_json(json.dumps(ex["output"]))
            self.assertEqual(expected_doc, queries.get_document(key))

        list_entries = json.loads((EXAMPLES_DIR / "lists.json").read_text(encoding="utf-8"))
        tool_list_ex = next(e for e in list_entries if e["operation"] == "Tools.list_invoices")
        filters = TypeAdapter(Filters).validate_json(json.dumps(tool_list_ex["input"]))
        expected_rows = TypeAdapter(Result[list[Row]]).validate_json(json.dumps(tool_list_ex["output"]))
        self.assertEqual(expected_rows, queries.list_invoices(filters))

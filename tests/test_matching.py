"""Unit tests for deterministic three-way invoice matching."""
import json
import unittest
from datetime import date
from pathlib import Path

from pydantic import TypeAdapter

from contracts.contract import (
    Invoice,
    InvoiceKey,
    Match,
    PurchaseOrder,
    Receipt,
    Result,
)
from tools.matching import InvoiceMatcher, match_invoice

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "contracts" / "examples"


def _po(
    po_id: str = "PO-1",
    *,
    supplier: str = "Delta",
    item: str = "SKU-A",
    qty_ordered: int = 100,
    unit_price_minor: int = 1000,
) -> PurchaseOrder:
    return PurchaseOrder(
        doc_type="po",
        po_id=po_id,
        supplier=supplier,
        item=item,
        qty_ordered=qty_ordered,
        unit_price_minor=unit_price_minor,
        po_date=date(2026, 11, 20),
    )


def _gr(
    gr_id: str = "GR-1",
    *,
    po_id: str = "PO-1",
    item: str = "SKU-A",
    qty_received: int = 100,
) -> Receipt:
    return Receipt(
        doc_type="gr",
        gr_id=gr_id,
        po_id=po_id,
        item=item,
        qty_received=qty_received,
        gr_date=date(2026, 11, 30),
    )


def _inv(
    inv_id: str = "INV-1",
    *,
    po_id: str = "PO-1",
    supplier: str = "Delta",
    item: str = "SKU-A",
    qty_billed: int = 100,
    unit_price_minor: int = 1000,
) -> Invoice:
    return Invoice(
        doc_type="invoice",
        inv_id=inv_id,
        po_id=po_id,
        supplier=supplier,
        item=item,
        qty_billed=qty_billed,
        unit_price_minor=unit_price_minor,
        inv_date=date(2026, 12, 1),
    )


class MatchingTests(unittest.TestCase):
    """Verify match_invoice rules, tolerances, and edge cases."""

    def test_gaps_carry_tool_computed_deltas(self):
        """The tool, not the model, reports the difference and its percentage."""
        res = match_invoice(
            InvoiceKey(inv_id="INV-1"),
            invoices=[_inv(qty_billed=100, unit_price_minor=1060)],
            purchase_orders=[_po(unit_price_minor=1000)],
            receipts=[_gr(qty_received=80)],
        )
        self.assertTrue(res.ok)
        gaps = {gap.kind: gap for gap in res.data.gaps}
        qty, price = gaps["quantity_excess"], gaps["price_variance"]
        self.assertEqual((20, 25.0, None), (qty.delta, qty.delta_pct, qty.tolerance_pct))
        self.assertEqual((60, 6.0, 2.0), (price.delta, price.delta_pct, price.tolerance_pct))

        cheaper = match_invoice(
            InvoiceKey(inv_id="INV-1"),
            invoices=[_inv(unit_price_minor=940)],
            purchase_orders=[_po(unit_price_minor=1000)],
            receipts=[_gr(qty_received=100)],
        )
        self.assertEqual((-60, -6.0), (cheaper.data.gaps[0].delta, cheaper.data.gaps[0].delta_pct))

    def test_price_tolerance_boundaries(self):
        for price, expected_status in [(980, "matched"), (1020, "matched"), (979, "blocked"), (1021, "blocked")]:
            with self.subTest(unit_price_minor=price):
                res = match_invoice(
                    InvoiceKey(inv_id="INV-1"),
                    invoices=[_inv(unit_price_minor=price)],
                    purchase_orders=[_po(unit_price_minor=1000)],
                    receipts=[_gr(qty_received=100)],
                )
                self.assertTrue(res.ok)
                self.assertEqual(expected_status, res.data.status)
                if expected_status == "blocked":
                    self.assertEqual(1, len(res.data.gaps))
                    gap = res.data.gaps[0]
                    self.assertEqual("price_variance", gap.kind)
                    self.assertEqual(1000, gap.expected)
                    self.assertEqual(price, gap.actual)
                    self.assertEqual("ILS_minor", gap.unit)

        zero_res = match_invoice(
            InvoiceKey(inv_id="INV-Z"),
            invoices=[_inv(inv_id="INV-Z", unit_price_minor=1)],
            purchase_orders=[_po(unit_price_minor=0)],
            receipts=[_gr()],
        )
        self.assertTrue(zero_res.ok)
        self.assertEqual("blocked", zero_res.data.status)
        self.assertEqual("price_variance", zero_res.data.gaps[0].kind)

    def test_multiple_receipts_accumulate(self):
        matcher_ok = InvoiceMatcher(
            invoices=[_inv(qty_billed=100)],
            purchase_orders=[_po(qty_ordered=100)],
            receipts=[_gr("GR-1", qty_received=60), _gr("GR-2", qty_received=40)],
        )
        res_ok = matcher_ok.match_invoice(InvoiceKey(inv_id="INV-1"))
        self.assertTrue(res_ok.ok)
        self.assertEqual("matched", res_ok.data.status)
        self.assertEqual([], res_ok.data.gaps)

        matcher_short = InvoiceMatcher(
            invoices=[_inv(qty_billed=100)],
            purchase_orders=[_po(qty_ordered=100)],
            receipts=[_gr("GR-1", qty_received=50), _gr("GR-2", qty_received=30)],
        )
        res_short = matcher_short.match_invoice(InvoiceKey(inv_id="INV-1"))
        self.assertTrue(res_short.ok)
        self.assertEqual("blocked", res_short.data.status)
        gap = res_short.data.gaps[0]
        self.assertEqual("quantity_excess", gap.kind)
        self.assertEqual(80, gap.expected)
        self.assertEqual(100, gap.actual)
        self.assertEqual(
            [("invoice", "INV-1"), ("gr", "GR-1"), ("gr", "GR-2")],
            [(s.doc_type, s.doc_id) for s in gap.sources],
        )

    def test_duplicate_receipts_deduplicated_by_gr_id(self):
        res = match_invoice(
            InvoiceKey(inv_id="INV-1"),
            invoices=[_inv(qty_billed=100)],
            purchase_orders=[_po(qty_ordered=100)],
            receipts=[_gr("GR-1", qty_received=80), _gr("GR-1", qty_received=80)],
        )
        self.assertTrue(res.ok)
        self.assertEqual("blocked", res.data.status)
        self.assertEqual(1, len(res.data.gaps))
        gap = res.data.gaps[0]
        self.assertEqual("quantity_excess", gap.kind)
        self.assertEqual(80, gap.expected)
        self.assertEqual(100, gap.actual)
        self.assertEqual(
            [("invoice", "INV-1"), ("gr", "GR-1")],
            [(s.doc_type, s.doc_id) for s in gap.sources],
        )
        self.assertEqual(
            [("invoice", "INV-1"), ("po", "PO-1"), ("gr", "GR-1")],
            [(d.doc_type, d.doc_id) for d in res.data.documents],
        )

    def test_billing_100_vs_received_80_and_missing_po_and_not_found(self):
        res_qty = match_invoice(
            InvoiceKey(inv_id="INV-2"),
            invoices=[_inv(inv_id="INV-2", po_id="PO-2", qty_billed=100)],
            purchase_orders=[_po(po_id="PO-2", qty_ordered=100)],
            receipts=[_gr(gr_id="GR-2", po_id="PO-2", qty_received=80)],
        )
        self.assertTrue(res_qty.ok)
        self.assertEqual("blocked", res_qty.data.status)
        self.assertEqual(80, res_qty.data.gaps[0].expected)
        self.assertEqual(100, res_qty.data.gaps[0].actual)

        res_missing_po = match_invoice(
            InvoiceKey(inv_id="INV-MISS"),
            invoices=[_inv(inv_id="INV-MISS", po_id="PO-999")],
            purchase_orders=[],
            receipts=[],
        )
        self.assertTrue(res_missing_po.ok)
        self.assertEqual("blocked", res_missing_po.data.status)
        self.assertEqual(["missing_po"], [g.kind for g in res_missing_po.data.gaps])
        self.assertEqual("PO-999", res_missing_po.data.gaps[0].expected)
        self.assertIsNone(res_missing_po.data.gaps[0].actual)

        res_not_found = match_invoice(
            InvoiceKey(inv_id="INV-DOES-NOT-EXIST"),
            invoices=[_inv()],
            purchase_orders=[_po()],
            receipts=[_gr()],
        )
        self.assertFalse(res_not_found.ok)
        self.assertEqual("not_found", res_not_found.error.code)

    def test_duplicate_invoice_item_mismatch_missing_gr_and_multiple_gaps(self):
        # Duplicate invoices (with whitespace/case variance in supplier name)
        dup_matcher = InvoiceMatcher(
            invoices=[
                _inv("INV-A", supplier="Delta", po_id="PO-1", qty_billed=100, unit_price_minor=1000),
                _inv("INV-B", supplier="  delta ", po_id="PO-1", qty_billed=100, unit_price_minor=1000),
            ],
            purchase_orders=[_po("PO-1")],
            receipts=[_gr("GR-1", po_id="PO-1")],
        )
        for inv_id, other_id in [("INV-A", "INV-B"), ("INV-B", "INV-A")]:
            res = dup_matcher.match_invoice(InvoiceKey(inv_id=inv_id))
            self.assertTrue(res.ok)
            self.assertEqual("blocked", res.data.status)
            self.assertEqual(["duplicate_invoice"], [g.kind for g in res.data.gaps])
            self.assertEqual(other_id, res.data.gaps[0].actual)
            self.assertIsNone(res.data.gaps[0].expected)

        # Missing GR does not assume 0 received (reports missing_gr, not quantity_excess)
        res_no_gr = match_invoice(
            InvoiceKey(inv_id="INV-NOGR"),
            invoices=[_inv("INV-NOGR", po_id="PO-1")],
            purchase_orders=[_po("PO-1")],
            receipts=[],
        )
        self.assertTrue(res_no_gr.ok)
        self.assertEqual(["missing_gr"], [g.kind for g in res_no_gr.data.gaps])

        # Item mismatch + price variance + quantity excess together
        res_multi = match_invoice(
            InvoiceKey(inv_id="INV-MULTI"),
            invoices=[_inv("INV-MULTI", po_id="PO-1", item="SKU-B", qty_billed=100, unit_price_minor=1050)],
            purchase_orders=[_po("PO-1", item="SKU-A", qty_ordered=100, unit_price_minor=1000)],
            receipts=[_gr("GR-1", po_id="PO-1", item="SKU-A", qty_received=80)],
        )
        self.assertTrue(res_multi.ok)
        self.assertEqual("blocked", res_multi.data.status)
        self.assertEqual(
            ["quantity_excess", "price_variance", "item_mismatch"],
            [g.kind for g in res_multi.data.gaps],
        )

    def test_mismatched_item_receipts(self):
        # All GRs mismatch PO item -> report missing_gr + item_mismatch (no quantity_excess)
        res_all_mismatch = match_invoice(
            InvoiceKey(inv_id="INV-1"),
            invoices=[_inv("INV-1", po_id="PO-1", item="SKU-A", qty_billed=100)],
            purchase_orders=[_po("PO-1", item="SKU-A")],
            receipts=[_gr("GR-1", po_id="PO-1", item="SKU-B", qty_received=100)],
        )
        self.assertTrue(res_all_mismatch.ok)
        self.assertEqual("blocked", res_all_mismatch.data.status)
        self.assertEqual(
            ["missing_gr", "item_mismatch"],
            [g.kind for g in res_all_mismatch.data.gaps],
        )
        missing_gr_gap, mismatch_gap = res_all_mismatch.data.gaps
        self.assertEqual("PO-1", missing_gr_gap.expected)
        self.assertIsNone(missing_gr_gap.actual)
        self.assertEqual(
            [("invoice", "INV-1"), ("po", "PO-1")],
            [(s.doc_type, s.doc_id) for s in missing_gr_gap.sources],
        )
        self.assertEqual("SKU-A", mismatch_gap.expected)
        self.assertEqual("SKU-B", mismatch_gap.actual)
        self.assertEqual(
            [("gr", "GR-1"), ("po", "PO-1")],
            [(s.doc_type, s.doc_id) for s in mismatch_gap.sources],
        )
        self.assertEqual(
            [("invoice", "INV-1"), ("po", "PO-1"), ("gr", "GR-1")],
            [(d.doc_type, d.doc_id) for d in res_all_mismatch.data.documents],
        )

        # Mismatched GR alongside a matching GR -> quantity_excess uses matching GR only, no missing_gr
        res_mixed = match_invoice(
            InvoiceKey(inv_id="INV-1"),
            invoices=[_inv("INV-1", po_id="PO-1", item="SKU-A", qty_billed=100)],
            purchase_orders=[_po("PO-1", item="SKU-A")],
            receipts=[
                _gr("GR-1", po_id="PO-1", item="SKU-A", qty_received=80),
                _gr("GR-2", po_id="PO-1", item="SKU-B", qty_received=50),
            ],
        )
        self.assertTrue(res_mixed.ok)
        self.assertEqual("blocked", res_mixed.data.status)
        self.assertEqual(
            ["quantity_excess", "item_mismatch"],
            [g.kind for g in res_mixed.data.gaps],
        )
        qty_gap, gr_mismatch_gap = res_mixed.data.gaps
        self.assertEqual(80, qty_gap.expected)
        self.assertEqual(100, qty_gap.actual)
        self.assertEqual(
            [("invoice", "INV-1"), ("gr", "GR-1")],
            [(s.doc_type, s.doc_id) for s in qty_gap.sources],
        )
        self.assertEqual("SKU-A", gr_mismatch_gap.expected)
        self.assertEqual("SKU-B", gr_mismatch_gap.actual)
        self.assertEqual(
            [("gr", "GR-2"), ("po", "PO-1")],
            [(s.doc_type, s.doc_id) for s in gr_mismatch_gap.sources],
        )
        self.assertEqual(
            [("invoice", "INV-1"), ("po", "PO-1"), ("gr", "GR-1"), ("gr", "GR-2")],
            [(d.doc_type, d.doc_id) for d in res_mixed.data.documents],
        )

    def test_missing_po_with_receipts_and_duplicate_invoice(self):
        # Case 1: missing_po with matching and mismatched GRs
        res_with_grs = match_invoice(
            InvoiceKey(inv_id="INV-MISS"),
            invoices=[_inv(inv_id="INV-MISS", po_id="PO-999", item="SKU-A", qty_billed=100)],
            purchase_orders=[],
            receipts=[
                _gr("GR-1", po_id="PO-999", item="SKU-A", qty_received=80),
                _gr("GR-2", po_id="PO-999", item="SKU-B", qty_received=50),
            ],
        )
        self.assertTrue(res_with_grs.ok)
        self.assertEqual("blocked", res_with_grs.data.status)
        self.assertEqual(
            ["missing_po", "quantity_excess"],
            [g.kind for g in res_with_grs.data.gaps],
        )
        qty_gap = res_with_grs.data.gaps[1]
        self.assertEqual(80, qty_gap.expected)
        self.assertEqual(100, qty_gap.actual)
        self.assertEqual(
            [("invoice", "INV-MISS"), ("gr", "GR-1")],
            [(s.doc_type, s.doc_id) for s in qty_gap.sources],
        )
        self.assertEqual(
            [("invoice", "INV-MISS"), ("gr", "GR-1"), ("gr", "GR-2")],
            [(d.doc_type, d.doc_id) for d in res_with_grs.data.documents],
        )

        # Case 2: missing_po with sufficient matching GR (no quantity_excess)
        res_sufficient_gr = match_invoice(
            InvoiceKey(inv_id="INV-MISS"),
            invoices=[_inv(inv_id="INV-MISS", po_id="PO-999", item="SKU-A", qty_billed=100)],
            purchase_orders=[],
            receipts=[_gr("GR-1", po_id="PO-999", item="SKU-A", qty_received=100)],
        )
        self.assertTrue(res_sufficient_gr.ok)
        self.assertEqual(["missing_po"], [g.kind for g in res_sufficient_gr.data.gaps])
        self.assertEqual(
            [("invoice", "INV-MISS"), ("gr", "GR-1")],
            [(d.doc_type, d.doc_id) for d in res_sufficient_gr.data.documents],
        )

        # Case 3: missing_po with existing GR and duplicate invoice
        res_dup = match_invoice(
            InvoiceKey(inv_id="INV-A"),
            invoices=[
                _inv("INV-A", supplier="Delta", po_id="PO-999", item="SKU-A", qty_billed=100, unit_price_minor=1000),
                _inv("INV-B", supplier="Delta", po_id="PO-999", item="SKU-A", qty_billed=100, unit_price_minor=1000),
            ],
            purchase_orders=[],
            receipts=[_gr("GR-1", po_id="PO-999", item="SKU-A", qty_received=80)],
        )
        self.assertTrue(res_dup.ok)
        self.assertEqual("blocked", res_dup.data.status)
        self.assertEqual(
            ["missing_po", "quantity_excess", "duplicate_invoice"],
            [g.kind for g in res_dup.data.gaps],
        )
        dup_gap = res_dup.data.gaps[2]
        self.assertIsNone(dup_gap.expected)
        self.assertEqual("INV-B", dup_gap.actual)
        self.assertEqual(
            [("invoice", "INV-A"), ("invoice", "INV-B")],
            [(s.doc_type, s.doc_id) for s in dup_gap.sources],
        )
        self.assertEqual(
            [("invoice", "INV-A"), ("gr", "GR-1"), ("invoice", "INV-B")],
            [(d.doc_type, d.doc_id) for d in res_dup.data.documents],
        )

    def test_matches_reference_examples_1_2_3(self):
        for idx in (1, 2, 3):
            with self.subTest(example=idx):
                entries = json.loads((EXAMPLES_DIR / f"invoice-{idx}.json").read_text(encoding="utf-8"))
                chat_out = next(e["output"]["data"] for e in entries if e["operation"] == "App.chat")
                docs = TypeAdapter(list[Invoice | PurchaseOrder | Receipt]).validate_json(
                    json.dumps(chat_out["documents"])
                )
                invs = [d for d in docs if isinstance(d, Invoice)]
                pos = [d for d in docs if isinstance(d, PurchaseOrder)]
                grs = [d for d in docs if isinstance(d, Receipt)]

                expected_match = TypeAdapter(Result[Match]).validate_json(
                    json.dumps(
                        next(e["output"] for e in entries if e["operation"] == "Tools.match_invoice")
                    )
                )
                actual_match = match_invoice(
                    InvoiceKey(inv_id=f"INV-{idx}"),
                    invoices=invs,
                    purchase_orders=pos,
                    receipts=grs,
                )
                self.assertEqual(expected_match, actual_match)

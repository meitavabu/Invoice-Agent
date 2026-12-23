"""Deterministic three-way invoice matching against purchase orders and receipts."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable

from contracts.contract import (
    DocKey,
    Failed,
    Fault,
    Gap,
    Invoice,
    InvoiceKey,
    Match,
    PurchaseOrder,
    Receipt,
    Result,
    Success,
)


def _duplicate_key(invoice: Invoice) -> tuple[str, str, int]:
    """Return the normalized key used to detect duplicate invoices."""
    return (
        invoice.supplier.strip().casefold(),
        invoice.po_id,
        invoice.qty_billed * invoice.unit_price_minor,
    )


PRICE_TOLERANCE_PCT = 2.0


def _pct(delta: int, base: int) -> float | None:
    """Return 100 * delta / base rounded to 2 decimals, or None when base is zero."""
    if base == 0:
        return None
    return round(100 * delta / base, 2)


def _has_price_variance(expected_minor: int, actual_minor: int) -> bool:
    """Return True when price differs beyond the 2% tolerance (or non-zero vs zero)."""
    if expected_minor == 0:
        return actual_minor != 0
    return 100 * abs(actual_minor - expected_minor) > 2 * expected_minor


def _quantity_excess_gap(
    inv: Invoice,
    inv_key: DocKey,
    matching_receipts: list[Receipt],
) -> Gap | None:
    """Return a quantity_excess gap when billed quantity exceeds received quantity."""
    total_received = sum(gr.qty_received for gr in matching_receipts)
    if inv.qty_billed <= total_received:
        return None
    gr_keys = [DocKey(doc_type="gr", doc_id=gr.gr_id) for gr in matching_receipts]
    return Gap(
        kind="quantity_excess",
        field="qty_billed",
        expected=total_received,
        actual=inv.qty_billed,
        unit="items",
        sources=[inv_key, *gr_keys],
        delta=inv.qty_billed - total_received,
        delta_pct=_pct(inv.qty_billed - total_received, total_received),
    )


class InvoiceMatcher:
    """In-memory deterministic matcher indexed over invoices, POs, and receipts."""

    def __init__(
        self,
        invoices: Iterable[Invoice],
        purchase_orders: Iterable[PurchaseOrder],
        receipts: Iterable[Receipt],
    ) -> None:
        self._invoices_by_id: dict[str, Invoice] = {inv.inv_id: inv for inv in invoices}
        self._pos_by_id: dict[str, PurchaseOrder] = {po.po_id: po for po in purchase_orders}
        receipts_by_id: dict[str, Receipt] = {r.gr_id: r for r in receipts}
        self._receipts_by_po: dict[str, list[Receipt]] = defaultdict(list)
        for receipt in sorted(receipts_by_id.values(), key=lambda r: r.gr_id):
            self._receipts_by_po[receipt.po_id].append(receipt)

        self._dup_groups: dict[tuple[str, str, int], list[Invoice]] = defaultdict(list)
        for inv in sorted(self._invoices_by_id.values(), key=lambda i: i.inv_id):
            self._dup_groups[_duplicate_key(inv)].append(inv)

    def match_invoice(self, args: InvoiceKey) -> Result[Match]:
        """Compare an invoice against its PO, goods receipts, and sibling invoices."""
        inv = self._invoices_by_id.get(args.inv_id)
        if inv is None:
            return Failed(
                ok=False,
                error=Fault(
                    code="not_found",
                    message=f"Invoice {args.inv_id} was not found.",
                    retryable=False,
                ),
            )

        inv_key = DocKey(doc_type="invoice", doc_id=inv.inv_id)
        documents: list[DocKey] = [inv_key]
        gaps: list[Gap] = []

        po = self._pos_by_id.get(inv.po_id)
        po_receipts = self._receipts_by_po.get(inv.po_id, [])
        if po is None:
            gaps.append(
                Gap(
                    kind="missing_po",
                    field="po_id",
                    expected=inv.po_id,
                    actual=None,
                    unit="id",
                    sources=[inv_key],
                )
            )
            for gr in po_receipts:
                documents.append(DocKey(doc_type="gr", doc_id=gr.gr_id))
            matching_receipts = [gr for gr in po_receipts if gr.item == inv.item]
            if matching_receipts:
                qty_gap = _quantity_excess_gap(inv, inv_key, matching_receipts)
                if qty_gap is not None:
                    gaps.append(qty_gap)
        else:
            po_key = DocKey(doc_type="po", doc_id=po.po_id)
            documents.append(po_key)

            matching_receipts = [gr for gr in po_receipts if gr.item == po.item]
            for gr in po_receipts:
                documents.append(DocKey(doc_type="gr", doc_id=gr.gr_id))

            if not matching_receipts:
                gaps.append(
                    Gap(
                        kind="missing_gr",
                        field="po_id",
                        expected=po.po_id,
                        actual=None,
                        unit="id",
                        sources=[inv_key, po_key],
                    )
                )
            else:
                qty_gap = _quantity_excess_gap(inv, inv_key, matching_receipts)
                if qty_gap is not None:
                    gaps.append(qty_gap)

            if _has_price_variance(po.unit_price_minor, inv.unit_price_minor):
                gaps.append(
                    Gap(
                        kind="price_variance",
                        field="unit_price_minor",
                        expected=po.unit_price_minor,
                        actual=inv.unit_price_minor,
                        unit="ILS_minor",
                        sources=[inv_key, po_key],
                        delta=inv.unit_price_minor - po.unit_price_minor,
                        delta_pct=_pct(
                            inv.unit_price_minor - po.unit_price_minor, po.unit_price_minor
                        ),
                        tolerance_pct=PRICE_TOLERANCE_PCT,
                    )
                )

            if inv.item != po.item:
                gaps.append(
                    Gap(
                        kind="item_mismatch",
                        field="item",
                        expected=po.item,
                        actual=inv.item,
                        unit="text",
                        sources=[inv_key, po_key],
                    )
                )

            for gr in po_receipts:
                if gr.item != po.item:
                    gr_key = DocKey(doc_type="gr", doc_id=gr.gr_id)
                    gaps.append(
                        Gap(
                            kind="item_mismatch",
                            field="item",
                            expected=po.item,
                            actual=gr.item,
                            unit="text",
                            sources=[gr_key, po_key],
                        )
                    )

        for other in self._dup_groups[_duplicate_key(inv)]:
            if other.inv_id == inv.inv_id:
                continue
            other_key = DocKey(doc_type="invoice", doc_id=other.inv_id)
            documents.append(other_key)
            gaps.append(
                Gap(
                    kind="duplicate_invoice",
                    field="inv_id",
                    expected=None,
                    actual=other.inv_id,
                    unit="id",
                    sources=[inv_key, other_key],
                )
            )

        status = "blocked" if gaps else "matched"
        return Success(
            ok=True,
            data=Match(
                inv_id=inv.inv_id,
                status=status,
                gaps=gaps,
                documents=documents,
            ),
        )


def match_invoice(
    args: InvoiceKey,
    *,
    invoices: Iterable[Invoice],
    purchase_orders: Iterable[PurchaseOrder],
    receipts: Iterable[Receipt],
) -> Result[Match]:
    """Convenience function to match a single invoice against document collections."""
    return InvoiceMatcher(
        invoices=invoices,
        purchase_orders=purchase_orders,
        receipts=receipts,
    ).match_invoice(args)

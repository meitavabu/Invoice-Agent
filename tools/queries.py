"""Read-only document query and invoice listing tools."""
from __future__ import annotations

from collections.abc import Callable, Iterable

from contracts.contract import (
    DocKey,
    Document,
    Failed,
    Fault,
    Filters,
    Invoice,
    InvoiceKey,
    Match,
    PurchaseOrder,
    Receipt,
    Result,
    Row,
    Success,
)
from tools.matching import InvoiceMatcher

MatchFn = Callable[[InvoiceKey], Result[Match]]


class DocumentQueries:
    """In-memory read queries for invoices, purchase orders, and goods receipts."""

    def __init__(
        self,
        invoices: Iterable[Invoice],
        purchase_orders: Iterable[PurchaseOrder],
        receipts: Iterable[Receipt],
        match_fn: MatchFn | None = None,
    ) -> None:
        self._invoices: list[Invoice] = list(invoices)
        self._pos: list[PurchaseOrder] = list(purchase_orders)
        self._receipts: list[Receipt] = list(receipts)

        self._docs_by_type: dict[str, dict[str, Document]] = {
            "invoice": {inv.inv_id: inv for inv in self._invoices},
            "po": {po.po_id: po for po in self._pos},
            "gr": {gr.gr_id: gr for gr in self._receipts},
        }

        if match_fn is None:
            self._match_fn: MatchFn = InvoiceMatcher(
                invoices=self._invoices,
                purchase_orders=self._pos,
                receipts=self._receipts,
            ).match_invoice
        else:
            self._match_fn = match_fn

    def list_invoices(self, args: Filters) -> Result[list[Row]]:
        """Filter invoices and return sorted Rows whose status comes from match_invoice."""
        target_supplier = args.supplier.strip().casefold() if args.supplier is not None else None
        rows: list[Row] = []

        for inv in self._invoices:
            if target_supplier is not None and inv.supplier.strip().casefold() != target_supplier:
                continue
            if args.from_date is not None and inv.inv_date < args.from_date:
                continue
            if args.to_date is not None and inv.inv_date > args.to_date:
                continue

            match_result = self._match_fn(InvoiceKey(inv_id=inv.inv_id))
            if not match_result.ok:
                return match_result

            status = match_result.data.status
            if args.status is not None and status != args.status:
                continue

            rows.append(
                Row(
                    inv_id=inv.inv_id,
                    supplier=inv.supplier,
                    inv_date=inv.inv_date,
                    status=status,
                )
            )

        rows.sort(key=lambda row: (row.inv_date, row.inv_id))
        return Success(ok=True, data=rows)

    def get_document(self, args: DocKey) -> Result[Document]:
        """Fetch an invoice, purchase order, or goods receipt by DocKey."""
        table = self._docs_by_type.get(args.doc_type, {})
        doc = table.get(args.doc_id)
        if doc is None:
            return Failed(
                ok=False,
                error=Fault(
                    code="not_found",
                    message=f"Document {args.doc_type}:{args.doc_id} was not found.",
                    retryable=False,
                ),
            )
        return Success(ok=True, data=doc)


def list_invoices(
    args: Filters,
    *,
    invoices: Iterable[Invoice],
    purchase_orders: Iterable[PurchaseOrder],
    receipts: Iterable[Receipt],
    match_fn: MatchFn | None = None,
) -> Result[list[Row]]:
    """Convenience function to list filtered invoice rows."""
    return DocumentQueries(
        invoices=invoices,
        purchase_orders=purchase_orders,
        receipts=receipts,
        match_fn=match_fn,
    ).list_invoices(args)


def get_document(
    args: DocKey,
    *,
    invoices: Iterable[Invoice],
    purchase_orders: Iterable[PurchaseOrder],
    receipts: Iterable[Receipt],
) -> Result[Document]:
    """Convenience function to fetch a single document."""
    return DocumentQueries(
        invoices=invoices,
        purchase_orders=purchase_orders,
        receipts=receipts,
    ).get_document(args)

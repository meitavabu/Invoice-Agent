"""Read-only document query and invoice listing tools."""
from __future__ import annotations

from collections.abc import Callable, Iterable
from difflib import SequenceMatcher
import re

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

_LEGAL_SUFFIXES = frozenset({"ltd", "inc", "llc", "co", "corp", "company", "בעמ", "בע״מ", 'בע"מ'})
_PUNCT_RE = re.compile(r"[.,'’`\-_/()]+")
_TYPO_RATIO = 0.82


def _supplier_tokens(name: str) -> tuple[str, ...]:
    """Normalize a supplier name: casefold, drop punctuation and legal suffixes."""
    cleaned = _PUNCT_RE.sub(" ", name.casefold())
    return tuple(tok for tok in cleaned.split() if tok not in _LEGAL_SUFFIXES)


def resolve_supplier(query: str, known: Iterable[str]) -> list[str]:
    """Return the known supplier names that `query` refers to.

    An exact match (ignoring case, punctuation and suffixes such as "Ltd") wins.
    Otherwise a name matches when one side's words are contained in the other's
    ("Alpha" -> "Alpha Logistics") or when it is a near-miss spelling ("Dellta").
    The caller decides what to do with zero or several candidates.
    """
    wanted = _supplier_tokens(query)
    if not wanted:
        return []
    names = sorted(set(known))
    exact = [name for name in names if _supplier_tokens(name) == wanted]
    if exact:
        return exact
    candidates: list[str] = []
    for name in names:
        tokens = _supplier_tokens(name)
        if not tokens:
            continue
        contained = set(wanted) <= set(tokens) or set(tokens) <= set(wanted)
        ratio = SequenceMatcher(None, " ".join(wanted), " ".join(tokens)).ratio()
        if contained or ratio >= _TYPO_RATIO:
            candidates.append(name)
    return candidates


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
        """Filter invoices and return sorted Rows whose status comes from match_invoice.

        The supplier filter tolerates small differences in how the name is written.
        An unknown or ambiguous supplier is reported as an error that lists the
        candidates, so the agent can ask the user instead of answering "none found".
        """
        supplier_names: set[str] | None = None
        if args.supplier is not None:
            known = {inv.supplier for inv in self._invoices}
            resolved = resolve_supplier(args.supplier, known)
            if not resolved:
                return Failed(
                    ok=False,
                    error=Fault(
                        code="not_found",
                        message=(
                            f"No supplier matches '{args.supplier}'. "
                            f"Known suppliers: {', '.join(sorted(known)) or 'none'}."
                        ),
                        retryable=False,
                    ),
                )
            if len(resolved) > 1:
                return Failed(
                    ok=False,
                    error=Fault(
                        code="invalid_input",
                        message=(
                            f"Supplier '{args.supplier}' is ambiguous. "
                            f"Candidates: {', '.join(resolved)}. Ask the user which one."
                        ),
                        retryable=False,
                    ),
                )
            supplier_names = set(resolved)

        rows: list[Row] = []
        for inv in self._invoices:
            if supplier_names is not None and inv.supplier not in supplier_names:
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
                    issues=list(dict.fromkeys(gap.kind for gap in match_result.data.gaps)),
                    total_minor=inv.qty_billed * inv.unit_price_minor,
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

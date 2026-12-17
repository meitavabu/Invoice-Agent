"""Evidence, three-document comparison, gap highlighting, and trace view."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import streamlit as st

from contracts.contract import (
    Answer,
    Call,
    DocType,
    Document,
    Gap,
    Invoice,
    Match,
    PurchaseOrder,
    Receipt,
    Row,
)

_DOC_TITLES: dict[DocType, str] = {
    "invoice": "חשבונית (Invoice)",
    "po": "הזמנת רכש (PO)",
    "gr": "קבלת סחורה (GR)",
}

_STATUS_LABELS: dict[str, str] = {
    "matched": "תואמת",
    "blocked": "חסומה",
}

_GAP_LABELS: dict[str, str] = {
    "quantity_excess": "פער כמות",
    "price_variance": "פער מחיר",
    "missing_po": "הזמנת רכש חסרה",
    "missing_gr": "קבלת סחורה חסרה",
    "duplicate_invoice": "חשבונית כפולה",
    "item_mismatch": "אי-התאמת פריט",
}

_QTY_FIELD_BY_DOC: dict[DocType, str] = {
    "invoice": "qty_billed",
    "po": "qty_ordered",
    "gr": "qty_received",
}


@dataclass(frozen=True)
class DocumentField:
    """Single rendered field inside a document comparison card."""

    key: str
    label: str
    value: str
    highlighted: bool = False


@dataclass(frozen=True)
class DocumentEntry:
    """Single rendered document within a comparison column."""

    doc_id: str
    fields: list[DocumentField]


@dataclass(frozen=True)
class DocumentCard:
    """View model for one side-by-side document column."""

    doc_type: DocType
    title: str
    missing: bool
    missing_reason: str | None
    documents: list[DocumentEntry] = field(default_factory=list)

    @property
    def doc_id(self) -> str | None:
        return self.documents[0].doc_id if self.documents else None

    @property
    def fields(self) -> list[DocumentField]:
        return self.documents[0].fields if self.documents else []


@dataclass(frozen=True)
class GapSummary:
    """Human-readable summary of one Match.gaps item."""

    inv_id: str
    kind: str
    label: str
    field: str
    expected_text: str
    actual_text: str
    sources_text: str


@dataclass(frozen=True)
class TraceEntry:
    """Formatted tool call record for the expandable trace panel."""

    tool: str
    args: dict[str, Any]
    ok: bool
    result: dict[str, Any]


def format_ils_minor(amount_minor: int) -> str:
    """Format integer minor units (agorot) as ILS with two decimal places."""
    sign = "-" if amount_minor < 0 else ""
    shekels, agorot = divmod(abs(amount_minor), 100)
    return f"{sign}{shekels}.{agorot:02d} ₪"


def _format_gap_value(value: int | str | None, unit: str) -> str:
    if value is None:
        return "חסר"
    if unit == "ILS_minor" and isinstance(value, int):
        return format_ils_minor(value)
    if unit == "items":
        return f"{value} יחידות"
    return str(value)


def _doc_id(doc: Document) -> str:
    if isinstance(doc, Invoice):
        return doc.inv_id
    if isinstance(doc, PurchaseOrder):
        return doc.po_id
    return doc.gr_id


def highlighted_fields_for_doc(doc_type: DocType, doc_id: str, gaps: list[Gap]) -> set[str]:
    """Return the set of DTO field names on (doc_type, doc_id) that have discrepancies."""
    highlighted: set[str] = set()
    for gap in gaps:
        if not any(src.doc_type == doc_type and src.doc_id == doc_id for src in gap.sources):
            continue
        if gap.kind == "quantity_excess" or gap.field in _QTY_FIELD_BY_DOC.values():
            highlighted.add(_QTY_FIELD_BY_DOC[doc_type])
        else:
            highlighted.add(gap.field)
    return highlighted


def _missing_reasons(
    matches: list[Match], docs_by_type: dict[DocType, list[Document]]
) -> dict[DocType, str]:
    reasons: dict[DocType, str] = {}
    for match in matches:
        for gap in match.gaps:
            if gap.kind == "missing_po":
                reasons["po"] = _GAP_LABELS["missing_po"]
            elif gap.kind == "missing_gr":
                reasons["gr"] = _GAP_LABELS["missing_gr"]
        for ref in match.documents:
            if ref.doc_type not in docs_by_type and ref.doc_type not in reasons:
                reasons[ref.doc_type] = f"מסמך חסר ({ref.doc_id})"

    if docs_by_type or matches:
        for doc_type in ("invoice", "po", "gr"):
            if doc_type not in docs_by_type and doc_type not in reasons:
                reasons[doc_type] = "מסמך חסר"
    return reasons


def _extract_doc_fields(doc: Document, highlighted: set[str]) -> list[DocumentField]:
    if isinstance(doc, Invoice):
        raw_fields = [
            ("inv_id", "מזהה חשבונית", doc.inv_id),
            ("po_id", "מזהה הזמנה", doc.po_id),
            ("supplier", "ספק", doc.supplier),
            ("item", "פריט", doc.item),
            ("qty_billed", "כמות שחויבה", str(doc.qty_billed)),
            ("unit_price_minor", "מחיר ליחידה", format_ils_minor(doc.unit_price_minor)),
            ("inv_date", "תאריך חשבונית", doc.inv_date.isoformat()),
        ]
    elif isinstance(doc, PurchaseOrder):
        raw_fields = [
            ("po_id", "מזהה הזמנה", doc.po_id),
            ("supplier", "ספק", doc.supplier),
            ("item", "פריט", doc.item),
            ("qty_ordered", "כמות שהוזמנה", str(doc.qty_ordered)),
            ("unit_price_minor", "מחיר ליחידה", format_ils_minor(doc.unit_price_minor)),
            ("po_date", "תאריך הזמנה", doc.po_date.isoformat()),
        ]
    else:
        assert isinstance(doc, Receipt)
        raw_fields = [
            ("gr_id", "מזהה קבלה", doc.gr_id),
            ("po_id", "מזהה הזמנה", doc.po_id),
            ("item", "פריט", doc.item),
            ("qty_received", "כמות שהתקבלה", str(doc.qty_received)),
            ("gr_date", "תאריך קבלה", doc.gr_date.isoformat()),
        ]

    return [
        DocumentField(
            key=key,
            label=label,
            value=value,
            highlighted=key in highlighted,
        )
        for key, label, value in raw_fields
    ]


def build_document_cards(answer: Answer) -> list[DocumentCard]:
    """Build three ordered side-by-side document cards from Answer DTO fields."""
    if not answer.documents and not answer.matches:
        return []

    docs_by_type: dict[DocType, list[Document]] = {}
    for doc in answer.documents:
        docs_by_type.setdefault(doc.doc_type, []).append(doc)

    all_gaps = [gap for match in answer.matches for gap in match.gaps]
    missing = _missing_reasons(answer.matches, docs_by_type)

    cards: list[DocumentCard] = []
    for doc_type in ("invoice", "po", "gr"):
        docs = docs_by_type.get(doc_type, [])
        if not docs:
            cards.append(
                DocumentCard(
                    doc_type=doc_type,
                    title=_DOC_TITLES[doc_type],
                    missing=True,
                    missing_reason=missing.get(doc_type, "מסמך חסר"),
                    documents=[],
                )
            )
            continue

        entries = [
            DocumentEntry(
                doc_id=(doc_id := _doc_id(doc)),
                fields=_extract_doc_fields(
                    doc, highlighted_fields_for_doc(doc_type, doc_id, all_gaps)
                ),
            )
            for doc in docs
        ]
        cards.append(
            DocumentCard(
                doc_type=doc_type,
                title=_DOC_TITLES[doc_type],
                missing=False,
                missing_reason=None,
                documents=entries,
            )
        )
    return cards


def build_gap_summaries(matches: list[Match]) -> list[GapSummary]:
    """Build formatted gap summaries from Match DTOs."""
    summaries: list[GapSummary] = []
    for match in matches:
        for gap in match.gaps:
            sources = ", ".join(f"{src.doc_type}:{src.doc_id}" for src in gap.sources)
            summaries.append(
                GapSummary(
                    inv_id=match.inv_id,
                    kind=gap.kind,
                    label=_GAP_LABELS.get(gap.kind, gap.kind),
                    field=gap.field,
                    expected_text=_format_gap_value(gap.expected, gap.unit),
                    actual_text=_format_gap_value(gap.actual, gap.unit),
                    sources_text=sources,
                )
            )
    return summaries


def build_rows_table(rows: list[Row]) -> list[dict[str, str]]:
    """Convert Answer.rows DTOs into table rows."""
    return [
        {
            "מזהה חשבונית": row.inv_id,
            "ספק": row.supplier,
            "תאריך": row.inv_date.isoformat(),
            "סטטוס": _STATUS_LABELS.get(row.status, row.status),
        }
        for row in rows
    ]


def build_trace_entries(trace: list[Call]) -> list[TraceEntry]:
    """Convert Answer.trace Call DTOs into displayable trace entries."""
    return [
        TraceEntry(
            tool=call.tool,
            args=call.args.model_dump(mode="json"),
            ok=call.result.ok,
            result=call.result.model_dump(mode="json"),
        )
        for call in trace
    ]


def render_evidence(answer: Answer) -> None:
    """Render invoice table, match gaps, three-document comparison, and tool trace."""
    has_content = bool(answer.rows or answer.matches or answer.documents or answer.trace)
    if not has_content:
        return

    st.divider()
    st.subheader("ראיות, פערים ומקורות")

    if answer.rows:
        st.markdown("**רשימת חשבוניות**")
        st.dataframe(
            build_rows_table(answer.rows),
            width="stretch",
            hide_index=True,
            key="evidence_rows_table",
        )

    if answer.matches:
        for match in answer.matches:
            status_label = _STATUS_LABELS.get(match.status, match.status)
            if match.status == "matched":
                st.success(f"חשבונית {match.inv_id}: {status_label}")
            else:
                st.error(f"חשבונית {match.inv_id}: {status_label} ({len(match.gaps)} פערים)")

        gap_summaries = build_gap_summaries(answer.matches)
        for summary in gap_summaries:
            st.warning(
                f"**{summary.label}** (`{summary.field}`): "
                f"צפוי {summary.expected_text} | בפועל {summary.actual_text} | "
                f"מקורות: `{summary.sources_text}`"
            )

    cards = build_document_cards(answer)
    if cards:
        st.markdown("**השוואת מסמכים**")
        cols = st.columns(len(cards), gap="medium")
        for idx, card in enumerate(cards):
            with cols[idx]:
                with st.container(border=True):
                    st.markdown(f"**{card.title}**")
                    if card.missing:
                        st.warning(card.missing_reason or "מסמך חסר")
                        continue
                    for doc_idx, entry in enumerate(card.documents):
                        if doc_idx > 0:
                            st.divider()
                        for doc_field in entry.fields:
                            if doc_field.highlighted:
                                st.markdown(
                                    f":orange-background[**{doc_field.label}:** `{doc_field.value}` ⚠️]"
                                )
                            else:
                                st.markdown(f"**{doc_field.label}:** `{doc_field.value}`")

    trace_entries = build_trace_entries(answer.trace)
    if trace_entries:
        with st.expander(f"קריאות כלים ({len(trace_entries)})", expanded=False):
            for idx, entry in enumerate(trace_entries, start=1):
                status_text = "הצליח" if entry.ok else "נכשל"
                st.markdown(f"**{idx}. `{entry.tool}`** ({status_text})")
                st.caption("ארגומנטים:")
                st.json(entry.args)
                st.caption("תוצאה:")
                st.json(entry.result)

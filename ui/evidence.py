"""View models and HTML for evidence: gaps, the three documents side by side, tool steps.

Everything here is pure (no Streamlit calls), so it can be unit-tested directly.
``ui/app.py`` decides where each piece is shown.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from html import escape
import re
from typing import Any

from contracts.contract import (
    Answer,
    App,
    Call,
    DocKey,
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
    "po": "הזמנת רכש",
    "gr": "קבלת טובין",
    "invoice": "חשבונית",
}
# The order the accountant reads them: what was ordered, what arrived, what was billed.
_DOC_ORDER: tuple[DocType, ...] = ("po", "gr", "invoice")

_STATUS_LABELS: dict[str, str] = {
    "matched": "תואמת",
    "blocked": "סותרת",
}

_GAP_LABELS: dict[str, str] = {
    "quantity_excess": "כמות גדולה מהקבלה",
    "price_variance": "מחיר שונה מההזמנה",
    "missing_po": "אין הזמנת רכש",
    "missing_gr": "אין קבלת טובין",
    "duplicate_invoice": "חשבונית כפולה",
    "item_mismatch": "פריט שונה",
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
    delta_text: str = ""
    tolerance_text: str = ""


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


def _pct_text(value: float) -> str:
    return f"{value:+.2f}".rstrip("0").rstrip(".") + "%"


def delta_text(gap: Gap) -> str:
    """Format the difference the tool computed, e.g. '+0.50 ₪ (+5%)'."""
    if gap.delta is None:
        return ""
    if gap.unit == "ILS_minor":
        sign = "+" if gap.delta > 0 else "-" if gap.delta < 0 else ""
        text = f"{sign}{format_ils_minor(abs(gap.delta))}"
    else:
        text = f"{gap.delta:+d}"
    if gap.delta_pct is not None:
        text += f" ({_pct_text(gap.delta_pct)})"
    return text


def tolerance_text(gap: Gap) -> str:
    """Format the allowed deviation, e.g. '2%', or '' when the gap kind has none."""
    if gap.tolerance_pct is None:
        return ""
    return f"{gap.tolerance_pct:.2f}".rstrip("0").rstrip(".") + "%"


_GAP_SHORT_LABELS: dict[str, str] = {
    "quantity_excess": "כמות",
    "price_variance": "מחיר",
    "missing_po": "אין הזמנה",
    "missing_gr": "אין קבלה",
    "duplicate_invoice": "כפולה",
    "item_mismatch": "פריט",
}


def issues_text(kinds: list[str]) -> str:
    """Short Hebrew reason for a table row, from the gap kinds list_invoices returns."""
    return ", ".join(_GAP_SHORT_LABELS.get(kind, kind) for kind in kinds)


def default_reason(match: Match) -> str:
    """A reason for a decision, built only from the tool's match result."""
    if match.status == "matched":
        return "החשבונית תואמת להזמנת הרכש ולקבלת הטובין"
    parts: list[str] = []
    for gap in match.gaps:
        label = _GAP_LABELS.get(gap.kind, gap.kind)
        if gap.kind in ("quantity_excess", "price_variance", "item_mismatch"):
            parts.append(
                f"{label}: {_format_gap_value(gap.actual, gap.unit)} "
                f"מול {_format_gap_value(gap.expected, gap.unit)}"
            )
        elif gap.kind == "duplicate_invoice":
            parts.append(f"{label} של {gap.actual}")
        else:
            parts.append(f"{label} ({gap.expected})")
    return "; ".join(parts)


def fetch_match_documents(
    app: App, match: Match, cache: dict[tuple[str, str], Document] | None = None
) -> list[Document]:
    """Load the documents a match refers to, straight from the App (no model request).

    The agent's own tool calls stay in the trace; this is only for showing the
    documents next to each other, and works whether or not the model fetched them.
    """
    store = cache if cache is not None else {}
    documents: list[Document] = []
    for ref in match.documents:
        key = (ref.doc_type, ref.doc_id)
        if key not in store:
            result = app.get_document(DocKey(doc_type=ref.doc_type, doc_id=ref.doc_id))
            if not result.ok:
                continue
            store[key] = result.data
        documents.append(store[key])
    return documents


def _missing_reason(doc_type: DocType, match: Match) -> str:
    for gap in match.gaps:
        if doc_type == "po" and gap.kind == "missing_po":
            return f"לא נמצאה הזמנת רכש {gap.expected}"
        if doc_type == "gr" and gap.kind == "missing_gr":
            return f"לא נמצאה קבלת טובין להזמנה {gap.expected}"
        if doc_type == "gr" and gap.kind == "missing_po":
            return "אין קבלת טובין, כי ההזמנה לא קיימת"
    return "המסמך לא נמצא"


def _extract_doc_fields(doc: Document, highlighted: set[str]) -> list[DocumentField]:
    if isinstance(doc, Invoice):
        raw_fields = [
            ("inv_id", "מזהה חשבונית", doc.inv_id),
            ("po_id", "מזהה הזמנה", doc.po_id),
            ("supplier", "ספק", doc.supplier),
            ("item", "פריט", doc.item),
            ("qty_billed", "כמות שחויבה", str(doc.qty_billed)),
            ("unit_price_minor", "מחיר ליחידה", format_ils_minor(doc.unit_price_minor)),
            ("inv_date", "תאריך חשבונית", doc.inv_date.strftime("%d.%m.%Y")),
        ]
    elif isinstance(doc, PurchaseOrder):
        raw_fields = [
            ("po_id", "מזהה הזמנה", doc.po_id),
            ("supplier", "ספק", doc.supplier),
            ("item", "פריט", doc.item),
            ("qty_ordered", "כמות שהוזמנה", str(doc.qty_ordered)),
            ("unit_price_minor", "מחיר ליחידה", format_ils_minor(doc.unit_price_minor)),
            ("po_date", "תאריך הזמנה", doc.po_date.strftime("%d.%m.%Y")),
        ]
    else:
        assert isinstance(doc, Receipt)
        raw_fields = [
            ("gr_id", "מזהה קבלה", doc.gr_id),
            ("po_id", "מזהה הזמנה", doc.po_id),
            ("item", "פריט", doc.item),
            ("qty_received", "כמות שהתקבלה", str(doc.qty_received)),
            ("gr_date", "תאריך קבלה", doc.gr_date.strftime("%d.%m.%Y")),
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


def build_match_cards(match: Match, documents: list[Document]) -> list[DocumentCard]:
    """Build the PO / GR / invoice columns for one match, with discrepant fields marked.

    Only the checked invoice appears in the invoice column; a duplicate is named in
    the gaps table instead of being shown as a second invoice.
    """
    docs_by_type: dict[DocType, list[Document]] = {}
    for doc in documents:
        if isinstance(doc, Invoice) and doc.inv_id != match.inv_id:
            continue
        docs_by_type.setdefault(doc.doc_type, []).append(doc)

    cards: list[DocumentCard] = []
    for doc_type in _DOC_ORDER:
        docs = docs_by_type.get(doc_type, [])
        if not docs:
            cards.append(
                DocumentCard(
                    doc_type=doc_type,
                    title=_DOC_TITLES[doc_type],
                    missing=True,
                    missing_reason=_missing_reason(doc_type, match),
                    documents=[],
                )
            )
            continue
        entries = [
            DocumentEntry(
                doc_id=(doc_id := _doc_id(doc)),
                fields=_extract_doc_fields(
                    doc, highlighted_fields_for_doc(doc_type, doc_id, match.gaps)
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
            sources = ", ".join(src.doc_id for src in gap.sources)
            summaries.append(
                GapSummary(
                    inv_id=match.inv_id,
                    kind=gap.kind,
                    label=_GAP_LABELS.get(gap.kind, gap.kind),
                    field=gap.field,
                    expected_text=_format_gap_value(gap.expected, gap.unit),
                    actual_text=_format_gap_value(gap.actual, gap.unit),
                    sources_text=sources,
                    delta_text=delta_text(gap),
                    tolerance_text=tolerance_text(gap),
                )
            )
    return summaries


_HYPHEN_TRANSLATION = dict.fromkeys(map(ord, "\u2010\u2011\u2012\u2013\u2014\u2212\u05be"), "-")
_INV_NUM_RE = re.compile(r"(?<![A-Za-z0-9])INV-0*(\d+)(?![A-Za-z0-9])", re.IGNORECASE)
_EXACT_INV_NUM_RE = re.compile(r"^INV-0*(\d+)$", re.IGNORECASE)


def filter_answer_rows(rows: list[Row], text: str, state: str = "answered") -> list[Row]:
    """Narrow rows rendered under a reply to invoice IDs mentioned in the reply text.

    Non-answered states render no table. When an answered reply names no matching
    invoice IDs (e.g. a summary without individual IDs), all rows are returned.
    """
    if not rows or state != "answered":
        return []
    normalized = text.translate(_HYPHEN_TRANSLATION)
    mentioned_nums = {int(match.group(1)) for match in _INV_NUM_RE.finditer(normalized)}
    matched: list[Row] = []
    for row in rows:
        exact_num = _EXACT_INV_NUM_RE.match(row.inv_id)
        if exact_num and int(exact_num.group(1)) in mentioned_nums:
            matched.append(row)
            continue
        if re.search(rf"(?<![A-Za-z0-9]){re.escape(row.inv_id)}(?![A-Za-z0-9])", normalized, re.IGNORECASE):
            matched.append(row)
    return matched if matched else list(rows)


def build_rows_table(
    rows: list[Row],
    decisions: dict[str, str] | None = None,
    *,
    with_date: bool = True,
) -> list[dict[str, str]]:
    """Convert rows into the invoice table shown to the accountant.

    The last column says why an invoice is blocked, or the decision once one is recorded.
    """
    decided = decisions or {}
    table: list[dict[str, str]] = []
    for row in rows:
        entry = {"חשבונית": row.inv_id, "ספק": row.supplier}
        if with_date:
            entry["תאריך"] = row.inv_date.strftime("%d.%m.%Y")
        entry["סכום"] = format_ils_minor(row.total_minor) if row.total_minor is not None else ""
        entry["סטטוס"] = _STATUS_LABELS.get(row.status, row.status)
        entry["סיבה / החלטה"] = decided.get(row.inv_id) or issues_text(list(row.issues))
        table.append(entry)
    return table


def build_trace_entries(trace: list[Call]) -> list[TraceEntry]:
    """Convert Answer.trace Call DTOs into displayable trace entries."""
    return [
        TraceEntry(
            tool=call.tool,
            args=call.args.model_dump(mode="json", exclude_none=True),
            ok=call.result.ok,
            result=call.result.model_dump(mode="json"),
        )
        for call in trace
    ]


def trace_result_summary(entry: TraceEntry) -> str:
    """One short Hebrew line saying what a tool call returned."""
    if not entry.ok:
        return f"שגיאה: {entry.result['error']['message']}"
    data = entry.result.get("data")
    if entry.tool == "list_invoices":
        return f"{len(data)} חשבוניות"
    if entry.tool == "match_invoice":
        status = _STATUS_LABELS.get(data["status"], data["status"])
        gaps = len(data["gaps"])
        if not gaps:
            return status
        return f"{status}, פער אחד" if gaps == 1 else f"{status}, {gaps} פערים"
    if entry.tool == "get_document":
        return "המסמך נמצא"
    return "הצליח"


# --- HTML -------------------------------------------------------------------------

EVIDENCE_CSS = """
<style>
.ia-badge {display:inline-block; padding:2px 10px; border-radius:999px; font-size:0.82rem;
           font-weight:600; white-space:nowrap;}
.ia-ok {background:#e3f4e8; color:#17643a;}
.ia-bad {background:#fde7e4; color:#a12a1d;}
.ia-match-head {display:flex; align-items:center; gap:10px; margin:6px 0 4px 0; font-weight:700;}
.ia-gaps {margin:0 0 8px 0; padding:0; list-style:none; font-size:0.92rem;}
.ia-gaps li {padding:4px 10px; margin:3px 0; border-radius:8px; background:#fff6dc;
             border-inline-start:4px solid #e8b931; color:#3d3200;}
.ia-gaps .ia-delta {font-weight:700; white-space:nowrap;}
.ia-cmp {width:100%; border-collapse:separate; border-spacing:0; font-size:0.88rem; margin:2px 0 6px 0;
         border:1px solid #d9dee5; border-radius:10px; overflow:hidden; background:#ffffff; color:#1f2733;}
.ia-cmp th, .ia-cmp td {padding:5px 10px; text-align:right; border-bottom:1px solid #edf0f3;}
.ia-cmp tr:last-child td {border-bottom:none;}
.ia-cmp thead th {background:#f4f6f8; font-weight:700; vertical-align:bottom;}
.ia-cmp thead th small {display:block; font-weight:500; color:#5b6470;}
.ia-cmp td.ia-field {color:#5b6470; white-space:nowrap; width:1%;}
.ia-cmp td.ia-hl {background:#fff1c9; font-weight:700; box-shadow:inset 0 0 0 1px #e8b931;}
.ia-cmp td.ia-none {color:#a9b0b8;}
.ia-cmp td.ia-missing {background:#fde7e4; color:#a12a1d; font-weight:600; vertical-align:middle;
                       text-align:center;}
.ia-ltr {direction:ltr; unicode-bidi:isolate; display:inline-block;}
</style>
"""

# Rows of the side-by-side table: label and the document field that feeds each one.
_COMPARISON_ROWS: tuple[tuple[str, frozenset[str]], ...] = (
    ("ספק", frozenset({"supplier"})),
    ("פריט", frozenset({"item"})),
    ("כמות", frozenset({"qty_ordered", "qty_received", "qty_billed"})),
    ("מחיר ליחידה", frozenset({"unit_price_minor"})),
    ("תאריך", frozenset({"po_date", "gr_date", "inv_date"})),
    ("הזמנה מקושרת", frozenset({"po_id"})),
)


def status_badge_html(status: str) -> str:
    css = "ia-ok" if status == "matched" else "ia-bad"
    return f'<span class="ia-badge {css}">{escape(_STATUS_LABELS.get(status, status))}</span>'


def match_header_html(match: Match) -> str:
    """The line above a match: invoice id, status badge and gap count."""
    count = {0: "אין פערים", 1: "פער אחד"}.get(len(match.gaps), f"{len(match.gaps)} פערים")
    return (
        f'<div class="ia-match-head"><span class="ia-ltr">{escape(match.inv_id)}</span>'
        f"{status_badge_html(match.status)}<span>{count}</span></div>"
    )


def _value_html(text: str) -> str:
    """Escape a value; keep IDs, numbers and prices left-to-right inside Hebrew text."""
    if any("\u0590" <= ch <= "\u05ff" for ch in text):
        return escape(text)
    return f'<span class="ia-ltr">{escape(text)}</span>'


def _gap_sentence(item: GapSummary) -> str:
    """One plain Hebrew line for a gap, using only values the tool returned."""
    expected = _value_html(item.expected_text)
    actual = _value_html(item.actual_text)
    if item.kind == "quantity_excess":
        return f"התקבלו {expected}, חויבו {actual}"
    if item.kind == "price_variance":
        return f"בהזמנה {expected}, בחשבונית {actual}"
    if item.kind == "item_mismatch":
        return f"בהזמנה {expected}, במסמך {actual}"
    if item.kind == "duplicate_invoice":
        return f"אותו ספק, אותה הזמנה ואותו סכום כמו {actual}"
    if item.kind == "missing_po":
        return f"ההזמנה {expected} לא קיימת"
    if item.kind == "missing_gr":
        return f"לא נרשמה קבלה להזמנה {expected}"
    return f"צפוי {expected}, בפועל {actual}"


def gaps_html(summaries: list[GapSummary]) -> str:
    """The gaps of a match as short lines: what was expected, what was found, the difference."""
    if not summaries:
        return ""
    items = []
    for item in summaries:
        delta = (
            f' · הפרש <span class="ia-delta ia-ltr">{escape(item.delta_text)}</span>'
            if item.delta_text else ""
        )
        limit = (
            f' · הסף המותר <span class="ia-ltr">{escape(item.tolerance_text)}</span>'
            if item.tolerance_text else ""
        )
        items.append(f"<li><b>{escape(item.label)}:</b> {_gap_sentence(item)}{delta}{limit}</li>")
    return f'<ul class="ia-gaps">{"".join(items)}</ul>'


def comparison_html(cards: list[DocumentCard]) -> str:
    """Purchase order, goods receipt(s) and invoice side by side, one field per row.

    Each document is a column, so the eye compares across a row. Fields that take
    part in a gap are highlighted; a missing document fills its whole column.
    """
    columns: list[tuple[DocumentCard, DocumentEntry | None]] = []
    for card in cards:
        if card.missing:
            columns.append((card, None))
        else:
            columns.extend((card, entry) for entry in card.documents)

    head = "".join(
        f"<th>{escape(card.title)}"
        + (f'<small><span class="ia-ltr">{escape(entry.doc_id)}</span></small>' if entry else "")
        + "</th>"
        for card, entry in columns
    )
    body: list[str] = []
    for row_index, (label, keys) in enumerate(_COMPARISON_ROWS):
        cells: list[str] = []
        for card, entry in columns:
            if entry is None:
                if row_index == 0:
                    cells.append(
                        f'<td class="ia-missing" rowspan="{len(_COMPARISON_ROWS)}">'
                        f"{escape(card.missing_reason or 'המסמך לא נמצא')}</td>"
                    )
                continue
            found = next(
                (
                    f for f in entry.fields
                    if f.key in keys and not (f.key == "po_id" and card.doc_type == "po")
                ),
                None,
            )
            if found is None:
                cells.append('<td class="ia-none">—</td>')
            else:
                css = ' class="ia-hl"' if found.highlighted else ""
                mark = " ⚠" if found.highlighted else ""
                cells.append(f'<td{css}><span class="ia-ltr">{escape(found.value)}</span>{mark}</td>')
        body.append(f'<tr><td class="ia-field">{escape(label)}</td>{"".join(cells)}</tr>')
    return (
        f'<table class="ia-cmp"><thead><tr><th></th>{head}</tr></thead>'
        f"<tbody>{''.join(body)}</tbody></table>"
    )

"""Resolve loosely written document references to the IDs in the data.

People write "2", "inv 2", "INV-2", "חשבונית 2" or "קבלה 2" for INV-002 or GR-002.
The model passes whatever it understood; this turns it into the real ID before a tool
runs, so a reference by number never ends in "I don't know that invoice".
"""
from __future__ import annotations

from collections.abc import Iterable
import re

PREFIX_BY_TYPE = {"invoice": "INV", "po": "PO", "gr": "GR"}
_TYPE_BY_PREFIX = {prefix: doc_type for doc_type, prefix in PREFIX_BY_TYPE.items()}
_PREFIX_RE = re.compile(r"\b(INV|PO|GR)\b", re.IGNORECASE)
_NUMBER_RE = re.compile(r"\d+")
_ID_NUMBER_RE = re.compile(r"^(INV|PO|GR)-0*(\d+)$", re.IGNORECASE)

# Words that may surround a number in a reference to a document.
_NAMED_NUMBER_RE = re.compile(
    r"(?:\bINV|\bPO|\bGR|\binvoice|\breceipt|\border|חשבונית|קבלה|קבלת\s+טובין|הזמנה|הזמנת\s+רכש)"
    r"\s*(?:מספר|מס['׳]?|no\.?|number|#)?\s*[-‑]?\s*0*\d+",
    re.IGNORECASE,
)
_VERB_NUMBER_RE = re.compile(
    r"(?:בדוק|תבדוק|לבדוק|תאשר|אשר|תשהה|השהה|תדחה|דחה|הצג|תציג|check|approve|hold|reject|show)"
    r"\s+(?:את\s+|ל[-־]?)?(?:ה)?\s*\d+\b",
    re.IGNORECASE,
)


def canonical_id(doc_type: str, raw: str, known_ids: Iterable[str]) -> str:
    """Return the known ID that ``raw`` refers to, or ``raw`` unchanged if there is none.

    Only a single number is resolved, and only to an ID of the requested type. A
    reference that names another type ("GR-2" asked as an invoice) is left alone, so
    the tool reports it instead of silently changing what was asked.
    """
    text = str(raw).strip()
    known = set(known_ids)
    if text in known:
        return text
    prefix = PREFIX_BY_TYPE.get(doc_type)
    if prefix is None:
        return text
    named = {m.upper() for m in _PREFIX_RE.findall(text)}
    if named and prefix not in named:
        return text
    numbers = _NUMBER_RE.findall(text)
    if len(numbers) != 1:
        return text
    wanted = int(numbers[0])
    matches = [
        known_id for known_id in known
        if (m := _ID_NUMBER_RE.match(known_id)) and m.group(1).upper() == prefix and int(m.group(2)) == wanted
    ]
    return matches[0] if len(matches) == 1 else text


def mentions_document(text: str) -> bool:
    """True if a message names a specific document, by ID or by number ("check 2")."""
    return bool(_NAMED_NUMBER_RE.search(text) or _VERB_NUMBER_RE.search(text))

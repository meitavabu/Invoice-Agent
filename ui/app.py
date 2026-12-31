"""Streamlit entrypoint: invoice table on one side, the conversation with the agent on the other.

Flow the screen is built around:
1. pick an invoice in the table (or a sample question),
2. the agent checks it and the answer shows the gaps and the three documents,
3. decide with the buttons under the answer. Nothing is written before a click.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from agent.service import LiveApp, create_live_app
from agent.settings import Settings
from contracts.contract import Answer, App, Document, Filters, Match, Recorded, Row
from ui.decisions import (
    DECISION_BUTTON_LABELS,
    DECISION_DONE_LABELS,
    DECISION_LABELS,
    DECISION_ORDER,
    advance_queue,
    build_decisions_table,
    clear_queue,
    confirm_all,
    decide_now,
    decisions_by_invoice,
    fetch_decisions,
    propose_decision,
    resolve_and_advance,
    skip_queued,
)
from ui.evidence import (
    EVIDENCE_CSS,
    build_gap_summaries,
    build_match_cards,
    build_rows_table,
    build_trace_entries,
    comparison_html,
    default_reason,
    fetch_match_documents,
    filter_answer_rows,
    issues_text,
    gaps_html,
    match_header_html,
    trace_result_summary,
)
from tools.ids import mentions_document
from ui.state import reset_ui_state, select_model, submit_question
from ui.workspace import (
    LIVE_SAMPLE_QUESTIONS,
    SAMPLE_QUESTIONS,
    ChatMessage,
    FixtureApp,
    WorkspaceState,
    init_workspace,
    select_invoice,
)

ALL_STATUSES = "הכול"
STATUS_FILTERS: dict[str, str | None] = {ALL_STATUSES: None, "סותרות": "blocked", "תואמות": "matched"}
ALL_SUPPLIERS = "כל הספקים"
MAX_MATCHES_SHOWN = 10

_PAGE_CSS = """
<style>
html, body, [data-testid="stAppViewContainer"], [data-testid="stSidebar"],
[data-testid="stChatMessage"], [data-testid="stForm"], [data-testid="stExpander"] {
    direction: rtl;
    text-align: right;
}
[data-testid="stMainBlockContainer"] {padding: 2.2rem 2rem 2rem 2rem; max-width: 1600px;}
[data-testid="stSidebar"] {width: 16rem !important; min-width: 16rem !important;}
h1 {font-size: 1.7rem !important; padding-bottom: 0.2rem !important;}
h3 {font-size: 1.1rem !important;}
code, pre, [data-testid="stJson"], [data-testid="stCode"] {direction: ltr; text-align: left; unicode-bidi: isolate;}
[data-testid="stMetric"] {background: rgba(127,127,127,0.08); border-radius: 10px; padding: 8px 12px;}
[data-testid="stMetricValue"] {font-size: 1.35rem;}
.stButton button, .stButton button p, .stButton button div {
    white-space: normal !important; overflow: visible !important; text-overflow: clip !important; line-height: 1.3;
}
.ia-sample .stButton button {justify-content: flex-start; text-align: right;}
[data-testid="stChatMessage"] {padding: 0.6rem 0.8rem;}
[data-testid="stMarkdownContainer"] :is(p, li, ul, ol) {direction: rtl; text-align: right;}
.ia-steps {font-size: 0.95rem; line-height: 1.7; margin: 0;}
.ia-hint {color: #5b6470; font-size: 0.9rem;}
</style>
"""


# --- app and state ---------------------------------------------------------------

def _create_default_app() -> App | None:
    """Live App when a provider key is configured; fixtures only when asked for explicitly."""
    if os.getenv("INVOICE_AGENT_MODE", "").strip().lower() == "fixture":
        return FixtureApp()
    settings = Settings()
    if settings.has_live_key():
        return create_live_app(settings=settings)
    return None


def _get_app() -> App:
    if "invoice_app" not in st.session_state:
        app = _create_default_app()
        if app is None:
            st.error(
                "לא הוגדר מפתח למודל. הגדירו CF_API_TOKEN (או GEMINI_API_KEY / GROQ_API_KEY) "
                "בקובץ ‎.env‎ (מקומית) או ב־Secrets של הפריסה, וטענו את העמוד מחדש."
            )
            st.caption(
                "לעבודה בלי מודל, על שלוש חשבוניות לדוגמה, הגדירו INVOICE_AGENT_MODE=fixture."
            )
            st.stop()
        st.session_state["invoice_app"] = app
    return st.session_state["invoice_app"]


def _get_workspace_state(app: App) -> WorkspaceState:
    if "workspace_state" not in st.session_state:
        st.session_state["workspace_state"] = init_workspace(app)
    return st.session_state["workspace_state"]


def _doc_cache() -> dict[tuple[str, str], Document]:
    return st.session_state.setdefault("document_cache", {})


def _queue_question(question: str, *, use_selection: bool) -> None:
    """Remember a question so the next run shows it at once and then asks the agent.

    The selected table row is sent as context only when the question itself names no
    invoice, so "approve INV-001" is never mixed up with a different selected row.
    """
    if mentions_document(question):
        use_selection = False
    st.session_state["queued_question"] = {"text": question, "use_selection": use_selection}


def _latest_answer(state: WorkspaceState) -> Answer | None:
    for msg in reversed(state.messages):
        if msg.role == "assistant":
            return msg.answer
    return None


# --- sidebar ---------------------------------------------------------------------

def _render_sidebar(app: App, state: WorkspaceState) -> None:
    with st.sidebar:
        st.header("הגדרות")
        model_ids = [m.model_id for m in state.models]
        model_labels = {m.model_id: m.label for m in state.models}
        chosen_model = st.selectbox(
            "מודל שפה",
            options=model_ids,
            index=model_ids.index(state.selected_model_id),
            format_func=lambda mid: model_labels.get(mid, mid),
            key="model_selector",
            help="שני המודלים שהושוו בהערכה. ההחלפה חלה מהשאלה הבאה.",
        )
        select_model(state, chosen_model)

        if st.button("שיחה חדשה", width="stretch", icon=":material/restart_alt:"):
            res = reset_ui_state(app, state)
            if res.ok:
                st.session_state["question_input"] = ""
                st.session_state["invoices_table_version"] = (
                    st.session_state.get("invoices_table_version", 0) + 1
                )
                st.session_state["last_table_selected_inv_id"] = None
                st.session_state.pop("queued_question", None)
                st.rerun()
            else:
                st.error(res.error.message)

        st.divider()
        st.markdown(
            """
**איך משתמשים**
<ol class="ia-steps">
<li>בוחרים חשבונית בטבלה, או שאלה לדוגמה.</li>
<li>הסוכן בודק אותה מול ההזמנה והקבלה ומסביר כל פער.</li>
<li>מחליטים בכפתורים שמתחת לתשובה: אשר, השהה או דחה.</li>
</ol>
""",
            unsafe_allow_html=True,
        )
        st.divider()
        if isinstance(app, LiveApp):
            st.caption(f"ספק המודל: {app.provider_name}")
            st.caption(f"תאריך התרחיש (הנתונים הסינתטיים): {app.today.strftime('%d.%m.%Y')}")
            st.caption(
                "הנתונים סינתטיים. בשכבה החינמית הטעינה הראשונה איטית, "
                "ואחרי כמה שאלות ברצף ייתכן שתידרש המתנה של דקה."
            )
        else:
            st.caption("מצב הדגמה: שלוש חשבוניות לדוגמה, בלי מודל שפה.")


# --- invoice table ---------------------------------------------------------------

def _status_style(value: str) -> str:
    if value == "סותרת":
        return "background-color: #fde7e4; color: #a12a1d; font-weight: 600;"
    if value == "תואמת":
        return "background-color: #e3f4e8; color: #17643a; font-weight: 600;"
    return ""


_COLUMN_CONFIG = {
    "חשבונית": st.column_config.TextColumn(width=70),
    "ספק": st.column_config.TextColumn(width=98),
    "תאריך": st.column_config.TextColumn(width=84),
    "סכום": st.column_config.TextColumn(width=84),
    "סטטוס": st.column_config.TextColumn(width=60),
    "סיבה / החלטה": st.column_config.TextColumn(width=94),
}


def _styled_rows(
    rows: list[Row],
    decided: dict[str, str] | None = None,
    *,
    with_date: bool = True,
    with_total: bool = True,
):
    """Invoice rows as a table with a coloured status cell."""
    table = pd.DataFrame(build_rows_table(rows, decided, with_date=with_date))
    if not with_total:
        table = table.drop(columns=["סכום"])
    return table.style.map(_status_style, subset=["סטטוס"])


def _render_invoices_panel(state: WorkspaceState, rows: list[Row], decided: dict[str, Recorded]) -> None:
    st.subheader("חשבוניות לאישור", anchor=False)
    blocked = sum(1 for row in rows if row.status == "blocked")
    metric_cols = st.columns(4)
    metric_cols[0].metric("חשבוניות", len(rows))
    metric_cols[1].metric("סותרות", blocked)
    metric_cols[2].metric("תואמות", len(rows) - blocked)
    metric_cols[3].metric("הוחלטו", len(decided))

    filter_cols = st.columns([3, 2])
    with filter_cols[0]:
        status_choice = st.segmented_control(
            "סטטוס", options=list(STATUS_FILTERS), default=ALL_STATUSES, key="status_filter"
        ) or ALL_STATUSES
    with filter_cols[1]:
        suppliers = sorted({row.supplier for row in rows})
        supplier_choice = st.selectbox(
            "ספק", options=[ALL_SUPPLIERS, *suppliers], key="supplier_filter"
        )

    wanted_status = STATUS_FILTERS[status_choice]
    visible = sorted(
        (
            row for row in rows
            if (wanted_status is None or row.status == wanted_status)
            and (supplier_choice == ALL_SUPPLIERS or row.supplier == supplier_choice)
        ),
        key=lambda row: row.inv_id,
    )
    if not visible:
        st.info("אין חשבוניות שמתאימות לסינון.")
        return

    decided_labels = {
        inv_id: DECISION_DONE_LABELS.get(item.decision, item.decision)
        for inv_id, item in decided.items()
    }
    table_version = st.session_state.get("invoices_table_version", 0)
    selection = st.dataframe(
        _styled_rows(visible, decided_labels, with_date=False),
        width="stretch",
        height=560,
        hide_index=True,
        column_config=_COLUMN_CONFIG,
        on_select="rerun",
        selection_mode="single-row",
        key=f"invoices_table_{table_version}_{status_choice}_{supplier_choice}",
    )
    st.markdown(
        '<div class="ia-hint">לחיצה על שורה בוחרת את החשבונית ומכינה את השאלה ״בדוק את …״ בשיחה.</div>',
        unsafe_allow_html=True,
    )

    selected_indices = selection.get("selection", {}).get("rows", []) if selection else []
    chosen_inv_id = visible[selected_indices[0]].inv_id if selected_indices else None
    if chosen_inv_id != st.session_state.get("last_table_selected_inv_id"):
        st.session_state["last_table_selected_inv_id"] = chosen_inv_id
        if chosen_inv_id is not None:
            select_invoice(state, chosen_inv_id)
            st.session_state["question_input"] = state.draft_question
        else:
            state.selected_inv_id = None
        st.rerun()


# --- answers ---------------------------------------------------------------------

def _render_match(app: App, match: Match, *, show_documents: bool) -> None:
    """Status, gaps and the three documents side by side for one checked invoice."""
    html = match_header_html(match) + gaps_html(build_gap_summaries([match]))
    documents = fetch_match_documents(app, match, _doc_cache())
    table = comparison_html(build_match_cards(match, documents))
    if show_documents:
        st.markdown(html + table, unsafe_allow_html=True)
    else:
        st.markdown(html, unsafe_allow_html=True)
        with st.expander(f"המסמכים של {match.inv_id} זה לצד זה"):
            st.markdown(table, unsafe_allow_html=True)


def _render_decision_bar(
    app: App,
    state: WorkspaceState,
    idx: int,
    answer: Answer,
    match: Match,
    decided: dict[str, Recorded],
) -> None:
    recorded = decided.get(match.inv_id)
    if recorded is not None:
        st.success(
            f"נרשמה החלטה לחשבונית {match.inv_id}: "
            f"{DECISION_LABELS.get(recorded.decision, recorded.decision)} ({recorded.decision_id})."
        )
        return

    recommended = answer.recommended or ("approve" if match.status == "matched" else "hold")
    source = "המלצת הסוכן" if answer.recommended else "ברירת מחדל לפי הסטטוס"
    with st.container(border=True):
        st.markdown(
            f"**מה מחליטים על {match.inv_id}?** · {source}: "
            f"**{DECISION_LABELS[recommended]}**"
        )
        reason = st.text_input(
            "נימוק שיירשם עם ההחלטה",
            value=default_reason(match),
            key=f"reason_{idx}_{match.inv_id}",
            label_visibility="collapsed",
            help="הנימוק שיירשם עם ההחלטה. אפשר לערוך אותו.",
        )
        cols = st.columns(len(DECISION_ORDER))
        for col, decision in zip(cols, DECISION_ORDER):
            with col:
                clicked = st.button(
                    DECISION_BUTTON_LABELS[decision],
                    key=f"decide_{idx}_{decision}",
                    type="primary" if decision == recommended else "secondary",
                    width="stretch",
                )
            if not clicked:
                continue
            if decision == "approve" and match.status == "blocked":
                # Approving an invoice that has gaps always takes a second, explicit click.
                state.queued.clear()
                propose_decision(app, state, match.inv_id, decision, reason)
            else:
                decide_now(app, state, match.inv_id, decision, reason)
            st.rerun()


def _render_steps(answer: Answer, model_id: str | None) -> None:
    entries = build_trace_entries(answer.trace)
    calls = "קריאה אחת לכלי" if len(entries) == 1 else f"{len(entries)} קריאות לכלים"
    label = f"איך הסוכן הגיע לתשובה · {calls if entries else 'בלי קריאות לכלים'}"
    with st.expander(label, expanded=False):
        st.caption(f"מודל: {model_id or '—'} · בקשות למודל בתור הזה: {answer.model_requests}")
        if not entries:
            st.write("הסוכן ענה בלי להפעיל כלי.")
        for number, entry in enumerate(entries, start=1):
            st.markdown(f"**{number}. `{entry.tool}`** · {trace_result_summary(entry)}")
            st.code(json.dumps(entry.args, ensure_ascii=False), language="json")
            st.json(entry.result, expanded=False)


def _render_assistant_message(
    app: App,
    idx: int,
    msg: ChatMessage,
    *,
    is_latest: bool,
) -> None:
    with st.chat_message("assistant"):
        answer = msg.answer
        if answer is None:
            st.error(msg.text)
            return
        st.markdown(msg.text)

        visible_rows = filter_answer_rows(answer.rows, answer.text, answer.state)
        if visible_rows:
            st.dataframe(
                _styled_rows(visible_rows, with_total=False),
                width="stretch",
                hide_index=True,
                column_config=_COLUMN_CONFIG,
                height=min(38 + 35 * len(visible_rows), 320),
                key=f"answer_rows_{idx}",
            )

        matches = answer.matches[:MAX_MATCHES_SHOWN]
        for match in matches:
            # One checked invoice: its documents are shown right away. Several: on demand.
            _render_match(app, match, show_documents=is_latest and len(matches) == 1)
        if len(answer.matches) > MAX_MATCHES_SHOWN:
            st.caption(f"מוצגות {MAX_MATCHES_SHOWN} הבדיקות הראשונות מתוך {len(answer.matches)}.")

        _render_steps(answer, msg.model_id)


def _approves_blocked(item, rows_by_id: dict[str, Row]) -> bool:
    row = rows_by_id.get(item.inv_id)
    return item.decision == "approve" and row is not None and row.status == "blocked"


def _render_pending_card(app: App, state: WorkspaceState, rows_by_id: dict[str, Row]) -> None:
    """The proposal waiting for a click. Approving an invoice that has gaps is called out,
    and is never part of a confirm-all."""
    pending = state.pending_action
    if pending is None:
        return
    risky = _approves_blocked(pending, rows_by_id)
    any_risky = risky or any(_approves_blocked(item, rows_by_id) for item in state.queued)
    total = 1 + len(state.queued)
    with st.container(border=True):
        st.markdown("**ממתין לאישור שלך**")
        st.markdown(
            f"{DECISION_LABELS.get(pending.decision, pending.decision)} לחשבונית "
            f"`{pending.inv_id}` · נימוק: {pending.reason}"
        )
        if risky:
            st.warning(
                f"החשבונית {pending.inv_id} סותרת ({issues_text(list(rows_by_id[pending.inv_id].issues))}). "
                "אישור שלה ירשום אותה כמאושרת למרות הפערים."
            )
        if state.queued:
            others = ", ".join(
                f"{DECISION_LABELS.get(item.decision, item.decision)} ל־{item.inv_id}"
                for item in state.queued
            )
            st.caption(f"אחריה בתור: {others}")
        show_all = bool(state.queued) and not any_risky
        cols = st.columns(3 if show_all else 2)
        with cols[0]:
            confirm_label = "אשר למרות הפערים" if risky else "אשר רישום"
            if st.button(confirm_label, key="confirm_decision_btn", type="primary", width="stretch"):
                res = resolve_and_advance(app, state, "confirm")
                if res is not None and res.ok:
                    state.notice = f"ההחלטה על {pending.inv_id} נרשמה."
                st.rerun()
        with cols[1]:
            if st.button("בטל", key="cancel_decision_btn", width="stretch"):
                res = resolve_and_advance(app, state, "cancel")
                if res is not None and res.ok:
                    state.notice = f"ההצעה ל־{pending.inv_id} בוטלה. לא נרשם דבר."
                st.rerun()
        if show_all:
            with cols[2]:
                if st.button(f"אשר את כל {total}", key="confirm_all_btn", width="stretch"):
                    count = confirm_all(app, state)
                    state.notice = f"נרשמו {count} החלטות."
                    st.rerun()
        elif state.queued and any_risky:
            st.caption("בתור יש אישור של חשבונית סותרת, ולכן כל הצעה מאושרת בנפרד.")


def _render_queued_card(app: App, state: WorkspaceState) -> None:
    """Recovery controls when queued drafts remain but no proposal is active."""
    head = state.queued[0]
    remaining = state.queued[1:]
    with st.container(border=True):
        st.markdown("**הצעה ממתינה בתור**")
        st.markdown(
            f"{DECISION_LABELS.get(head.decision, head.decision)} לחשבונית "
            f"`{head.inv_id}` · נימוק: {head.reason}"
        )
        if remaining:
            others = ", ".join(
                f"{DECISION_LABELS.get(item.decision, item.decision)} ל־{item.inv_id}"
                for item in remaining
            )
            st.caption(f"אחריה בתור: {others}")
        cols = st.columns(3 if remaining else 2)
        with cols[0]:
            if st.button("נסה שוב", key="retry_queue_btn", type="primary", width="stretch"):
                advance_queue(app, state)
                st.rerun()
        if remaining:
            with cols[1]:
                if st.button("דלג", key="skip_queue_btn", width="stretch"):
                    skip_queued(app, state)
                    state.notice = f"דילגנו על ההצעה ל־{head.inv_id}."
                    st.rerun()
            with cols[2]:
                if st.button("בטל את התור", key="clear_queue_btn", width="stretch"):
                    clear_queue(state)
                    state.notice = "ההצעות שבתור בוטלו. לא נרשם דבר נוסף."
                    st.rerun()
        else:
            with cols[1]:
                if st.button("בטל", key="clear_queue_btn", width="stretch"):
                    clear_queue(state)
                    state.notice = f"ההצעה ל־{head.inv_id} בוטלה. לא נרשם דבר."
                    st.rerun()


def _render_selection_bar(state: WorkspaceState, rows: list[Row]) -> None:
    """The invoice picked in the table, with a one-click check and a way to clear it."""
    row = next((r for r in rows if r.inv_id == state.selected_inv_id), None)
    if row is None:
        return
    status = "תואמת" if row.status == "matched" else f"סותרת · {issues_text(list(row.issues))}"
    with st.container(border=True):
        cols = st.columns([5, 2, 2], vertical_alignment="center")
        cols[0].markdown(
            f'נבחרה <span class="ia-ltr"><b>{row.inv_id}</b></span> · {row.supplier} · {status}',
            unsafe_allow_html=True,
        )
        if cols[1].button("בדוק אותה", key="check_selected_btn", type="primary", width="stretch"):
            _queue_question(f"בדוק את {row.inv_id}", use_selection=False)
            st.rerun()
        if cols[2].button("נקה בחירה", key="clear_selection_btn", width="stretch"):
            state.selected_inv_id = None
            st.session_state["question_input"] = ""
            st.session_state["invoices_table_version"] = st.session_state.get("invoices_table_version", 0) + 1
            st.session_state["last_table_selected_inv_id"] = None
            st.rerun()


def _render_samples(questions: tuple[str, ...], *, key_prefix: str) -> None:
    for idx, question in enumerate(questions):
        if st.button(question, key=f"{key_prefix}_{idx}", width="stretch", icon=":material/chat:"):
            _queue_question(question, use_selection=False)
            st.rerun()


def _render_chat_panel(
    app: App, state: WorkspaceState, rows: list[Row], decided: dict[str, Recorded]
) -> None:
    st.subheader("שיחה עם הסוכן", anchor=False)
    samples = LIVE_SAMPLE_QUESTIONS if isinstance(app, LiveApp) else SAMPLE_QUESTIONS
    queued = st.session_state.pop("queued_question", None)

    with st.container(height=470, border=True):
        if not state.messages and queued is None:
            st.markdown(
                "**שלום! אני בודק חשבוניות מול הזמנת הרכש וקבלת הטובין.**\n\n"
                "בחרו חשבונית בטבלה, לחצו על אחת השאלות כאן, או כתבו בחופשיות, "
                "למשל ״תבדוק את 7״."
            )
            _render_samples(samples, key_prefix="sample_q")

        last_assistant = max(
            (i for i, m in enumerate(state.messages) if m.role == "assistant"), default=-1
        )
        for idx, msg in enumerate(state.messages):
            if msg.role == "user":
                with st.chat_message("user"):
                    st.markdown(msg.text)
            else:
                _render_assistant_message(app, idx, msg, is_latest=idx == last_assistant)

        if queued is not None:
            with st.chat_message("user"):
                st.markdown(queued["text"])
            with st.chat_message("assistant"):
                with st.spinner("הסוכן בודק מול המסמכים…"):
                    if queued["use_selection"]:
                        submit_question(app, state, queued["text"])
                    else:
                        submit_question(app, state, queued["text"], selected_inv_id=None)
            st.rerun()

    # The action for the current answer stays in view under the conversation.
    latest = _latest_answer(state)
    if state.pending_action is not None:
        _render_pending_card(app, state, {row.inv_id: row for row in rows})
    elif state.queued:
        _render_queued_card(app, state)
    elif latest is not None and len(latest.matches) == 1:
        _render_decision_bar(app, state, len(state.messages), latest, latest.matches[0], decided)

    if state.notice:
        st.success(state.notice)
        state.notice = None
    if state.decision_error:
        st.error(state.decision_error)

    _render_selection_bar(state, rows)
    if "question_input" not in st.session_state:
        st.session_state["question_input"] = state.draft_question
    with st.form("chat_form", clear_on_submit=True, border=False):
        input_cols = st.columns([6, 1], vertical_alignment="bottom")
        with input_cols[0]:
            question_text = st.text_input(
                "שאלה לסוכן",
                key="question_input",
                placeholder="כתבו שאלה, למשל: תבדוק את 3 · אילו חשבוניות של Delta חסומות?",
                label_visibility="collapsed",
            )
        with input_cols[1]:
            submitted = st.form_submit_button("שלח", type="primary", width="stretch")
    if submitted and question_text.strip():
        _queue_question(question_text.strip(), use_selection=True)
        st.rerun()

    if state.last_error is not None:
        st.error(state.last_error.to_banner_text())
        if state.last_error.detail and state.last_error.detail != state.last_error.message:
            st.caption(f"פירוט ({state.last_error.code}): {state.last_error.detail}")

    if state.messages:
        with st.expander("שאלות לדוגמה"):
            _render_samples(samples, key_prefix="sample_more")


# --- decisions tab ---------------------------------------------------------------

def _render_decisions_tab(decisions: list[Recorded]) -> None:
    st.subheader("החלטות שנרשמו", anchor=False)
    if not decisions:
        st.info("עדיין לא נרשמה החלטה בשיחה הזו. החלטה נרשמת רק אחרי לחיצה על כפתור החלטה.")
        return
    table = pd.DataFrame(build_decisions_table(decisions))
    st.dataframe(table, width="stretch", hide_index=True)
    st.download_button(
        "הורדה כ־CSV",
        data=table.to_csv(index=False).encode("utf-8-sig"),
        file_name="decisions.csv",
        mime="text/csv",
    )
    st.caption("ההחלטות נכתבות לקובץ מקומי (data/decisions.csv). שום דבר לא נשלח החוצה.")


# --- page ------------------------------------------------------------------------

def main() -> None:
    """Render the invoice workspace."""
    st.set_page_config(page_title="סוכן התאמת חשבוניות", page_icon="🧾", layout="wide")
    st.markdown(_PAGE_CSS + EVIDENCE_CSS, unsafe_allow_html=True)

    app = _get_app()
    state = _get_workspace_state(app)
    _render_sidebar(app, state)

    st.title("סוכן התאמת חשבוניות", anchor=False)
    st.markdown(
        '<div class="ia-hint">בודק כל חשבונית מול הזמנת הרכש וקבלת הטובין, מסביר כל פער '
        "וממליץ מה לעשות. שום החלטה לא נרשמת בלי לחיצה שלך.</div>",
        unsafe_allow_html=True,
    )

    rows_res = app.list_invoices(Filters())
    if not rows_res.ok:
        st.error(f"טעינת החשבוניות נכשלה: {rows_res.error.message}")
        st.stop()
    decisions_res = fetch_decisions(app, state.session_id)
    decisions = decisions_res.data if decisions_res.ok else []
    decided = decisions_by_invoice(decisions)

    tab_label = f"החלטות שנרשמו ({len(decisions)})" if decisions else "החלטות שנרשמו"
    tab_work, tab_decisions = st.tabs(["חשבוניות ושיחה", tab_label])
    with tab_work:
        col_invoices, col_chat = st.columns([9, 11], gap="medium")
        with col_invoices:
            _render_invoices_panel(state, rows_res.data, decided)
        with col_chat:
            _render_chat_panel(app, state, rows_res.data, decided)
    with tab_decisions:
        _render_decisions_tab(decisions)


if __name__ == "__main__":
    main()

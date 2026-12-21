"""Streamlit entrypoint for the Hebrew RTL invoice workspace."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import streamlit as st

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from agent.service import LiveApp, create_live_app
from agent.settings import Settings
from contracts.contract import Answer, App, Filters, Row
from ui.decisions import render_decision_actions, render_decisions_tab
from ui.evidence import render_evidence
from ui.state import reset_ui_state, select_model, submit_question
from ui.workspace import (
    SAMPLE_QUESTIONS,
    FixtureApp,
    WorkspaceState,
    init_workspace,
    select_invoice,
    select_sample_question,
)

LIVE_SAMPLE_QUESTIONS: tuple[str, ...] = (
    "בדוק את INV-001",
    "בדוק את INV-002",
    "בדוק את INV-003",
    "אילו חשבוניות חסומות כרגע?",
)

_STATUS_LABELS: dict[str, str] = {
    "matched": "תואמת",
    "blocked": "חסומה",
}

_RTL_CSS = """
<style>
html, body, [data-testid="stAppViewContainer"], [data-testid="stSidebar"] {
    direction: rtl;
    text-align: right;
}
[data-testid="stChatMessage"] {
    direction: rtl;
    text-align: right;
}
</style>
"""


def _create_default_app() -> App:
    """Use the live App when GEMINI_API_KEY (or GROQ_API_KEY) is configured, else FixtureApp."""
    if os.getenv("INVOICE_AGENT_MODE", "").strip().lower() == "fixture":
        return FixtureApp()
    settings = Settings()
    if settings.has_live_key():
        return create_live_app(settings=settings)
    return FixtureApp()


def _get_app() -> App:
    if "invoice_app" not in st.session_state:
        st.session_state["invoice_app"] = _create_default_app()
    return st.session_state["invoice_app"]


def _get_workspace_state(app: App) -> WorkspaceState:
    if "workspace_state" not in st.session_state:
        st.session_state["workspace_state"] = init_workspace(app)
    return st.session_state["workspace_state"]


def _render_sidebar(app: App, state: WorkspaceState) -> None:
    with st.sidebar:
        st.header("הגדרות שיחה")
        model_ids = [m.model_id for m in state.models]
        model_labels = {m.model_id: m.label for m in state.models}
        current_index = model_ids.index(state.selected_model_id)
        chosen_model = st.selectbox(
            "בחירת מודל",
            options=model_ids,
            index=current_index,
            format_func=lambda mid: model_labels.get(mid, mid),
            key="model_selector",
        )
        select_model(state, chosen_model)

        if st.button("שיחה חדשה", width="stretch"):
            res = reset_ui_state(app, state)
            if res.ok:
                st.session_state["question_input"] = ""
                st.session_state["decision_reason_input"] = ""
                st.session_state.pop("invoices_table", None)
                st.session_state["invoices_table_version"] = (
                    st.session_state.get("invoices_table_version", 0) + 1
                )
                st.session_state["last_table_selected_inv_id"] = None
                st.rerun()
            else:
                st.error(res.error.message)

        mode_label = (
            f"חי ({app._settings.active_provider_name()})"
            if isinstance(app, LiveApp)
            else "הדגמה מקומית (Fixtures)"
        )
        st.caption(f"מצב עבודה: {mode_label}")
        st.caption(f"מזהה שיחה: `{state.session_id}`")
        if state.selected_inv_id:
            st.caption(f"חשבונית נבחרת: `{state.selected_inv_id}`")


def _render_invoices_panel(app: App, state: WorkspaceState) -> None:
    st.subheader("טבלת חשבוניות")
    rows_res = app.list_invoices(Filters())
    if not rows_res.ok:
        st.error(f"טעינת החשבוניות נכשלה: {rows_res.error.message}")
        return

    rows: list[Row] = rows_res.data
    if not rows:
        st.info("לא נמצאו חשבוניות להצגה.")
        return

    table_data = [
        {
            "מזהה חשבונית": row.inv_id,
            "ספק": row.supplier,
            "תאריך": row.inv_date.isoformat(),
            "סטטוס": _STATUS_LABELS.get(row.status, row.status),
        }
        for row in rows
    ]

    table_version = st.session_state.get("invoices_table_version", 0)
    selection = st.dataframe(
        table_data,
        width="stretch",
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        key=f"invoices_table_{table_version}",
    )

    selected_indices = selection.get("selection", {}).get("rows", []) if selection else []
    chosen_inv_id = rows[selected_indices[0]].inv_id if selected_indices else None
    last_table_inv_id = st.session_state.get("last_table_selected_inv_id")
    if chosen_inv_id != last_table_inv_id:
        st.session_state["last_table_selected_inv_id"] = chosen_inv_id
        if chosen_inv_id is not None:
            select_invoice(state, chosen_inv_id)
            st.session_state["question_input"] = state.draft_question
        else:
            state.selected_inv_id = None
        st.rerun()


def _render_chat_panel(app: App, state: WorkspaceState) -> None:
    st.subheader("שיחה ושאלות")

    st.caption("שאלות לדוגמה:")
    sample_questions = LIVE_SAMPLE_QUESTIONS if isinstance(app, LiveApp) else SAMPLE_QUESTIONS
    sample_cols = st.columns(len(sample_questions))
    for idx, question in enumerate(sample_questions):
        with sample_cols[idx]:
            if st.button(question, key=f"sample_q_{idx}", width="stretch"):
                select_sample_question(state, question)
                st.session_state["question_input"] = state.draft_question
                st.rerun()

    history_container = st.container(border=True)
    with history_container:
        if not state.messages:
            st.info("בחרו חשבונית מהטבלה או שאלה לדוגמה כדי להתחיל שיחה.")
        for msg in state.messages:
            with st.chat_message(msg.role):
                st.write(msg.text)

    if "question_input" not in st.session_state:
        st.session_state["question_input"] = state.draft_question

    with st.form("chat_form", clear_on_submit=True):
        question_text = st.text_input(
            "שאלה לסוכן",
            key="question_input",
            placeholder="לדוגמה: בדוק את INV-2",
        )
        submitted = st.form_submit_button("שלח שאלה", width="stretch")

    if submitted and question_text.strip():
        with st.spinner("מבצע בדיקת חשבונית מול המודל..."):
            submit_question(app, state, question_text)
        st.rerun()

    if state.last_error is not None:
        st.error(state.last_error.to_banner_text())
        if state.last_error.detail and state.last_error.detail != state.last_error.message:
            st.caption(f"פירוט טכני ({state.last_error.code}): {state.last_error.detail}")


def _latest_answer(state: WorkspaceState) -> Answer | None:
    for msg in reversed(state.messages):
        if msg.role == "assistant":
            return msg.answer
    return None


def main() -> None:
    """Render the Streamlit invoice workspace."""
    st.set_page_config(page_title="סוכן בדיקת חשבוניות", layout="wide")
    st.markdown(_RTL_CSS, unsafe_allow_html=True)
    st.title("סוכן בדיקת חשבוניות ספקים")

    app = _get_app()
    state = _get_workspace_state(app)

    _render_sidebar(app, state)

    col_invoices, col_chat = st.columns([1, 1], gap="large")
    with col_invoices:
        _render_invoices_panel(app, state)
    with col_chat:
        _render_chat_panel(app, state)

    render_decision_actions(app, state)

    tab_evidence, tab_decisions = st.tabs(["ראיות ומסמכים", "החלטות"])
    with tab_evidence:
        latest_answer = _latest_answer(state)
        if latest_answer is not None:
            render_evidence(latest_answer)
        else:
            st.info("שלחו שאלה כדי להציג השוואת מסמכים, פערים ותיעוד קריאות.")
    with tab_decisions:
        render_decisions_tab(app, state)


if __name__ == "__main__":
    main()

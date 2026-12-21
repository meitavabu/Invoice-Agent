"""Accountant decision actions, confirmation flow, and decisions tab."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import streamlit as st

from contracts.contract import (
    App,
    Decision,
    Draft,
    Failed,
    Fault,
    Pending,
    Propose,
    Recorded,
    Resolve,
    Resolution,
    Result,
    Session,
)
from ui.workspace import WorkspaceState

DECISION_LABELS: dict[Decision, str] = {
    "approve": "אישור",
    "hold": "השהיה",
    "reject": "דחייה",
}

DECISION_BUTTON_LABELS: dict[Decision, str] = {
    "approve": "אשר",
    "hold": "השהה",
    "reject": "דחה",
}

_DECISION_ORDER: tuple[Decision, ...] = ("approve", "hold", "reject")


@dataclass(frozen=True)
class ProposalView:
    """View model for the pending decision proposal awaiting explicit confirmation."""

    inv_id: str
    decision: Decision
    decision_label: str
    reason: str
    action_id: str


def build_proposal_view(pending: Pending) -> ProposalView:
    """Build a display view for a pending decision proposal."""
    return ProposalView(
        inv_id=pending.inv_id,
        decision=pending.decision,
        decision_label=DECISION_LABELS.get(pending.decision, pending.decision),
        reason=pending.reason,
        action_id=pending.action_id,
    )


def build_decisions_table(decisions: list[Recorded]) -> list[dict[str, str]]:
    """Format recorded decisions for display in the Decisions tab."""
    return [
        {
            "מזהה החלטה": item.decision_id,
            "מזהה חשבונית": item.inv_id,
            "החלטה": DECISION_LABELS.get(item.decision, item.decision),
            "נימוק": item.reason,
            "מזהה פעולה": item.action_id,
            "זמן רישום": item.recorded_at.isoformat(),
        }
        for item in decisions
    ]


def propose_decision(
    app: App,
    state: WorkspaceState,
    inv_id: str | None,
    decision: Decision,
    reason: str,
) -> Result[Pending]:
    """Create a pending decision proposal via App.propose without writing to storage."""
    cleaned_inv_id = (inv_id or "").strip()
    cleaned_reason = reason.strip()
    if not cleaned_inv_id:
        err = Failed(
            ok=False,
            error=Fault(
                code="invalid_input",
                message="יש לבחור חשבונית לפני הצעת החלטה.",
                retryable=False,
            ),
        )
        state.decision_error = err.error.message
        return err

    if not cleaned_reason:
        err = Failed(
            ok=False,
            error=Fault(
                code="invalid_input",
                message="יש להזין נימוק לפני הצעת החלטה.",
                retryable=False,
            ),
        )
        state.decision_error = err.error.message
        return err

    req = Propose(
        session_id=state.session_id,
        request_id=state.next_request_id("propose"),
        draft=Draft(
            inv_id=cleaned_inv_id,
            decision=decision,
            reason=cleaned_reason,
        ),
    )
    res = app.propose(req)
    if res.ok:
        state.pending_action = res.data
        state.last_resolution = None
        state.decision_error = None
    else:
        state.decision_error = f"שגיאה ({res.error.code}): {res.error.message}"
    return res


def resolve_pending_decision(
    app: App,
    state: WorkspaceState,
    choice: Literal["confirm", "cancel"],
) -> Result[Resolution] | None:
    """Confirm or cancel the active pending proposal, guarding against duplicate clicks."""
    pending = state.pending_action
    if pending is None:
        return None
    if pending.action_id in state.resolved_action_ids:
        state.pending_action = None
        return None

    req = Resolve(
        session_id=state.session_id,
        request_id=state.next_request_id("resolve"),
        action_id=pending.action_id,
        choice=choice,
    )
    res = app.resolve(req)
    if res.ok:
        state.resolved_action_ids.add(pending.action_id)
        state.pending_action = None
        state.last_resolution = res.data
        state.decision_error = None
    else:
        state.decision_error = f"שגיאה ({res.error.code}): {res.error.message}"
        if res.error.code in {"stale_action", "conflict"}:
            state.pending_action = None
    return res


def fetch_decisions(app: App, session_id: str) -> Result[list[Recorded]]:
    """Fetch recorded decisions for the active session."""
    return app.list_decisions(Session(session_id=session_id))


def render_decision_actions(app: App, state: WorkspaceState) -> None:
    """Render approve/hold/reject proposal controls and the explicit confirmation box."""
    st.subheader("פעולות החשבת")

    if state.selected_inv_id:
        st.caption(f"חשבונית נבחרת לפעולה: `{state.selected_inv_id}`")
    else:
        st.info("בחרו חשבונית מהטבלה כדי להציע החלטה (אישור, השהיה או דחייה).")

    reason_text = st.text_input(
        "נימוק להחלטה",
        key="decision_reason_input",
        placeholder="לדוגמה: חויבו 100 והתקבלו 80",
    )

    btn_cols = st.columns(len(_DECISION_ORDER))
    for idx, decision in enumerate(_DECISION_ORDER):
        with btn_cols[idx]:
            if st.button(
                DECISION_BUTTON_LABELS[decision],
                key=f"propose_{decision}_btn",
                width="stretch",
                disabled=state.selected_inv_id is None,
            ):
                propose_decision(app, state, state.selected_inv_id, decision, reason_text)
                st.rerun()

    if state.decision_error:
        st.error(state.decision_error)

    if state.pending_action is not None:
        proposal = build_proposal_view(state.pending_action)
        with st.container(border=True):
            st.markdown("**הצעת החלטה ממתינה לאישור מפורש**")
            st.write(f"**מזהה חשבונית:** `{proposal.inv_id}`")
            st.write(f"**החלטה:** {proposal.decision_label} (`{proposal.decision}`)")
            st.write(f"**נימוק:** {proposal.reason}")
            st.caption(f"מזהה פעולה: `{proposal.action_id}`")

            confirm_col, cancel_col = st.columns(2)
            with confirm_col:
                if st.button(
                    "אישור רישום",
                    key="confirm_decision_btn",
                    type="primary",
                    width="stretch",
                ):
                    resolve_pending_decision(app, state, "confirm")
                    st.rerun()
            with cancel_col:
                if st.button(
                    "ביטול",
                    key="cancel_decision_btn",
                    width="stretch",
                ):
                    resolve_pending_decision(app, state, "cancel")
                    st.rerun()
    elif state.last_resolution is not None:
        if state.last_resolution.state == "recorded" and state.last_resolution.call is not None:
            res_data = state.last_resolution.call.result
            if res_data.ok:
                st.success(
                    f"ההחלטה נרשמה ({res_data.data.decision_id}) עבור {res_data.data.inv_id}."
                )
        elif state.last_resolution.state == "cancelled":
            st.info("הצעת ההחלטה בוטלה. רשימת ההחלטות נותרה ללא שינוי.")


def render_decisions_tab(app: App, state: WorkspaceState) -> None:
    """Render the Decisions tab showing all recorded decisions for the active session."""
    st.subheader("החלטות שנרשמו")
    res = fetch_decisions(app, state.session_id)
    if not res.ok:
        st.error(f"טעינת ההחלטות נכשלה: {res.error.message}")
        return

    if not res.data:
        st.info("אין החלטות רשומות בשיחה זו עדיין.")
        return

    st.dataframe(
        build_decisions_table(res.data),
        width="stretch",
        hide_index=True,
    )

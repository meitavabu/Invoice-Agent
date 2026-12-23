"""Decision actions: propose, confirm or cancel, one-click decisions and the queue.

Nothing here draws to the screen. Every write goes through App.propose followed by
App.resolve(confirm), and resolve is only ever called from a button click.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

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

DECISION_DONE_LABELS: dict[Decision, str] = {
    "approve": "✅ אושרה",
    "hold": "⏸️ הושהתה",
    "reject": "⛔ נדחתה",
}

DECISION_ORDER: tuple[Decision, ...] = ("approve", "hold", "reject")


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
            "חשבונית": item.inv_id,
            "החלטה": DECISION_LABELS.get(item.decision, item.decision),
            "נימוק": item.reason,
            "נרשמה ב־": item.recorded_at.strftime("%d.%m.%Y %H:%M"),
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


def advance_queue(app: App, state: WorkspaceState) -> Result[Pending] | None:
    """Turn the next queued proposal into the active one, if nothing is pending.

    Peeks before calling ``propose_decision`` and only pops once promotion succeeds
    so a failure never drops the draft.
    """
    if state.pending_action is not None or not state.queued:
        return None
    draft = state.queued[0]
    res = propose_decision(app, state, draft.inv_id, draft.decision, draft.reason)
    if res.ok:
        state.queued.pop(0)
    return res


def skip_queued(app: App, state: WorkspaceState) -> Result[Pending] | None:
    """Drop the head queued draft and attempt to promote the next one."""
    if not state.queued:
        return None
    state.queued.pop(0)
    state.decision_error = None
    return advance_queue(app, state)


def clear_queue(state: WorkspaceState) -> int:
    """Discard all remaining queued drafts and clear any queue error."""
    count = len(state.queued)
    state.queued.clear()
    state.decision_error = None
    return count


def resolve_and_advance(
    app: App,
    state: WorkspaceState,
    choice: Literal["confirm", "cancel"],
) -> Result[Resolution] | None:
    """Resolve the active proposal, then bring up the next queued one for its own click."""
    res = resolve_pending_decision(app, state, choice)
    if res is not None and res.ok:
        advance_queue(app, state)
    return res


def confirm_all(app: App, state: WorkspaceState) -> int:
    """Confirm the active proposal and every queued one. Returns how many were recorded.

    Called from the "confirm all" button: one explicit click that names all of them.
    Stops at the first failure and leaves the remaining proposals in place.
    """
    recorded = 0
    while state.pending_action is not None:
        res = resolve_pending_decision(app, state, "confirm")
        if res is None or not res.ok:
            break
        recorded += 1
        next_res = advance_queue(app, state)
        if next_res is not None and not next_res.ok:
            break
    return recorded


def decide_now(
    app: App,
    state: WorkspaceState,
    inv_id: str,
    decision: Decision,
    reason: str,
) -> Result[Resolution] | Result[Pending] | None:
    """Record a decision the user chose with a button: propose, then confirm at once.

    The button click is the explicit approval, so no second click is asked for.
    Any proposal that was waiting (and its queue) is replaced by this choice.
    """
    state.queued.clear()
    proposed = propose_decision(app, state, inv_id, decision, reason)
    if not proposed.ok:
        return proposed
    return resolve_pending_decision(app, state, "confirm")


def decisions_by_invoice(decisions: list[Recorded]) -> dict[str, Recorded]:
    """Latest recorded decision per invoice."""
    return {item.inv_id: item for item in decisions}

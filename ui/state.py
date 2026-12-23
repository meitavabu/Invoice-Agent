"""UI state management for model selection, loading status, TurnFailure errors, and session reset."""
from __future__ import annotations

from dataclasses import dataclass

from contracts.contract import (
    App,
    Command,
    Empty,
    Fault,
    ModelOption,
    Result,
    Session,
    TurnFailure,
    TurnResult,
)
from ui.workspace import WorkspaceState, send_question, start_new_conversation

_FAULT_TITLES: dict[str, str] = {
    "rate_limited": "מגבלת קצב (429)",
    "tool_failed": "כשל בכלי הנתונים",
    "model_unavailable": "המודל אינו זמין",
    "step_limit": "חריגה ממגבלת צעדים",
    "not_found": "פריט לא נמצא",
    "invalid_input": "קלט לא תקין",
    "conflict": "התנגשות פעולה",
    "stale_action": "הצעה שפג תוקפה",
}

_FAULT_GUIDANCE: dict[str, str] = {
    "rate_limited": "חריגה ממגבלת הבקשות למודל (429). המתינו רגע ונסו שוב, או בחרו מודל אחר בסרגל הצד.",
    "tool_failed": "אירע כשל בהפעלת כלי בדיקת הנתונים. לא בוצעו שינויים במאגר; ניתן לנסות שוב.",
    "model_unavailable": "המודל שנבחר אינו זמין כרגע. בחרו מודל אחר בסרגל הצד או נסו שוב מאוחר יותר.",
    "step_limit": "הסוכן הגיע למגבלת הצעדים המותרת לפני השלמת התשובה. נסו לנסח שאלה ממוקדת יותר.",
    "not_found": "השיחה או המסמך המבוקש לא נמצאו. ניתן לאפס את השיחה בסרגל הצד.",
    "invalid_input": "הבקשה מכילה נתונים לא תקינים. בדקו את השאלה או את בחירת המודל ונסו שוב.",
    "conflict": "הפעולה כבר טופלה עם בחירה שונה. פתחו הצעה חדשה או אפסו שיחה.",
    "stale_action": "הצעת ההחלטה אינה תקפה עוד בשיחה הנוכחית. יש להציע החלטה מחדש.",
}


@dataclass(frozen=True)
class FormattedError:
    """User-facing error view derived from a contract Fault or TurnFailure."""

    code: str
    title: str
    message: str
    detail: str
    retryable: bool
    model_requests: int = 0
    trace_count: int = 0

    def to_banner_text(self) -> str:
        """Render a concise, understandable Hebrew error banner."""
        retry_note = "ניתן לנסות שוב." if self.retryable else "יש לתקן את הבקשה או לאפס שיחה."
        return f"{self.title}: {self.message} ({retry_note})"


def format_fault(
    fault: Fault,
    *,
    model_requests: int = 0,
    trace_count: int = 0,
) -> FormattedError:
    """Convert a contract Fault into a clear Hebrew user-facing error."""
    title = _FAULT_TITLES.get(fault.code, f"שגיאה ({fault.code})")
    guidance = _FAULT_GUIDANCE.get(fault.code, fault.message)
    return FormattedError(
        code=fault.code,
        title=title,
        message=guidance,
        detail=fault.message,
        retryable=fault.retryable,
        model_requests=model_requests,
        trace_count=trace_count,
    )


def format_turn_failure(failure: TurnFailure) -> FormattedError:
    """Convert a TurnFailure from App.chat into a FormattedError."""
    return format_fault(
        failure.error,
        model_requests=failure.model_requests,
        trace_count=len(failure.trace),
    )


def select_model(state: WorkspaceState, model_id: str) -> str:
    """Update the active model in workspace state after validating it against available models."""
    available_ids = {m.model_id for m in state.models}
    if model_id not in available_ids:
        raise ValueError(f"Unknown model_id: {model_id}")
    state.selected_model_id = model_id
    return model_id


def refresh_models(app: App, state: WorkspaceState) -> Result[list[ModelOption]]:
    """Reload available models from App.list_models and keep selected_model_id valid."""
    res = app.list_models(Empty())
    if res.ok and res.data:
        state.models = list(res.data)
        valid_ids = {m.model_id for m in state.models}
        if state.selected_model_id not in valid_ids:
            state.selected_model_id = state.models[0].model_id
    return res


def submit_question(
    app: App,
    state: WorkspaceState,
    message: str,
    **send_kwargs: object,
) -> TurnResult:
    """Run a chat turn while managing loading state and TurnFailure formatting."""
    state.is_loading = True
    state.last_error = None
    state.last_failure = None
    try:
        result = send_question(app, state, message, **send_kwargs)
        if not result.ok:
            state.last_failure = result
            formatted = format_turn_failure(result)
            state.last_error = formatted
            if state.messages and state.messages[-1].role == "assistant":
                state.messages[-1].text = formatted.to_banner_text()
        return result
    finally:
        state.is_loading = False


def reset_ui_state(app: App, state: WorkspaceState) -> Result[Session]:
    """Reset the backend session and clear conversation, pending proposal, and errors."""
    state.is_loading = True
    try:
        res = start_new_conversation(app, state)
        if res.ok:
            state.last_error = None
            state.last_failure = None
        else:
            state.last_error = format_fault(res.error)
        return res
    finally:
        state.is_loading = False

"""Tests for Epic 3 Task 4 model selection, loading state, TurnFailure errors, and reset."""
from __future__ import annotations

import unittest
from pathlib import Path


from contracts.contract import (
    Empty,
    Fault,
    ModelOption,
    Resolve,
    Result,
    Success,
    Turn,
    TurnFailure,
    TurnResult,
)
from ui.decisions import fetch_decisions, propose_decision, resolve_pending_decision
from ui.state import (
    format_turn_failure,
    refresh_models,
    reset_ui_state,
    select_model,
    submit_question,
)
from ui.workspace import FixtureApp, init_workspace, select_invoice

ROOT = Path(__file__).resolve().parents[1]


class _StateSpyApp(FixtureApp):
    """FixtureApp spy that tracks turns, loading state, and injected TurnFailures."""

    def __init__(self) -> None:
        super().__init__()
        self.recorded_turns: list[Turn] = []
        self.resolve_calls: list[Resolve] = []
        self.next_failure: TurnFailure | None = None
        self.loading_observations: list[bool] = []
        self.state_ref = None

    def chat(self, args: Turn) -> TurnResult:
        self.recorded_turns.append(args)
        if self.state_ref is not None:
            self.loading_observations.append(self.state_ref.is_loading)
        if self.next_failure is not None:
            failure = self.next_failure
            self.next_failure = None
            return failure
        return super().chat(args)

    def resolve(self, args: Resolve):
        self.resolve_calls.append(args)
        return super().resolve(args)


class UiStateUnitTests(unittest.TestCase):
    def test_model_selection_reflected_on_next_turn_and_refresh(self) -> None:
        app = _StateSpyApp()
        state = init_workspace(app)

        select_model(state, "demo-model-b")
        res = submit_question(app, state, "בדוק את INV-2")
        self.assertTrue(res.ok)
        self.assertEqual("demo-model-b", app.recorded_turns[-1].model_id)

        with self.assertRaises(ValueError):
            select_model(state, "non-existent-model")

        # Refresh models when current selection disappears -> falls back to first available
        app._models = [ModelOption(model_id="demo-model-a", label="demo-model-a")]
        refresh_res = refresh_models(app, state)
        self.assertTrue(refresh_res.ok)
        self.assertEqual("demo-model-a", state.selected_model_id)

    def test_loading_indicator_and_turn_failures(self) -> None:
        app = _StateSpyApp()
        state = init_workspace(app)
        app.state_ref = state

        # 429 rate_limited
        app.next_failure = TurnFailure(
            ok=False,
            error=Fault(
                code="rate_limited",
                message="429 Too Many Requests from provider",
                retryable=True,
            ),
            trace=[],
            model_requests=1,
        )
        res_429 = submit_question(app, state, "בדוק את INV-2")
        self.assertFalse(res_429.ok)
        self.assertEqual([True], app.loading_observations)
        self.assertFalse(state.is_loading)
        self.assertIsNotNone(state.last_error)
        assert state.last_error is not None
        self.assertEqual("rate_limited", state.last_error.code)
        self.assertIn("429", state.last_error.to_banner_text())
        self.assertIn("429", state.messages[-1].text)

        # tool_failed
        app.next_failure = TurnFailure(
            ok=False,
            error=Fault(
                code="tool_failed",
                message="match_invoice timed out",
                retryable=True,
            ),
            trace=[],
            model_requests=1,
        )
        res_tool = submit_question(app, state, "בדוק את INV-2")
        self.assertFalse(res_tool.ok)
        self.assertFalse(state.is_loading)
        assert state.last_error is not None
        self.assertEqual("tool_failed", state.last_error.code)
        self.assertIn("כלי", state.last_error.to_banner_text())

        # Subsequent success clears last_error
        ok_res = submit_question(app, state, "בדוק את INV-2")
        self.assertTrue(ok_res.ok)
        self.assertIsNone(state.last_error)
        self.assertIsNone(state.last_failure)

    def test_format_turn_failure_covers_rate_limited_and_tool_failed(self) -> None:
        err_429 = format_turn_failure(
            TurnFailure(
                ok=False,
                error=Fault(code="rate_limited", message="429", retryable=True),
                trace=[],
                model_requests=1,
            )
        )
        self.assertIn("429", err_429.title)
        self.assertTrue(err_429.retryable)

        err_tool = format_turn_failure(
            TurnFailure(
                ok=False,
                error=Fault(code="tool_failed", message="db error", retryable=True),
                trace=[],
                model_requests=1,
            )
        )
        self.assertIn("כלי", err_tool.title)

    def test_reset_clears_conversation_and_prevents_old_confirmation(self) -> None:
        app = _StateSpyApp()
        state = init_workspace(app)
        old_session = state.session_id

        select_invoice(state, "INV-2")
        chat_res = submit_question(app, state, "בדוק את INV-2")
        self.assertTrue(chat_res.ok)

        prop_res = propose_decision(app, state, "INV-2", "hold", "חויבו 100 והתקבלו 80")
        self.assertTrue(prop_res.ok)
        old_action_id = prop_res.data.action_id
        self.assertIsNotNone(state.pending_action)

        # Reset session
        reset_res = reset_ui_state(app, state)
        self.assertTrue(reset_res.ok)
        self.assertNotEqual(old_session, state.session_id)
        self.assertEqual([], state.messages)
        self.assertIsNone(state.selected_inv_id)
        self.assertEqual("", state.draft_question)
        self.assertIsNone(state.pending_action)
        self.assertIsNone(state.last_error)
        self.assertIsNone(state.last_failure)

        # Attempting to confirm after reset must NOT call App.resolve
        resolve_after_reset = resolve_pending_decision(app, state, "confirm")
        self.assertIsNone(resolve_after_reset)
        self.assertEqual([], app.resolve_calls)

        # Even direct backend resolve with old action_id on the new session is rejected
        stale_res = app.resolve(
            Resolve(
                session_id=state.session_id,
                request_id="stale-req-1",
                action_id=old_action_id,
                choice="confirm",
            )
        )
        self.assertFalse(stale_res.ok)
        self.assertEqual("stale_action", stale_res.error.code)

        decisions_res = fetch_decisions(app, state.session_id)
        self.assertTrue(decisions_res.ok)
        self.assertEqual([], decisions_res.data)

if __name__ == "__main__":
    unittest.main()

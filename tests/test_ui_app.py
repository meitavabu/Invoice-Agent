"""End-to-end tests of the Streamlit workspace through AppTest.

The live path runs the real LiveApp and tools on the generated dataset, with a
scripted stand-in for the model, so no key or network is needed.
"""
from __future__ import annotations

import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from agent.models import AssistantMessage, FunctionCall, ToolCall
from agent.service import create_live_app
from agent.settings import Settings
from contracts.contract import Draft, Failed, Fault, Session
from ui.decisions import (
    advance_queue,
    clear_queue,
    confirm_all,
    decide_now,
    propose_decision,
    resolve_and_advance,
    skip_queued,
)
from ui.workspace import FixtureApp, init_workspace

APP_FILE = str(Path(__file__).resolve().parents[1] / "ui" / "app.py")


def _call(call_id: str, name: str, arguments: str) -> ToolCall:
    return ToolCall(id=call_id, type="function", function=FunctionCall(name=name, arguments=arguments))


class _Scripted:
    def __init__(self, responses: list[AssistantMessage]) -> None:
        self._responses = list(responses)
        self.user_messages: list[str] = []

    def __call__(self, settings, messages, tools, *, model_id=None, client=None):
        del settings, tools, model_id, client
        self.user_messages.append(next(m for m in reversed(messages) if m["role"] == "user")["content"])
        return self._responses.pop(0)


def _live_app(tmp_dir: str, responses: list[AssistantMessage]):
    scripted = _Scripted(responses)
    app = create_live_app(
        settings=Settings(_env_file=None, gemini_api_key="test-key"),
        decisions_path=Path(tmp_dir) / "decisions.csv",
        complete_fn=scripted,
    )
    return app, scripted


def _run(app) -> AppTest:
    at = AppTest.from_file(APP_FILE, default_timeout=20)
    at.session_state["invoice_app"] = app
    return at.run()


def _button(at: AppTest, label: str):
    return next(b for b in at.button if b.label == label)


def _html(at: AppTest) -> str:
    return "\n".join(str(m.value) for m in at.markdown)


def _ask(at: AppTest, text: str) -> AppTest:
    at.text_input(key="question_input").set_value(text)
    return _button(at, "שלח").click().run()


class QueueHelpersTests(unittest.TestCase):
    """Decision helpers against the fixture app (no Streamlit)."""

    def test_one_click_decision_and_queue(self) -> None:
        app = FixtureApp()
        state = init_workspace(app)

        res = decide_now(app, state, "INV-2", "hold", "חויבו 100 והתקבלו 80")
        self.assertTrue(res.ok)
        self.assertIsNone(state.pending_action)
        self.assertEqual(["INV-2"], [d.inv_id for d in app.list_decisions(Session(session_id=state.session_id)).data])

        state.queued = [
            Draft(inv_id="INV-1", decision="approve", reason="תואמת"),
            Draft(inv_id="INV-3", decision="reject", reason="שני פערים"),
        ]
        advance_queue(app, state)
        self.assertEqual("INV-1", state.pending_action.inv_id)
        resolve_and_advance(app, state, "cancel")
        self.assertEqual("INV-3", state.pending_action.inv_id)
        self.assertEqual(1, confirm_all(app, state))
        self.assertIsNone(state.pending_action)
        self.assertEqual(
            ["INV-2", "INV-3"],
            [d.inv_id for d in app.list_decisions(Session(session_id=state.session_id)).data],
        )

    def test_advance_queue_and_confirm_all_preserve_drafts_on_propose_failure(self) -> None:
        class _FailingProposeFixtureApp(FixtureApp):
            def __init__(self, fail_inv_id: str) -> None:
                super().__init__()
                self._fail_inv_id = fail_inv_id

            def propose(self, args):
                if args.draft.inv_id == self._fail_inv_id:
                    return Failed(
                        ok=False,
                        error=Fault(code="tool_failed", message="storage unavailable", retryable=True),
                    )
                return super().propose(args)

        app = _FailingProposeFixtureApp("INV-2")
        state = init_workspace(app)

        state.queued = [
            Draft(inv_id="INV-2", decision="hold", reason="חויבו 100 והתקבלו 80"),
            Draft(inv_id="INV-3", decision="reject", reason="שני פערים"),
        ]
        res = advance_queue(app, state)
        self.assertIsNotNone(res)
        self.assertFalse(res.ok)
        self.assertIsNone(state.pending_action)
        self.assertEqual(["INV-2", "INV-3"], [d.inv_id for d in state.queued])
        self.assertIsNotNone(state.decision_error)

        skipped = skip_queued(app, state)
        self.assertIsNotNone(skipped)
        self.assertTrue(skipped.ok)
        self.assertEqual("INV-3", state.pending_action.inv_id)
        self.assertEqual([], state.queued)
        self.assertIsNone(state.decision_error)

        # Reset pending action and verify confirm_all stops and keeps remaining queued drafts.
        resolve_and_advance(app, state, "cancel")
        prop = propose_decision(app, state, "INV-1", "approve", "תואמת")
        self.assertTrue(prop.ok)
        state.queued = [
            Draft(inv_id="INV-2", decision="hold", reason="חויבו 100 והתקבלו 80"),
            Draft(inv_id="INV-3", decision="reject", reason="שני פערים"),
        ]
        self.assertEqual(1, confirm_all(app, state))
        self.assertIsNone(state.pending_action)
        self.assertEqual(["INV-2", "INV-3"], [d.inv_id for d in state.queued])
        self.assertIsNotNone(state.decision_error)
        self.assertEqual(["INV-1"], [d.inv_id for d in app.list_decisions(Session(session_id=state.session_id)).data])

        self.assertEqual(2, clear_queue(state))
        self.assertEqual([], state.queued)
        self.assertIsNone(state.decision_error)


class WorkspaceAppTests(unittest.TestCase):
    def test_no_key_stops_with_a_message_instead_of_falling_back(self) -> None:
        with patch.dict(
            os.environ,
            {
                "CF_API_TOKEN": "",
                "GEMINI_API_KEY": "",
                "GROQ_API_KEY": "",
                "INVOICE_AGENT_MODE": "",
            },
        ), patch("agent.settings.Settings.model_config", {**Settings.model_config, "env_file": None}):
            at = AppTest.from_file(APP_FILE, default_timeout=20).run()
        self.assertFalse(at.exception)
        self.assertIn("CF_API_TOKEN", at.error[0].value)
        self.assertEqual(0, len(at.dataframe))

    def test_fixture_mode_renders_and_resets(self) -> None:
        at = _run(FixtureApp())
        self.assertFalse(at.exception)
        self.assertEqual("demo-model-a", at.selectbox(key="model_selector").value)
        at.selectbox(key="model_selector").select("demo-model-b").run()
        self.assertEqual("demo-model-b", at.session_state["workspace_state"].selected_model_id)

        at = _button(at, "בדוק את INV-3").click().run()
        state = at.session_state["workspace_state"]
        self.assertEqual(["user", "assistant"], [m.role for m in state.messages])
        self.assertEqual("demo-model-b", state.messages[-1].model_id)
        self.assertIn("ia-cmp", _html(at))
        old_session = state.session_id

        at = _button(at, "שיחה חדשה").click().run()
        state = at.session_state["workspace_state"]
        self.assertEqual([], state.messages)
        self.assertNotEqual(old_session, state.session_id)

    def test_check_blocked_invoice_then_hold_in_one_click(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            app, scripted = _live_app(tmp_dir, [
                AssistantMessage(role="assistant", tool_calls=[_call("c1", "match_invoice", '{"inv_id":"INV-003"}')]),
                AssistantMessage(role="assistant", content="נמצאו שני פערים.\n[answered recommend=hold]"),
            ])
            at = _run(app)
            self.assertEqual(5, len([b for b in at.button if b.key and b.key.startswith("sample_q_")]))
            self.assertEqual(120, len(at.dataframe[0].value))

            at = _ask(at, "בדוק את INV-003")
            self.assertFalse(at.exception)
            html = _html(at)
            # status, both gaps with tool-computed differences, and the three documents
            self.assertIn("חסומה", html)
            self.assertIn("+0.50 ₪ (+5%)", html)
            self.assertIn("+20 (+25%)", html)
            for doc_id in ("PO-003", "GR-003", "INV-003"):
                self.assertIn(doc_id, html)
            self.assertEqual(4, html.count('class="ia-hl"'))
            # the trace shows only what the model called
            answer = at.session_state["workspace_state"].messages[-1].answer
            self.assertEqual(["match_invoice"], [c.tool for c in answer.trace])
            self.assertEqual("hold", answer.recommended)
            self.assertEqual("primary", _button(at, "השהה").proto.type)
            self.assertFalse((Path(tmp_dir) / "decisions.csv").exists())

            at = _button(at, "השהה").click().run()
            recorded = (Path(tmp_dir) / "decisions.csv").read_text(encoding="utf-8")
            self.assertIn("INV-003,hold", recorded)
            self.assertIn("⏸️ הושהתה", list(at.dataframe[0].value["סיבה / החלטה"]))
            self.assertEqual([], [b for b in at.button if b.label == "השהה"])

    def test_approving_a_blocked_invoice_needs_a_second_click(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            app, _ = _live_app(tmp_dir, [
                AssistantMessage(role="assistant", tool_calls=[_call("c1", "match_invoice", '{"inv_id":"INV-002"}')]),
                AssistantMessage(role="assistant", content="כמות חורגת.\n[answered recommend=hold]"),
            ])
            at = _ask(_run(app), "בדוק את INV-002")
            at = _button(at, "אשר").click().run()
            self.assertFalse((Path(tmp_dir) / "decisions.csv").exists())
            self.assertIn("למרות הפערים", at.warning[0].value)
            at = _button(at, "אשר למרות הפערים").click().run()
            self.assertIn("INV-002,approve", (Path(tmp_dir) / "decisions.csv").read_text(encoding="utf-8"))

    def test_batch_proposals_are_confirmed_one_by_one_or_all(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            app, scripted = _live_app(tmp_dir, [
                AssistantMessage(role="assistant", tool_calls=[
                    _call("w1", "record_decision", '{"inv_id":"INV-001","decision":"approve","reason":"תואמת"}'),
                    _call("w2", "record_decision", '{"inv_id":"INV-031","decision":"approve","reason":"תואמת"}'),
                    _call("w3", "record_decision", '{"inv_id":"INV-032","decision":"approve","reason":"תואמת"}'),
                ]),
            ])
            at = _ask(_run(app), "תאשר את INV-001, INV-031 ו-INV-032")
            state = at.session_state["workspace_state"]
            self.assertEqual("INV-001", state.pending_action.inv_id)
            self.assertEqual(["INV-031", "INV-032"], [d.inv_id for d in state.queued])
            self.assertFalse((Path(tmp_dir) / "decisions.csv").exists())

            at = _button(at, "בטל").click().run()
            self.assertEqual("INV-031", at.session_state["workspace_state"].pending_action.inv_id)
            at = _button(at, "אשר את כל 2").click().run()
            recorded = (Path(tmp_dir) / "decisions.csv").read_text(encoding="utf-8")
            self.assertNotIn("INV-001", recorded)
            self.assertIn("INV-031,approve", recorded)
            self.assertIn("INV-032,approve", recorded)
            self.assertIsNone(at.session_state["workspace_state"].pending_action)

    def test_selected_row_is_context_only_when_no_invoice_is_named(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            app, scripted = _live_app(tmp_dir, [
                AssistantMessage(role="assistant", content="לאיזו חשבונית?\n[clarify]"),
                AssistantMessage(role="assistant", content="לאיזו חשבונית?\n[clarify]"),
            ])
            at = _run(app)
            at.session_state["workspace_state"].selected_inv_id = "INV-007"
            at = _ask(at, "מה הבעיה בחשבונית הזו?")
            self.assertTrue(scripted.user_messages[-1].startswith("Selected invoice: INV-007"))
            at = _ask(at, "בדוק את INV-001")
            self.assertEqual("בדוק את INV-001", scripted.user_messages[-1])

    def test_selected_row_bar_checks_in_one_click_and_clears(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            app, scripted = _live_app(tmp_dir, [
                AssistantMessage(role="assistant", tool_calls=[_call("c1", "match_invoice", '{"inv_id":"7"}')]),
                AssistantMessage(role="assistant", content="אין הזמנת רכש.\n[answered recommend=hold]"),
            ])
            at = _run(app)
            self.assertEqual([], [b for b in at.button if b.label == "בדוק אותה"])
            at.session_state["workspace_state"].selected_inv_id = "INV-007"
            at = at.run()
            self.assertIn("INV-007", _html(at))
            self.assertIn("אין הזמנה", _html(at))
            at = _button(at, "בדוק אותה").click().run()
            self.assertEqual("בדוק את INV-007", scripted.user_messages[0])
            answer = at.session_state["workspace_state"].messages[-1].answer
            self.assertEqual("INV-007", answer.trace[0].args.inv_id)   # "7" was resolved
            at = _button(at, "נקה בחירה").click().run()
            self.assertIsNone(at.session_state["workspace_state"].selected_inv_id)

    def test_number_only_question_is_understood(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            app, scripted = _live_app(tmp_dir, [
                AssistantMessage(role="assistant", tool_calls=[_call("c1", "match_invoice", '{"inv_id":"2"}')]),
                AssistantMessage(role="assistant", content="כמות חורגת.\n[answered recommend=hold]"),
            ])
            at = _run(app)
            at.session_state["workspace_state"].selected_inv_id = "INV-010"
            at = _ask(at, "בבקשה תבדוק את 2")
            self.assertEqual("בבקשה תבדוק את 2", scripted.user_messages[0])  # selection not mixed in
            self.assertIn("GR-002", _html(at))
            self.assertIn("+20 (+25%)", _html(at))

    def test_rate_limit_shows_a_hebrew_message_and_no_traceback(self) -> None:
        from agent.models import ProviderError
        from contracts.contract import Fault

        class _Limited:
            def __call__(self, *args, **kwargs):
                raise ProviderError(Fault(code="rate_limited", message="quota", retryable=True))

        with TemporaryDirectory() as tmp_dir:
            app = create_live_app(
                settings=Settings(_env_file=None, gemini_api_key="test-key"),
                decisions_path=Path(tmp_dir) / "decisions.csv",
                complete_fn=_Limited(),
            )
            at = _ask(_run(app), "בדוק את INV-001")
            self.assertFalse(at.exception)
            self.assertTrue(any("מכסת" in e.value or "קצב" in e.value for e in at.error))

    def test_failed_queue_promotion_keeps_remaining_queue_recoverable(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            app, _ = _live_app(tmp_dir, [
                AssistantMessage(role="assistant", tool_calls=[
                    _call("w1", "record_decision", '{"inv_id":"INV-001","decision":"approve","reason":"תואמת"}'),
                    _call("w2", "record_decision", '{"inv_id":"INV-031","decision":"approve","reason":"תואמת"}'),
                    _call("w3", "record_decision", '{"inv_id":"INV-032","decision":"approve","reason":"תואמת"}'),
                ]),
            ])
            real_propose = app.propose
            failures_left = {"INV-031": 1}

            def flaky_propose(req):
                if failures_left.get(req.draft.inv_id, 0) > 0:
                    failures_left[req.draft.inv_id] -= 1
                    return Failed(
                        ok=False,
                        error=Fault(code="tool_failed", message="temporary failure", retryable=True),
                    )
                return real_propose(req)

            app.propose = flaky_propose
            at = _ask(_run(app), "תאשר את INV-001, INV-031 ו-INV-032")
            state = at.session_state["workspace_state"]
            self.assertEqual("INV-001", state.pending_action.inv_id)
            self.assertEqual(["INV-031", "INV-032"], [d.inv_id for d in state.queued])

            at = _button(at, "אשר רישום").click().run()
            self.assertFalse(at.exception)
            recorded = (Path(tmp_dir) / "decisions.csv").read_text(encoding="utf-8")
            self.assertIn("INV-001,approve", recorded)
            state = at.session_state["workspace_state"]
            self.assertIsNone(state.pending_action)
            self.assertEqual(["INV-031", "INV-032"], [d.inv_id for d in state.queued])
            self.assertTrue(at.error)
            self.assertIn("נסה שוב", [b.label for b in at.button])
            self.assertIn("דלג", [b.label for b in at.button])
            self.assertIn("בטל את התור", [b.label for b in at.button])

            at = _button(at, "נסה שוב").click().run()
            self.assertFalse(at.exception)
            state = at.session_state["workspace_state"]
            self.assertEqual("INV-031", state.pending_action.inv_id)
            self.assertEqual(["INV-032"], [d.inv_id for d in state.queued])
            self.assertEqual([], list(at.error))
            self.assertIn("אשר רישום", [b.label for b in at.button])

    def test_list_answer_table_shows_only_invoices_named_in_reply(self) -> None:
        expected_ids = {"INV-005", "INV-006", "INV-016", "INV-017", "INV-022", "INV-023"}
        with TemporaryDirectory() as tmp_dir:
            app, _ = _live_app(tmp_dir, [
                AssistantMessage(role="assistant", tool_calls=[_call("c1", "list_invoices", "{}")]),
                AssistantMessage(
                    role="assistant",
                    content=(
                        "נמצאו 6 חשבוניות כפולות: INV-005, INV-006, INV-016, INV-017, "
                        "INV-022, INV-023.\n[answered]"
                    ),
                ),
            ])
            at = _ask(_run(app), "יש חשבוניות כפולות?")
            self.assertFalse(at.exception)
            self.assertEqual(120, len(at.dataframe[0].value))
            answer_df = at.dataframe[1].value
            self.assertEqual(6, len(answer_df))
            self.assertEqual(expected_ids, set(answer_df["חשבונית"]))
            answer = at.session_state["workspace_state"].messages[-1].answer
            self.assertEqual(120, len(answer.rows))


if __name__ == "__main__":
    unittest.main()

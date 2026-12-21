"""Tests for Epic 3 Task 3 accountant decision actions and Decisions tab."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

from pydantic import TypeAdapter
from streamlit.testing.v1 import AppTest

from contracts.contract import Pending, Propose, Resolve, Resolution, Result, Session
from ui.decisions import (
    build_decisions_table,
    build_proposal_view,
    fetch_decisions,
    propose_decision,
    resolve_pending_decision,
)
from ui.workspace import (
    FixtureApp,
    init_workspace,
    select_invoice,
    start_new_conversation,
)

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES_DIR = ROOT / "contracts" / "examples"


class _SpyDecisionApp(FixtureApp):
    """FixtureApp spy that tracks propose and resolve calls."""

    def __init__(self) -> None:
        super().__init__()
        self.propose_calls: list[Propose] = []
        self.resolve_calls: list[Resolve] = []

    def propose(self, args: Propose) -> Result[Pending]:
        self.propose_calls.append(args)
        return super().propose(args)

    def resolve(self, args: Resolve) -> Result[Resolution]:
        self.resolve_calls.append(args)
        return super().resolve(args)


class DecisionsUnitTests(unittest.TestCase):
    def test_actions_examples_validate(self) -> None:
        entries = json.loads((EXAMPLES_DIR / "actions.json").read_text(encoding="utf-8"))
        propose_entry = next(e for e in entries if e["operation"] == "App.propose")
        propose_res = TypeAdapter(Result[Pending]).validate_json(
            json.dumps(propose_entry["output"])
        )
        self.assertTrue(propose_res.ok)
        view = build_proposal_view(propose_res.data)
        self.assertEqual("INV-2", view.inv_id)
        self.assertEqual("hold", view.decision)
        self.assertEqual("חויבו 100 והתקבלו 80", view.reason)

    def test_propose_then_cancel_leaves_decisions_unchanged(self) -> None:
        app = _SpyDecisionApp()
        state = init_workspace(app)
        select_invoice(state, "INV-2")

        prop_res = propose_decision(app, state, state.selected_inv_id, "hold", "חויבו 100 והתקבלו 80")
        self.assertTrue(prop_res.ok)
        self.assertIsNotNone(state.pending_action)

        # Decisions list must still be empty before explicit confirmation
        before_list = fetch_decisions(app, state.session_id)
        self.assertTrue(before_list.ok)
        self.assertEqual([], before_list.data)

        cancel_res = resolve_pending_decision(app, state, "cancel")
        self.assertIsNotNone(cancel_res)
        assert cancel_res is not None
        self.assertTrue(cancel_res.ok)
        self.assertEqual("cancelled", cancel_res.data.state)
        self.assertIsNone(cancel_res.data.call)
        self.assertIsNone(state.pending_action)

        after_list = fetch_decisions(app, state.session_id)
        self.assertTrue(after_list.ok)
        self.assertEqual([], after_list.data)

    def test_propose_then_confirm_and_double_click_idempotency(self) -> None:
        app = _SpyDecisionApp()
        state = init_workspace(app)
        select_invoice(state, "INV-2")

        prop_res = propose_decision(app, state, "INV-2", "hold", "חויבו 100 והתקבלו 80")
        self.assertTrue(prop_res.ok)
        action_id = prop_res.data.action_id

        first = resolve_pending_decision(app, state, "confirm")
        self.assertIsNotNone(first)
        assert first is not None
        self.assertTrue(first.ok)
        self.assertEqual("recorded", first.data.state)
        assert first.data.call is not None and first.data.call.result.ok
        first_decision_id = first.data.call.result.data.decision_id

        # Second UI click / rerun must be a no-op
        second = resolve_pending_decision(app, state, "confirm")
        self.assertIsNone(second)
        self.assertEqual(1, len(app.resolve_calls))

        # Direct duplicate resolve on the adapter also stays idempotent
        direct_dup = app.resolve(
            Resolve(
                session_id=state.session_id,
                request_id="dup-req-2",
                action_id=action_id,
                choice="confirm",
            )
        )
        self.assertTrue(direct_dup.ok)
        assert direct_dup.data.call is not None and direct_dup.data.call.result.ok
        self.assertEqual(first_decision_id, direct_dup.data.call.result.data.decision_id)

        # Trying to reverse an already-confirmed action returns conflict
        conflict = app.resolve(
            Resolve(
                session_id=state.session_id,
                request_id="reverse-req-3",
                action_id=action_id,
                choice="cancel",
            )
        )
        self.assertFalse(conflict.ok)
        self.assertEqual("conflict", conflict.error.code)

        decisions = fetch_decisions(app, state.session_id)
        self.assertTrue(decisions.ok)
        self.assertEqual(1, len(decisions.data))
        table = build_decisions_table(decisions.data)
        self.assertEqual(1, len(table))
        self.assertEqual("INV-2", table[0]["מזהה חשבונית"])
        self.assertEqual("השהיה", table[0]["החלטה"])
        self.assertEqual("חויבו 100 והתקבלו 80", table[0]["נימוק"])

    def test_all_three_decisions_and_validation(self) -> None:
        app = _SpyDecisionApp()
        state = init_workspace(app)

        # Missing invoice
        no_inv = propose_decision(app, state, None, "approve", "תקין")
        self.assertFalse(no_inv.ok)
        self.assertEqual("invalid_input", no_inv.error.code)
        self.assertEqual(0, len(app.propose_calls))

        # Empty reason
        select_invoice(state, "INV-1")
        no_reason = propose_decision(app, state, "INV-1", "approve", "   ")
        self.assertFalse(no_reason.ok)
        self.assertEqual("invalid_input", no_reason.error.code)
        self.assertEqual(0, len(app.propose_calls))

        for inv_id, decision, reason in (
            ("INV-1", "approve", "כל המסמכים תואמים"),
            ("INV-2", "hold", "חויבו 100 והתקבלו 80"),
            ("INV-3", "reject", "פער כמות ומחיר"),
        ):
            select_invoice(state, inv_id)
            p = propose_decision(app, state, inv_id, decision, reason)
            self.assertTrue(p.ok)
            r = resolve_pending_decision(app, state, "confirm")
            self.assertIsNotNone(r)
            assert r is not None and r.ok

        listed = app.list_decisions(Session(session_id=state.session_id))
        self.assertTrue(listed.ok)
        self.assertEqual(3, len(listed.data))
        self.assertEqual(["approve", "hold", "reject"], [d.decision for d in listed.data])

    def test_reset_invalidates_pending_action(self) -> None:
        app = _SpyDecisionApp()
        state = init_workspace(app)
        select_invoice(state, "INV-2")
        prop_res = propose_decision(app, state, "INV-2", "hold", "חויבו 100 והתקבלו 80")
        self.assertTrue(prop_res.ok)
        old_action_id = prop_res.data.action_id

        reset_res = start_new_conversation(app, state)
        self.assertTrue(reset_res.ok)
        self.assertIsNone(state.pending_action)

        stale = app.resolve(
            Resolve(
                session_id=state.session_id,
                request_id="after-reset",
                action_id=old_action_id,
                choice="confirm",
            )
        )
        self.assertFalse(stale.ok)
        self.assertEqual("stale_action", stale.error.code)


class StreamlitDecisionsTests(unittest.TestCase):
    def test_streamlit_propose_cancel_confirm_and_rerun_idempotency(self) -> None:
        at = AppTest.from_file(str(ROOT / "ui" / "app.py"), default_timeout=15)
        at.session_state["invoice_app"] = FixtureApp()
        at.run()
        self.assertFalse(at.exception)

        # Select INV-2 via sample question button
        inv2_btn = next(b for b in at.button if b.key == "sample_q_1")
        inv2_btn.click().run()
        self.assertFalse(at.exception)

        # Enter reason and propose hold
        reason_input = next(t for t in at.text_input if t.key == "decision_reason_input")
        reason_input.set_value("חויבו 100 והתקבלו 80").run()
        hold_btn = next(b for b in at.button if b.key == "propose_hold_btn")
        hold_btn.click().run()
        self.assertFalse(at.exception)

        # Proposal details must be visible before confirmation
        markdown_texts = " ".join(m.value for m in at.markdown)
        self.assertIn("INV-2", markdown_texts)
        self.assertIn("השהיה", markdown_texts)
        self.assertIn("חויבו 100 והתקבלו 80", markdown_texts)

        # Cancel leaves decisions list empty
        cancel_btn = next(b for b in at.button if b.key == "cancel_decision_btn")
        cancel_btn.click().run()
        self.assertFalse(at.exception)
        app = at.session_state["invoice_app"]
        state = at.session_state["workspace_state"]
        decisions_after_cancel = app.list_decisions(Session(session_id=state.session_id))
        self.assertTrue(decisions_after_cancel.ok)
        self.assertEqual([], decisions_after_cancel.data)

        # Propose again and confirm
        reason_input = next(t for t in at.text_input if t.key == "decision_reason_input")
        reason_input.set_value("חויבו 100 והתקבלו 80").run()
        hold_btn = next(b for b in at.button if b.key == "propose_hold_btn")
        hold_btn.click().run()
        confirm_btn = next(b for b in at.button if b.key == "confirm_decision_btn")
        confirm_btn.click().run()
        self.assertFalse(at.exception)

        decisions_after_confirm = app.list_decisions(Session(session_id=state.session_id))
        self.assertTrue(decisions_after_confirm.ok)
        self.assertEqual(1, len(decisions_after_confirm.data))
        self.assertEqual("INV-2", decisions_after_confirm.data[0].inv_id)
        self.assertEqual("hold", decisions_after_confirm.data[0].decision)

        # Additional Streamlit rerun must not create another decision
        at.run()
        self.assertFalse(at.exception)
        decisions_after_rerun = app.list_decisions(Session(session_id=state.session_id))
        self.assertTrue(decisions_after_rerun.ok)
        self.assertEqual(1, len(decisions_after_rerun.data))

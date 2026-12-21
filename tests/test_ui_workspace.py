"""Tests for the Epic 3 Task 1 Hebrew RTL invoice workspace."""
from __future__ import annotations

import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

from contracts.contract import Empty, Filters, Turn, TurnResult
from ui.workspace import (
    SAMPLE_QUESTIONS,
    FixtureApp,
    init_workspace,
    select_invoice,
    select_sample_question,
    send_question,
    start_new_conversation,
)

ROOT = Path(__file__).resolve().parents[1]


class _SpyApp(FixtureApp):
    """FixtureApp wrapper that records Turn payloads passed to chat."""

    def __init__(self) -> None:
        super().__init__()
        self.recorded_turns: list[Turn] = []

    def chat(self, args: Turn) -> TurnResult:
        self.recorded_turns.append(args)
        return super().chat(args)


class WorkspaceUnitTests(unittest.TestCase):
    def test_sample_questions_count(self) -> None:
        self.assertGreaterEqual(len(SAMPLE_QUESTIONS), 3)
        self.assertLessEqual(len(SAMPLE_QUESTIONS), 5)

    def test_fixture_app_lists_invoices_and_models(self) -> None:
        app = FixtureApp()
        all_rows = app.list_invoices(Filters())
        self.assertTrue(all_rows.ok)
        self.assertEqual(["INV-1", "INV-2", "INV-3"], [r.inv_id for r in all_rows.data])

        blocked_rows = app.list_invoices(Filters(status="blocked"))
        self.assertTrue(blocked_rows.ok)
        self.assertEqual(["INV-2", "INV-3"], [r.inv_id for r in blocked_rows.data])

        models = app.list_models(Empty())
        self.assertTrue(models.ok)
        self.assertEqual(["demo-model-a", "demo-model-b"], [m.model_id for m in models.data])

    def test_row_selection_and_send_with_session_and_model(self) -> None:
        app = _SpyApp()
        state = init_workspace(app)
        initial_session = state.session_id
        state.selected_model_id = "demo-model-b"

        select_invoice(state, "INV-2")
        self.assertEqual("INV-2", state.selected_inv_id)
        self.assertIn("INV-2", state.draft_question)

        result = send_question(app, state, state.draft_question)
        self.assertTrue(result.ok)
        self.assertEqual(1, len(app.recorded_turns))

        turn = app.recorded_turns[0]
        self.assertEqual(initial_session, turn.session_id)
        self.assertEqual("demo-model-b", turn.model_id)
        self.assertEqual("INV-2", turn.selected_inv_id)
        self.assertEqual(2, len(state.messages))
        self.assertEqual("user", state.messages[0].role)
        self.assertEqual("assistant", state.messages[1].role)
        self.assertIn("100", state.messages[1].text)
        self.assertIn("80", state.messages[1].text)

    def test_sample_question_and_new_conversation_reset(self) -> None:
        app = _SpyApp()
        state = init_workspace(app)
        old_session = state.session_id

        select_sample_question(state, SAMPLE_QUESTIONS[2])
        self.assertEqual("INV-3", state.selected_inv_id)
        self.assertEqual(SAMPLE_QUESTIONS[2], state.draft_question)

        res = send_question(app, state, state.draft_question)
        self.assertTrue(res.ok)
        self.assertEqual(2, len(state.messages))

        reset_res = start_new_conversation(app, state)
        self.assertTrue(reset_res.ok)
        self.assertNotEqual(old_session, state.session_id)
        self.assertEqual([], state.messages)
        self.assertIsNone(state.selected_inv_id)
        self.assertEqual("", state.draft_question)


class StreamlitWorkspaceTests(unittest.TestCase):
    def test_streamlit_app_smoke_flow(self) -> None:
        at = AppTest.from_file(str(ROOT / "ui" / "app.py"), default_timeout=15)
        at.session_state["invoice_app"] = FixtureApp()
        at.run()
        self.assertFalse(at.exception)

        # Verify model selector and sample question buttons render
        self.assertEqual(1, len(at.selectbox))
        self.assertEqual("demo-model-a", at.selectbox[0].value)
        sample_buttons = [b for b in at.button if b.key and b.key.startswith("sample_q_")]
        self.assertEqual(len(SAMPLE_QUESTIONS), len(sample_buttons))

        # Select second model in sidebar
        at.selectbox[0].select("demo-model-b").run()
        self.assertFalse(at.exception)
        active_session_id = at.session_state["workspace_state"].session_id

        # Click sample question for INV-2
        sample_buttons[1].click().run()
        self.assertFalse(at.exception)
        self.assertEqual("בדוק את INV-2", at.text_input[0].value)

        # Submit the form
        submit_btn = next(b for b in at.button if "שלח" in b.label)
        submit_btn.click().run()
        self.assertFalse(at.exception)

        # Verify chat history and recorded model_id/session_id
        state = at.session_state["workspace_state"]
        self.assertEqual(active_session_id, state.session_id)
        self.assertEqual("demo-model-b", state.selected_model_id)
        self.assertEqual(2, len(state.messages))
        self.assertTrue(all(m.model_id == "demo-model-b" for m in state.messages))

        chat_texts = [el.value for msg in at.chat_message for el in msg.markdown]
        self.assertTrue(any("INV-2" in t for t in chat_texts))
        self.assertTrue(any("100" in t and "80" in t for t in chat_texts))

        # Start a new conversation
        new_conv_btn = next(b for b in at.button if b.label == "שיחה חדשה")
        new_conv_btn.click().run()
        self.assertFalse(at.exception)
        self.assertEqual(0, len(at.chat_message))
        self.assertNotEqual(active_session_id, at.session_state["workspace_state"].session_id)

    def test_streamlit_table_selection_does_not_override_sample_or_reset(self) -> None:
        at = AppTest.from_file(str(ROOT / "ui" / "app.py"), default_timeout=15)
        at.session_state["invoice_app"] = FixtureApp()
        at.run()
        self.assertFalse(at.exception)

        initial_table_key = at.dataframe[0].key
        at.session_state[initial_table_key] = {
            "selection": {"rows": [0], "columns": [], "cells": []}
        }
        at.run()
        self.assertFalse(at.exception)
        self.assertEqual("INV-1", at.session_state["workspace_state"].selected_inv_id)
        self.assertEqual("בדוק את INV-1", at.text_input[0].value)

        sample_buttons = [b for b in at.button if b.key and b.key.startswith("sample_q_")]
        sample_buttons[1].click().run()
        self.assertFalse(at.exception)
        self.assertEqual("INV-2", at.session_state["workspace_state"].selected_inv_id)
        self.assertEqual("בדוק את INV-2", at.text_input[0].value)

        new_conv_btn = next(b for b in at.button if b.label == "שיחה חדשה")
        new_conv_btn.click().run()
        self.assertFalse(at.exception)
        self.assertIsNone(at.session_state["workspace_state"].selected_inv_id)
        self.assertEqual("", at.text_input[0].value)
        self.assertNotEqual(initial_table_key, at.dataframe[0].key)

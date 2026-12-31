"""Tests for the single system prompt, answer tags and the live turn behaviour."""
from __future__ import annotations

from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from agent.models import AssistantMessage, FunctionCall, ProviderError, ToolCall
from agent.prompts import (
    CLARIFY_FALLBACK_HE,
    NO_ANSWER_FALLBACK_HE,
    build_system_prompt,
    parse_final_text,
)
from agent.service import create_live_app
from agent.settings import Settings
from contracts.contract import Empty, Fault, Resolve, Session, Turn


def _call(call_id: str, name: str, arguments: str) -> ToolCall:
    return ToolCall(id=call_id, type="function", function=FunctionCall(name=name, arguments=arguments))


class _Scripted:
    """Fake complete_fn that returns scripted messages and records what it was sent."""

    def __init__(self, responses: list) -> None:
        self._responses = list(responses)
        self.calls: list[list[dict]] = []

    def __call__(self, settings, messages, tools, *, model_id=None, client=None):
        del settings, tools, model_id, client
        self.calls.append([dict(m) for m in messages])
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class FinalTextTests(unittest.TestCase):
    def test_trailing_and_leading_tags_are_removed(self) -> None:
        cases = [
            ("החשבונית תואמת.\n[answered recommend=approve]", "answered", "החשבונית תואמת.", "approve"),
            ("[answered] INV-002 חסומה.", "answered", "INV-002 חסומה.", None),
            ("לאיזו חשבונית הכוונה?\n[clarify]", "clarify", "לאיזו חשבונית הכוונה?", None),
            ("הסיבה לא מופיעה במסמכים. [NO_ANSWER]", "no_answer", "הסיבה לא מופיעה במסמכים.", None),
            ("המחיר חורג.\n[answered, recommend: hold]", "answered", "המחיר חורג.", "hold"),
            ("תשובה בלי תג", "answered", "תשובה בלי תג", None),
        ]
        for raw, state, text, recommended in cases:
            with self.subTest(raw=raw):
                final = parse_final_text(raw)
                self.assertEqual((state, text, recommended), (final.state, final.text, final.recommended))

    def test_tag_without_text_gets_a_hebrew_fallback(self) -> None:
        self.assertEqual(CLARIFY_FALLBACK_HE, parse_final_text("[clarify]").text)
        self.assertEqual(NO_ANSWER_FALLBACK_HE, parse_final_text("[no_answer]").text)

    def test_only_the_tag_sets_the_state(self) -> None:
        """A correct answer to a 'why did the price rise' question is not overridden."""
        final = parse_final_text("המחיר בחשבונית 10.21 ₪ מול 10.00 ₪ בהזמנה.\n[answered recommend=hold]")
        self.assertEqual("answered", final.state)
        self.assertEqual("hold", final.recommended)

    def test_prompt_states_the_date_and_weekday(self) -> None:
        prompt = build_system_prompt(date(2026, 12, 3))
        self.assertIn("Today is 2026-12-03 (Thursday)", prompt)
        self.assertNotIn("{", prompt)

    def test_prompt_pins_the_hebrew_word_for_hold(self) -> None:
        prompt = build_system_prompt(date(2026, 12, 3))
        self.assertIn('hold is "להשהות" / "השהיה"', prompt)
        self.assertIn('Never write "להחזיק"', prompt)

    def test_prompt_pins_the_hebrew_word_for_blocked(self) -> None:
        prompt = build_system_prompt(date(2026, 12, 3))
        self.assertIn('status "blocked" is "סותרת"', prompt)
        self.assertIn('Never write "חסומה"', prompt)


class LiveTurnTests(unittest.TestCase):
    def _app(self, responses: list, tmp_dir: str, **settings_kwargs):
        scripted = _Scripted(responses)
        settings = Settings(_env_file=None, **settings_kwargs)
        app = create_live_app(
            settings=settings,
            decisions_path=Path(tmp_dir) / "decisions.csv",
            complete_fn=scripted,
        )
        return app, scripted, settings, app.new_session(Empty()).data.session_id

    def test_scenario_date_defaults_to_the_dataset_and_can_be_pinned(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            app, _, _, _ = self._app([], tmp_dir)
            self.assertEqual(date(2026, 12, 3), app.today)
            pinned, _, _, _ = self._app([], tmp_dir, agent_today=date(2026, 11, 15))
            self.assertEqual(date(2026, 11, 15), pinned.today)

    def test_recommendation_and_state_come_from_the_tag(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            app, scripted, settings, sid = self._app([
                AssistantMessage(role="assistant", tool_calls=[_call("c1", "match_invoice", '{"inv_id":"INV-004"}')]),
                AssistantMessage(role="assistant", content="המחיר 10.21 ₪ מול 10.00 ₪.\n[answered recommend=hold]"),
            ], tmp_dir)
            res = app.chat(Turn(session_id=sid, request_id="t1", model_id=settings.primary_model,
                                message="למה המחיר עלה ב-INV-004 לעומת ההזמנה?"))
            self.assertTrue(res.ok)
            self.assertEqual("answered", res.data.state)
            self.assertEqual("hold", res.data.recommended)
            self.assertEqual("המחיר 10.21 ₪ מול 10.00 ₪.", res.data.text)
            gap = res.data.matches[0].gaps[0]
            self.assertEqual((21, 2.1, 2.0), (gap.delta, gap.delta_pct, gap.tolerance_pct))
            # The model saw the tool-computed percentage, so it has nothing to calculate.
            self.assertIn('"delta_pct":2.1', scripted.calls[1][-1]["content"])

    def test_document_referenced_by_number_is_resolved_before_the_tool_runs(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            app, scripted, settings, sid = self._app([
                AssistantMessage(role="assistant", tool_calls=[
                    _call("c1", "match_invoice", '{"inv_id":"2"}'),
                    _call("c2", "get_document", '{"doc_type":"gr","doc_id":"קבלה 2"}'),
                ]),
                AssistantMessage(role="assistant", content="כמות חורגת.\n[answered recommend=hold]"),
                AssistantMessage(role="assistant", tool_calls=[
                    _call("w1", "record_decision", '{"inv_id":"invoice 2","decision":"hold","reason":"כמות"}'),
                ]),
            ], tmp_dir)
            res = app.chat(Turn(session_id=sid, request_id="t1", model_id=settings.primary_model,
                                message="בבקשה תבדוק את 2"))
            self.assertTrue(res.ok)
            self.assertEqual(["INV-002", "GR-002"],
                             [c.args.inv_id if c.tool == "match_invoice" else c.args.doc_id for c in res.data.trace])
            self.assertTrue(all(c.result.ok for c in res.data.trace))
            self.assertIn('"status":"blocked"', scripted.calls[1][-2]["content"])

            held = app.chat(Turn(session_id=sid, request_id="t2", model_id=settings.primary_model,
                                 message="תשהה את 2"))
            self.assertEqual("INV-002", held.data.pending.inv_id)

    def test_unknown_number_is_reported_by_the_tool(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            app, scripted, settings, sid = self._app([
                AssistantMessage(role="assistant", tool_calls=[_call("c1", "match_invoice", '{"inv_id":"999"}')]),
                AssistantMessage(role="assistant", content="אין חשבונית 999.\n[no_answer]"),
            ], tmp_dir)
            res = app.chat(Turn(session_id=sid, request_id="t1", model_id=settings.primary_model,
                                message="תבדוק את 999"))
            self.assertEqual("no_answer", res.data.state)
            self.assertFalse(res.data.trace[0].result.ok)

    def test_batch_request_queues_one_proposal_per_invoice(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            app, _, settings, sid = self._app([
                AssistantMessage(role="assistant", tool_calls=[
                    _call("w1", "record_decision", '{"inv_id":"INV-001","decision":"approve","reason":"תואמת"}'),
                    _call("w2", "record_decision", '{"inv_id":"INV-031","decision":"approve","reason":"תואמת"}'),
                    _call("w3", "record_decision", '{"inv_id":"INV-001","decision":"approve","reason":"כפול"}'),
                ]),
            ], tmp_dir)
            res = app.chat(Turn(session_id=sid, request_id="t1", model_id=settings.primary_model,
                                message="תאשר את INV-001 ואת INV-031"))
            self.assertTrue(res.ok)
            self.assertEqual("awaiting_confirmation", res.data.state)
            self.assertEqual("INV-001", res.data.pending.inv_id)
            self.assertEqual(["INV-031"], [item.inv_id for item in res.data.queued])
            self.assertIn("אישור", res.data.text)
            self.assertEqual([], app.list_decisions(Session(session_id=sid)).data)

            confirmed = app.resolve(Resolve(session_id=sid, request_id="r1",
                                            action_id=res.data.pending.action_id, choice="confirm"))
            self.assertEqual("recorded", confirmed.data.state)
            self.assertEqual(["INV-001"], [d.inv_id for d in app.list_decisions(Session(session_id=sid)).data])

    def test_proposal_for_unknown_invoice_goes_back_to_the_model(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            app, scripted, settings, sid = self._app([
                AssistantMessage(role="assistant", tool_calls=[
                    _call("w1", "record_decision", '{"inv_id":"INV-999","decision":"hold","reason":"בדיקה"}'),
                ]),
                AssistantMessage(role="assistant", content="החשבונית INV-999 לא קיימת.\n[no_answer]"),
            ], tmp_dir)
            res = app.chat(Turn(session_id=sid, request_id="t1", model_id=settings.primary_model,
                                message="תשהה את INV-999"))
            self.assertTrue(res.ok)
            self.assertEqual("no_answer", res.data.state)
            self.assertIsNone(res.data.pending)
            self.assertIn("not found", scripted.calls[1][-1]["content"])

    def test_rate_limit_is_a_turn_failure_that_keeps_the_trace(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            app, _, settings, sid = self._app([
                AssistantMessage(role="assistant", tool_calls=[_call("c1", "match_invoice", '{"inv_id":"INV-002"}')]),
                ProviderError(Fault(code="rate_limited", message="quota", retryable=True)),
            ], tmp_dir)
            res = app.chat(Turn(session_id=sid, request_id="t1", model_id=settings.primary_model,
                                message="בדוק את INV-002"))
            self.assertFalse(res.ok)
            self.assertEqual("rate_limited", res.error.code)
            self.assertEqual(2, res.model_requests)
            self.assertEqual(["match_invoice"], [call.tool for call in res.trace])

    def test_tag_only_answered_reply_fails_cleanly_without_mutating_history(self) -> None:
        for raw in ("[answered]", "[answered recommend=hold]"):
            with self.subTest(raw=raw), TemporaryDirectory() as tmp_dir:
                app, _, settings, sid = self._app(
                    [AssistantMessage(role="assistant", content=raw)],
                    tmp_dir,
                )
                res = app.chat(
                    Turn(
                        session_id=sid,
                        request_id="t1",
                        model_id=settings.primary_model,
                        message="בדוק את INV-002",
                    )
                )
                self.assertFalse(res.ok)
                self.assertEqual("model_unavailable", res.error.code)
                self.assertTrue(res.error.retryable)
                self.assertEqual([], app._coordinator._sessions[sid].history)


if __name__ == "__main__":
    unittest.main()

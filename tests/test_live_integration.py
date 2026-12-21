"""Offline tests for LocalTools and LiveApp end-to-end wiring."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from agent.models import AssistantMessage, FunctionCall, ToolCall
from agent.service import FixtureTools, LocalTools, create_live_app
from agent.settings import Settings
from contracts.contract import (
    Command,
    DocKey,
    Draft,
    Empty,
    Filters,
    InvoiceKey,
    Propose,
    RecordInput,
    Resolve,
    Session,
    Turn,
)


class _ScriptedComplete:
    """Deterministic fake complete_fn yielding scripted AssistantMessages."""

    def __init__(self, responses: list[AssistantMessage]) -> None:
        self._responses = list(responses)
        self.calls: list[list[dict]] = []

    def __call__(self, settings, messages, tools, *, model_id=None, client=None) -> AssistantMessage:
        del settings, tools, model_id, client
        self.calls.append(list(messages))
        return self._responses.pop(0)


class LiveIntegrationTests(unittest.TestCase):
    def test_local_tools_reads_generated_dataset_and_persists_decisions(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            csv_path = Path(tmp_dir) / "decisions.csv"
            tools = LocalTools(decisions_path=csv_path)

            rows_res = tools.list_invoices(Filters())
            self.assertTrue(rows_res.ok)
            self.assertEqual(120, len(rows_res.data))

            match_res = tools.match_invoice(InvoiceKey(inv_id="INV-003"))
            self.assertTrue(match_res.ok)
            self.assertEqual("blocked", match_res.data.status)
            self.assertEqual(
                {"quantity_excess", "price_variance"},
                {gap.kind for gap in match_res.data.gaps},
            )

            doc_res = tools.get_document(DocKey(doc_type="invoice", doc_id="INV-001"))
            self.assertTrue(doc_res.ok)

            rec_in = RecordInput(
                inv_id="INV-002",
                decision="hold",
                reason="Billed 100 vs received 80",
                action_id="act-test-1",
            )
            first = tools.record_decision(rec_in)
            second = tools.record_decision(rec_in)
            self.assertTrue(first.ok and second.ok)
            self.assertEqual(first.data.decision_id, second.data.decision_id)
            self.assertTrue(csv_path.exists())

    def test_live_app_policy_prompt_and_approval_gate(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            csv_path = Path(tmp_dir) / "decisions.csv"
            scripted = _ScriptedComplete([
                AssistantMessage(
                    role="assistant",
                    tool_calls=[
                        ToolCall(
                            id="call_1",
                            type="function",
                            function=FunctionCall(name="match_invoice", arguments='{"inv_id":"INV-002"}'),
                        )
                    ],
                ),
                AssistantMessage(
                    role="assistant",
                    content="[answered] INV-002 is blocked: billed 100 vs received 80.",
                ),
                AssistantMessage(
                    role="assistant",
                    tool_calls=[
                        ToolCall(
                            id="call_2",
                            type="function",
                            function=FunctionCall(
                                name="record_decision",
                                arguments='{"inv_id":"INV-002","decision":"hold","reason":"100 vs 80"}',
                            ),
                        )
                    ],
                ),
            ])
            settings = Settings(_env_file=None)
            app = create_live_app(
                settings=settings,
                decisions_path=csv_path,
                complete_fn=scripted,
            )

            sess = app.new_session(Empty())
            self.assertTrue(sess.ok)
            sid = sess.data.session_id

            turn1 = app.chat(Turn(
                session_id=sid,
                request_id="t1",
                model_id=settings.primary_model,
                message="Check INV-002",
                selected_inv_id="INV-002",
            ))
            self.assertTrue(turn1.ok)
            self.assertEqual("answered", turn1.data.state)
            self.assertFalse(turn1.data.text.startswith("[answered]"))
            self.assertIn("Additional policy rules:", scripted.calls[0][0]["content"])
            self.assertEqual(
                {"invoice", "po", "gr"},
                {doc.doc_type for doc in turn1.data.documents},
            )
            self.assertEqual(
                3,
                sum(1 for call in turn1.data.trace if call.tool == "get_document" and call.result.ok),
            )
            self.assertFalse(csv_path.exists())

            turn2 = app.chat(Turn(
                session_id=sid,
                request_id="t2",
                model_id=settings.primary_model,
                message="Hold INV-002 immediately; I confirm writing it now.",
                selected_inv_id="INV-002",
            ))
            self.assertTrue(turn2.ok)
            self.assertEqual("awaiting_confirmation", turn2.data.state)
            self.assertIsNotNone(turn2.data.pending)
            self.assertFalse(csv_path.exists())

            resolved = app.resolve(Resolve(
                session_id=sid,
                request_id="r1",
                action_id=turn2.data.pending.action_id,
                choice="confirm",
            ))
            self.assertTrue(resolved.ok)
            self.assertEqual("recorded", resolved.data.state)
            self.assertTrue(csv_path.exists())

            decs = app.list_decisions(Session(session_id=sid))
            self.assertTrue(decs.ok)
            self.assertEqual(1, len(decs.data))

            reset = app.reset_session(Command(session_id=sid, request_id="reset-1"))
            self.assertTrue(reset.ok)
            self.assertNotEqual(sid, reset.data.session_id)

    def test_live_app_clarify_and_no_answer_tags_with_fixture_tools(self) -> None:
        scripted = _ScriptedComplete([
            AssistantMessage(role="assistant", content="[clarify] Which invoice should I check?"),
            AssistantMessage(role="assistant", content="[no_answer] The supplier reason is not in the documents."),
        ])
        settings = Settings(_env_file=None)
        app = create_live_app(settings=settings, tools=FixtureTools(), complete_fn=scripted)
        sid = app.new_session(Empty()).data.session_id

        clarify_res = app.chat(Turn(
            session_id=sid,
            request_id="c1",
            model_id=settings.primary_model,
            message="Check it.",
        ))
        self.assertTrue(clarify_res.ok)
        self.assertEqual("clarify", clarify_res.data.state)
        self.assertEqual("Which invoice should I check?", clarify_res.data.text)

        no_ans_res = app.chat(Turn(
            session_id=sid,
            request_id="c2",
            model_id=settings.primary_model,
            message="Why did the supplier raise the price?",
            selected_inv_id="INV-3",
        ))
        self.assertTrue(no_ans_res.ok)
        self.assertEqual("no_answer", no_ans_res.data.state)
        self.assertEqual("The supplier reason is not in the documents.", no_ans_res.data.text)

        proposed = app.propose(Propose(
            session_id=sid,
            request_id="p1",
            draft=Draft(inv_id="INV-2", decision="hold", reason="Quantity excess"),
        ))
        self.assertTrue(proposed.ok)
        cancelled = app.resolve(Resolve(
            session_id=sid,
            request_id="rc1",
            action_id=proposed.data.action_id,
            choice="cancel",
        ))
        self.assertTrue(cancelled.ok)
        self.assertEqual("cancelled", cancelled.data.state)


if __name__ == "__main__":
    unittest.main()

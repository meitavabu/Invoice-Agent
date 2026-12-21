"""Tests for the App service port, session isolation, reset idempotency, and offline fixtures."""
from __future__ import annotations

import inspect
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch
from typing import get_type_hints

from pydantic import TypeAdapter

from agent.service import AppService, FixtureTools, create_app
from agent.settings import Settings
from contracts.contract import (
    Answer,
    App,
    Command,
    DocCall,
    DocKey,
    Draft,
    Empty,
    Failed,
    Fault,
    Filters,
    Propose,
    Recorded,
    RecordInput,
    Resolve,
    Result,
    Session,
    Success,
    Turn,
    TurnFailure,
    TurnResult,
)

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "contracts" / "examples"


class _CountingTools(FixtureTools):
    """FixtureTools wrapper that counts record_decision writes and can inject a write failure."""

    def __init__(self, *, fail_next_record: bool = False) -> None:
        super().__init__()
        self.record_calls = 0
        self.fail_next_record = fail_next_record

    def record_decision(self, args: RecordInput) -> Result[Recorded]:
        self.record_calls += 1
        if self.fail_next_record:
            self.fail_next_record = False
            return Failed(
                ok=False,
                error=Fault(code="tool_failed", message="Simulated write failure", retryable=True),
            )
        return super().record_decision(args)


class SessionServiceTests(unittest.TestCase):
    def _offline_app(self, **kwargs) -> AppService:
        with patch.dict(os.environ, {}, clear=True):
            settings = Settings(_env_file=None)
        return AppService(settings=settings, **kwargs)

    def test_all_app_signatures_mapped_and_offline_examples_run(self):
        app = create_app(settings=Settings(_env_file=None))
        self.assertIsInstance(app, AppService)

        for name, fn in inspect.getmembers(App, inspect.isfunction):
            if name.startswith("_"):
                continue
            impl = getattr(type(app), name, None)
            self.assertIsNotNone(impl, f"Missing App.{name}")
            proto_hints = get_type_hints(fn, include_extras=True)
            impl_hints = get_type_hints(impl, include_extras=True)
            self.assertEqual(proto_hints["args"], impl_hints["args"], name)
            self.assertEqual(proto_hints["return"], impl_hints["return"], name)

        models_res = app.list_models(Empty())
        self.assertTrue(models_res.ok)
        self.assertEqual(2, len(models_res.data))

        blocked_rows = app.list_invoices(Filters(status="blocked"))
        self.assertTrue(blocked_rows.ok)
        self.assertEqual(["INV-2", "INV-3"], [row.inv_id for row in blocked_rows.data])

        doc_res = app.get_document(DocKey(doc_type="invoice", doc_id="INV-2"))
        self.assertTrue(doc_res.ok)
        self.assertEqual(100, doc_res.data.qty_billed)

        session_id = app.new_session(Empty()).data.session_id
        for filename, expected_gaps in [("invoice-1.json", 0), ("invoice-2.json", 1), ("invoice-3.json", 2)]:
            examples = json.loads((EXAMPLES_DIR / filename).read_text(encoding="utf-8"))
            chat_ex = next(ex for ex in examples if ex["operation"] == "App.chat")
            turn_input = dict(chat_ex["input"], session_id=session_id, request_id=f"req-{filename}")
            turn_res = app.chat(Turn(**turn_input))
            validated = TypeAdapter(TurnResult).validate_python(turn_res)
            self.assertTrue(validated.ok)
            self.assertEqual("answered", validated.data.state)
            self.assertEqual(expected_gaps, len(validated.data.matches[0].gaps))

        inv2_examples = json.loads((EXAMPLES_DIR / "invoice-2.json").read_text(encoding="utf-8"))
        inv2_chat = next(ex for ex in inv2_examples if ex["operation"] == "App.chat")
        inv2_res = app.chat(Turn(**dict(inv2_chat["input"], session_id=session_id, request_id="req-inv2-check")))
        self.assertTrue(inv2_res.ok)
        self.assertEqual(80, inv2_res.data.matches[0].gaps[0].expected)
        self.assertEqual(100, inv2_res.data.matches[0].gaps[0].actual)

    def test_new_session_isolates_history_and_decisions(self):
        seen_histories: list[tuple[str, list[dict]]] = []

        def recording_handler(turn, history, tools, settings, active_inv_id):
            seen_histories.append((turn.session_id, history))
            if turn.message == "check it" and active_inv_id is None:
                return Success[Answer](
                    ok=True,
                    data=Answer(
                        state="clarify",
                        text="Which invoice should be checked?",
                        rows=[],
                        matches=[],
                        documents=[],
                        trace=[],
                        model_requests=1,
                        pending=None,
                    ),
                )
            inv_id = turn.selected_inv_id or active_inv_id or "INV-2"
            return Success[Answer](
                ok=True,
                data=Answer(
                    state="answered",
                    text=f"Checked {inv_id}",
                    rows=[],
                    matches=[],
                    documents=[],
                    trace=[],
                    model_requests=1,
                    pending=None,
                ),
            )

        app = self._offline_app(chat_handler=recording_handler)
        s1 = app.new_session(Empty()).data.session_id
        s2 = app.new_session(Empty()).data.session_id
        self.assertNotEqual(s1, s2)

        model_id = app.list_models(Empty()).data[0].model_id
        t1 = app.chat(Turn(
            session_id=s1,
            request_id="r1",
            model_id=model_id,
            message="Check INV-2",
            selected_inv_id="INV-2",
        ))
        self.assertTrue(t1.ok)

        p1 = app.propose(Propose(
            session_id=s1,
            request_id="p1",
            draft=Draft(inv_id="INV-2", decision="hold", reason="Billed 100 vs received 80"),
        ))
        self.assertTrue(p1.ok)
        c1 = app.resolve(Resolve(
            session_id=s1,
            request_id="c1",
            action_id=p1.data.action_id,
            choice="confirm",
        ))
        self.assertTrue(c1.ok)

        d1 = app.list_decisions(Session(session_id=s1))
        d2 = app.list_decisions(Session(session_id=s2))
        self.assertTrue(d1.ok and d2.ok)
        self.assertEqual(1, len(d1.data))
        self.assertEqual("INV-2", d1.data[0].inv_id)
        self.assertEqual([], d2.data)

        # Session 2 must not see Session 1's history or active invoice.
        t2 = app.chat(Turn(
            session_id=s2,
            request_id="r1",
            model_id=model_id,
            message="check it",
            selected_inv_id=None,
        ))
        self.assertTrue(t2.ok)
        self.assertEqual("clarify", t2.data.state)
        self.assertEqual([], seen_histories[-1][1])

        # Session 1 follow-up sees only Session 1's prior turns.
        t1_followup = app.chat(Turn(
            session_id=s1,
            request_id="r2",
            model_id=model_id,
            message="check it",
            selected_inv_id=None,
        ))
        self.assertTrue(t1_followup.ok)
        self.assertEqual("answered", t1_followup.data.state)
        self.assertEqual("Checked INV-2", t1_followup.data.text)
        self.assertEqual(2, len(seen_histories[-1][1]))

    def test_reset_session_invalidates_old_session_and_pending_with_idempotent_replay(self):
        app = self._offline_app()
        s1 = app.new_session(Empty()).data.session_id
        model_id = app.list_models(Empty()).data[0].model_id

        app.chat(Turn(
            session_id=s1,
            request_id="chat-1",
            model_id=model_id,
            message="Check INV-2",
            selected_inv_id="INV-2",
        ))
        pending = app.propose(Propose(
            session_id=s1,
            request_id="prop-1",
            draft=Draft(inv_id="INV-2", decision="hold", reason="Quantity discrepancy"),
        ))
        self.assertTrue(pending.ok)
        old_action_id = pending.data.action_id

        reset_first = app.reset_session(Command(session_id=s1, request_id="reset-1"))
        self.assertTrue(reset_first.ok)
        s2 = reset_first.data.session_id
        self.assertNotEqual(s1, s2)

        # Replaying reset_session with the same request_id returns the identical result.
        reset_replay = app.reset_session(Command(session_id=s1, request_id="reset-1"))
        self.assertTrue(reset_replay.ok)
        self.assertEqual(reset_first, reset_replay)

        # Reusing the reset request_id with a different operation/content returns conflict.
        conflict = app.propose(Propose(
            session_id=s1,
            request_id="reset-1",
            draft=Draft(inv_id="INV-2", decision="hold", reason="Quantity discrepancy"),
        ))
        self.assertFalse(conflict.ok)
        self.assertEqual("conflict", conflict.error.code)

        # Old session ID is invalidated for new requests.
        old_list = app.list_decisions(Session(session_id=s1))
        self.assertFalse(old_list.ok)
        self.assertEqual("not_found", old_list.error.code)

        old_chat = app.chat(Turn(
            session_id=s1,
            request_id="chat-after-reset",
            model_id=model_id,
            message="Check INV-2",
            selected_inv_id="INV-2",
        ))
        self.assertIsInstance(old_chat, TurnFailure)
        self.assertEqual("not_found", old_chat.error.code)
        self.assertEqual(0, old_chat.model_requests)

        # Old pending action cannot be resolved on old or new session.
        for target_session, req_id in ((s1, "resolve-old-1"), (s2, "resolve-old-2")):
            stale = app.resolve(Resolve(
                session_id=target_session,
                request_id=req_id,
                action_id=old_action_id,
                choice="confirm",
            ))
            self.assertFalse(stale.ok)
            self.assertEqual("stale_action", stale.error.code)

        # New session starts fresh with empty history and empty decisions.
        self.assertEqual([], app.list_decisions(Session(session_id=s2)).data)
        clarify = app.chat(Turn(
            session_id=s2,
            request_id="chat-new-1",
            model_id=model_id,
            message="check it",
            selected_inv_id=None,
        ))
        self.assertTrue(clarify.ok)
        self.assertEqual("clarify", clarify.data.state)

    def test_propose_resolve_double_confirm_cancel_cross_session_and_write_failure(self):
        tools = _CountingTools(fail_next_record=True)
        app = self._offline_app(tools=tools)
        s1 = app.new_session(Empty()).data.session_id
        s2 = app.new_session(Empty()).data.session_id

        p1 = app.propose(Propose(
            session_id=s1,
            request_id="p1",
            draft=Draft(inv_id="INV-2", decision="hold", reason="Billed 100 vs received 80"),
        ))
        self.assertTrue(p1.ok)
        self.assertEqual([], app.list_decisions(Session(session_id=s1)).data)

        # Cross-session resolve must return stale_action and not write.
        cross = app.resolve(Resolve(
            session_id=s2,
            request_id="cross-1",
            action_id=p1.data.action_id,
            choice="confirm",
        ))
        self.assertFalse(cross.ok)
        self.assertEqual("stale_action", cross.error.code)
        self.assertEqual(0, tools.record_calls)

        # Write failure does not mark action as recorded and keeps decisions empty.
        failed_write = app.resolve(Resolve(
            session_id=s1,
            request_id="c1",
            action_id=p1.data.action_id,
            choice="confirm",
        ))
        self.assertFalse(failed_write.ok)
        self.assertEqual("tool_failed", failed_write.error.code)
        self.assertTrue(failed_write.error.retryable)
        self.assertEqual([], app.list_decisions(Session(session_id=s1)).data)

        # Retry confirm with the same request_id succeeds once; duplicate confirm returns same decision_id.
        c1 = app.resolve(Resolve(
            session_id=s1,
            request_id="c1",
            action_id=p1.data.action_id,
            choice="confirm",
        ))
        c2 = app.resolve(Resolve(
            session_id=s1,
            request_id="c2",
            action_id=p1.data.action_id,
            choice="confirm",
        ))
        self.assertTrue(c1.ok and c2.ok)
        self.assertEqual("recorded", c1.data.state)
        self.assertEqual(c1.data.call.result.data.decision_id, c2.data.call.result.data.decision_id)
        self.assertEqual(2, tools.record_calls)  # 1 failed attempt + 1 single successful write
        self.assertEqual(1, len(app.list_decisions(Session(session_id=s1)).data))

        # Reversing a completed decision returns conflict.
        flip = app.resolve(Resolve(
            session_id=s1,
            request_id="c3",
            action_id=p1.data.action_id,
            choice="cancel",
        ))
        self.assertFalse(flip.ok)
        self.assertEqual("conflict", flip.error.code)

        # Separate session: propose -> cancel -> empty decisions.
        p2 = app.propose(Propose(
            session_id=s2,
            request_id="p2",
            draft=Draft(inv_id="INV-3", decision="reject", reason="Price and quantity discrepancy"),
        ))
        self.assertTrue(p2.ok)
        cancelled = app.resolve(Resolve(
            session_id=s2,
            request_id="cancel-1",
            action_id=p2.data.action_id,
            choice="cancel",
        ))
        self.assertTrue(cancelled.ok)
        self.assertEqual("cancelled", cancelled.data.state)
        self.assertIsNone(cancelled.data.call)
        self.assertEqual([], app.list_decisions(Session(session_id=s2)).data)

    def test_chat_awaiting_confirmation_and_invalid_inputs(self):
        app = self._offline_app()
        s1 = app.new_session(Empty()).data.session_id

        # Run the awaiting_confirmation example from actions.json offline and resolve it.
        actions = json.loads((EXAMPLES_DIR / "actions.json").read_text(encoding="utf-8"))
        awaiting_ex = next(
            ex for ex in actions
            if ex["operation"] == "App.chat" and ex["output"].get("ok") and ex["output"]["data"]["state"] == "awaiting_confirmation"
        )
        turn_res = app.chat(Turn(**dict(awaiting_ex["input"], session_id=s1, request_id="chat-await-1")))
        self.assertTrue(turn_res.ok)
        self.assertEqual("awaiting_confirmation", turn_res.data.state)
        self.assertIsNotNone(turn_res.data.pending)

        resolved = app.resolve(Resolve(
            session_id=s1,
            request_id="confirm-await-1",
            action_id=turn_res.data.pending.action_id,
            choice="confirm",
        ))
        self.assertTrue(resolved.ok)
        self.assertEqual(1, len(app.list_decisions(Session(session_id=s1)).data))

        # Invalid boundary inputs return invalid_input with 0 model_requests on chat.
        rejected = json.loads((EXAMPLES_DIR / "rejected.json").read_text(encoding="utf-8"))
        bad_resolve = next(ex["input"] for ex in rejected if ex["operation"] == "App.resolve")
        bad_res = app.resolve(bad_resolve)  # type: ignore[arg-type]
        self.assertFalse(bad_res.ok)
        self.assertEqual("invalid_input", bad_res.error.code)

        bad_model = app.chat(Turn(
            session_id=s1,
            request_id="bad-model-1",
            model_id="unknown-model",
            message="Check INV-2",
            selected_inv_id="INV-2",
        ))
        self.assertIsInstance(bad_model, TurnFailure)
        self.assertEqual("invalid_input", bad_model.error.code)
        self.assertEqual(0, bad_model.model_requests)

    def test_chat_concurrent_reset_preserves_trace_and_model_requests(self):
        doc_key = DocKey(doc_type="invoice", doc_id="INV-2")
        app_holder: list[AppService] = []
        mode = "success"
        executed_trace: list[DocCall] = []

        def resetting_handler(turn, history, tools, settings, active_inv_id):
            doc_res = tools.get_document(doc_key)
            call = DocCall(tool="get_document", args=doc_key, result=doc_res)
            executed_trace.clear()
            executed_trace.append(call)
            app_holder[0].reset_session(Command(session_id=turn.session_id, request_id=f"reset-{turn.request_id}"))
            if mode == "success":
                return Success[Answer](
                    ok=True,
                    data=Answer(
                        state="answered",
                        text="Checked INV-2",
                        rows=[],
                        matches=[],
                        documents=[doc_res.data] if doc_res.ok else [],
                        trace=[call],
                        model_requests=2,
                        pending=None,
                    ),
                )
            return TurnFailure(
                ok=False,
                error=Fault(code="rate_limited", message="Provider rate limited", retryable=True),
                trace=[call],
                model_requests=1,
            )

        app = self._offline_app(chat_handler=resetting_handler)
        app_holder.append(app)
        model_id = app.list_models(Empty()).data[0].model_id

        s1 = app.new_session(Empty()).data.session_id
        res_ok = app.chat(Turn(
            session_id=s1,
            request_id="req-reset-ok",
            model_id=model_id,
            message="Check INV-2",
            selected_inv_id="INV-2",
        ))
        self.assertIsInstance(res_ok, TurnFailure)
        self.assertEqual("not_found", res_ok.error.code)
        self.assertEqual(executed_trace, res_ok.trace)
        self.assertEqual(2, res_ok.model_requests)

        mode = "failure"
        s2 = app.new_session(Empty()).data.session_id
        res_fail = app.chat(Turn(
            session_id=s2,
            request_id="req-reset-fail",
            model_id=model_id,
            message="Check INV-2",
            selected_inv_id="INV-2",
        ))
        self.assertIsInstance(res_fail, TurnFailure)
        self.assertEqual("not_found", res_fail.error.code)
        self.assertEqual(executed_trace, res_fail.trace)
        self.assertEqual(1, res_fail.model_requests)

    def test_chat_retryable_failure_not_cached_for_same_request_id(self):
        retryable_calls = 0
        permanent_calls = 0

        def flaky_handler(turn, history, tools, settings, active_inv_id):
            nonlocal retryable_calls, permanent_calls
            if turn.message == "permanent":
                permanent_calls += 1
                return TurnFailure(
                    ok=False,
                    error=Fault(code="step_limit", message="Step limit exceeded", retryable=False),
                    trace=[],
                    model_requests=1,
                )
            retryable_calls += 1
            if retryable_calls == 1:
                return TurnFailure(
                    ok=False,
                    error=Fault(code="rate_limited", message="Rate limit reached", retryable=True),
                    trace=[],
                    model_requests=1,
                )
            return Success[Answer](
                ok=True,
                data=Answer(
                    state="answered",
                    text="Retry succeeded",
                    rows=[],
                    matches=[],
                    documents=[],
                    trace=[],
                    model_requests=1,
                    pending=None,
                ),
            )

        app = self._offline_app(chat_handler=flaky_handler)
        s1 = app.new_session(Empty()).data.session_id
        model_id = app.list_models(Empty()).data[0].model_id

        retry_turn = Turn(
            session_id=s1,
            request_id="req-retry-chat",
            model_id=model_id,
            message="Check INV-2",
            selected_inv_id="INV-2",
        )
        first = app.chat(retry_turn)
        self.assertIsInstance(first, TurnFailure)
        self.assertEqual("rate_limited", first.error.code)
        self.assertTrue(first.error.retryable)

        second = app.chat(retry_turn)
        self.assertTrue(second.ok)
        self.assertEqual("Retry succeeded", second.data.text)

        third = app.chat(retry_turn)
        self.assertTrue(third.ok)
        self.assertEqual(second, third)
        self.assertEqual(2, retryable_calls)

        # Non-retryable TurnFailure is cached on replay with the same request_id.
        permanent_turn = Turn(
            session_id=s1,
            request_id="req-permanent-fail",
            model_id=model_id,
            message="permanent",
            selected_inv_id="INV-2",
        )
        perm_first = app.chat(permanent_turn)
        perm_second = app.chat(permanent_turn)
        self.assertIsInstance(perm_first, TurnFailure)
        self.assertFalse(perm_first.error.retryable)
        self.assertEqual(perm_first, perm_second)
        self.assertEqual(1, permanent_calls)

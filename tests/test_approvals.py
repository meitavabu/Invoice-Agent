"""Tests for session-bound proposals, explicit confirmation, and DecisionStore integration."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import date
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch

from pydantic import TypeAdapter, ValidationError

from agent.approvals import ApprovalCoordinator, InMemoryDecisionStore
from agent.models import AssistantMessage, FunctionCall, ToolCall
from agent.settings import Settings
from contracts.contract import (
    Command,
    DocKey,
    Document,
    Draft,
    Empty,
    Failed,
    Fault,
    Filters,
    Gap,
    Invoice,
    InvoiceKey,
    Match,
    Propose,
    RecordInput,
    Recorded,
    Resolve,
    Result,
    Row,
    Session,
    Success,
    Turn,
    TurnResult,
)
from tools.decisions import DecisionStore


class _StubReadTools:
    """Deterministic read tools double that tracks any unexpected record_decision calls."""

    def __init__(self) -> None:
        self.record_calls: list[RecordInput] = []
        self._inv2 = Invoice(
            inv_id="INV-2",
            doc_type="invoice",
            po_id="PO-2",
            supplier="Northwind Supply",
            item="Widget A",
            qty_billed=100,
            unit_price_minor=1000,
            inv_date=date(2027, 1, 2),
        )
        self._match2 = Match(
            inv_id="INV-2",
            status="blocked",
            gaps=[
                Gap(
                    kind="quantity_excess",
                    field="qty_billed",
                    expected=80,
                    actual=100,
                    unit="items",
                    sources=[
                        DocKey(doc_type="invoice", doc_id="INV-2"),
                        DocKey(doc_type="gr", doc_id="GR-2"),
                    ],
                )
            ],
            documents=[
                DocKey(doc_type="invoice", doc_id="INV-2"),
                DocKey(doc_type="po", doc_id="PO-2"),
                DocKey(doc_type="gr", doc_id="GR-2"),
            ],
        )

    def list_invoices(self, args: Filters) -> Result[list[Row]]:
        del args
        return Success[list[Row]](
            ok=True,
            data=[
                Row(
                    inv_id="INV-2",
                    supplier="Northwind Supply",
                    inv_date=date(2027, 1, 2),
                    status="blocked",
                )
            ],
        )

    def get_document(self, args: DocKey) -> Result[Document]:
        if args.doc_type == "invoice" and args.doc_id == "INV-2":
            return Success[Document](ok=True, data=self._inv2)
        return Failed(
            ok=False,
            error=Fault(code="not_found", message="Document not found.", retryable=False),
        )

    def match_invoice(self, args: InvoiceKey) -> Result[Match]:
        if args.inv_id == "INV-2":
            return Success[Match](ok=True, data=self._match2)
        return Failed(
            ok=False,
            error=Fault(code="not_found", message="Invoice not found.", retryable=False),
        )

    def record_decision(self, args: RecordInput) -> Result[Recorded]:
        self.record_calls.append(args)
        raise AssertionError("Tools.record_decision must not be called by ApprovalCoordinator when separated")


class _FailingReadTools:
    """Read tools double that raises OSError on every read operation."""

    def list_invoices(self, args: Filters) -> Result[list[Row]]:
        del args
        raise OSError("storage unavailable")

    def get_document(self, args: DocKey) -> Result[Document]:
        del args
        raise OSError("storage unavailable")

    def match_invoice(self, args: InvoiceKey) -> Result[Match]:
        del args
        raise OSError("storage unavailable")

    def record_decision(self, args: RecordInput) -> Result[Recorded]:
        del args
        raise AssertionError("record_decision must not be called")


class _ScriptedModel:
    """Deterministic complete_fn double returning scripted AssistantMessage steps."""

    def __init__(self, responses: list[AssistantMessage]) -> None:
        self._responses = list(responses)
        self.calls: list[list[dict]] = []

    def __call__(self, settings, messages, tools, *, model_id=None, client=None) -> AssistantMessage:
        del settings, tools, model_id, client
        self.calls.append(list(messages))
        if not self._responses:
            raise AssertionError("No scripted responses left")
        return self._responses.pop(0)


class _FlakyDecisionStore:
    """Decision repository wrapper that fails on demand before delegating."""

    def __init__(self, inner) -> None:
        self._inner = inner
        self.fail_with: Fault | Exception | None = None
        self.attempts = 0

    def record_decision(self, args: RecordInput) -> Result[Recorded]:
        self.attempts += 1
        if isinstance(self.fail_with, Exception):
            raise self.fail_with
        if isinstance(self.fail_with, Fault):
            return Failed(ok=False, error=self.fail_with)
        return self._inner.record_decision(args)


def _settings() -> Settings:
    return Settings(_env_file=None)


class ApprovalTests(unittest.TestCase):
    """Covers Epic 2 Task 5 acceptance criteria, DoD edge cases, and DecisionStore integration."""

    def test_chat_proposal_returns_awaiting_confirmation_and_double_confirm_writes_once(self):
        store = InMemoryDecisionStore(valid_inv_ids={"INV-1", "INV-2", "INV-3"})
        read_tools = _StubReadTools()
        model = _ScriptedModel(
            [
                AssistantMessage(
                    role="assistant",
                    content=None,
                    tool_calls=[
                        ToolCall(
                            id="call-match-1",
                            type="function",
                            function=FunctionCall(
                                name="match_invoice",
                                arguments=json.dumps({"inv_id": "INV-2"}),
                            ),
                        )
                    ],
                ),
                AssistantMessage(
                    role="assistant",
                    content=None,
                    tool_calls=[
                        ToolCall(
                            id="call-write-1",
                            type="function",
                            function=FunctionCall(
                                name="record_decision",
                                arguments=json.dumps(
                                    {
                                        "inv_id": "INV-2",
                                        "decision": "hold",
                                        "reason": "Billed 100 vs received 80",
                                        "action_id": "forged-by-model",
                                    }
                                ),
                            ),
                        )
                    ],
                ),
                AssistantMessage(
                    role="assistant",
                    content="No decision has been recorded yet; please click Confirm.",
                ),
            ]
        )
        coordinator = ApprovalCoordinator(
            decision_store=store,
            tools=read_tools,
            settings=_settings(),
            complete_fn=model,
        )

        session_res = coordinator.new_session(Empty())
        self.assertTrue(session_res.ok)
        session_id = session_res.data.session_id

        turn_res = coordinator.chat(
            Turn(
                session_id=session_id,
                request_id="chat-1",
                model_id=Settings(_env_file=None).primary_model,
                message="Hold INV-2 because billed exceeds received.",
                selected_inv_id="INV-2",
            )
        )
        self.assertTrue(turn_res.ok)
        self.assertEqual("awaiting_confirmation", turn_res.data.state)
        self.assertIsNotNone(turn_res.data.pending)
        pending = turn_res.data.pending
        self.assertEqual("INV-2", pending.inv_id)
        self.assertEqual("hold", pending.decision)
        self.assertEqual("Billed 100 vs received 80", pending.reason)
        self.assertNotEqual("forged-by-model", pending.action_id)
        self.assertEqual(["match_invoice"], [call.tool for call in turn_res.data.trace])
        self.assertEqual(2, turn_res.data.model_requests)
        self.assertEqual([], store.list_decisions())
        self.assertEqual([], coordinator.list_decisions(Session(session_id=session_id)).data)
        self.assertEqual([], read_tools.record_calls)

        # Plain-text confirmation in chat must never write a decision.
        plain_confirm = coordinator.chat(
            Turn(
                session_id=session_id,
                request_id="chat-2",
                model_id=Settings(_env_file=None).primary_model,
                message="I confirm",
                selected_inv_id="INV-2",
            )
        )
        self.assertTrue(plain_confirm.ok)
        self.assertEqual("answered", plain_confirm.data.state)
        self.assertEqual([], store.list_decisions())

        # Double-click confirm: replay with same request_id and retry with a new request_id.
        first_confirm = coordinator.resolve(
            Resolve(
                session_id=session_id,
                request_id="confirm-1",
                action_id=pending.action_id,
                choice="confirm",
            )
        )
        replay_confirm = coordinator.resolve(
            Resolve(
                session_id=session_id,
                request_id="confirm-1",
                action_id=pending.action_id,
                choice="confirm",
            )
        )
        second_click_confirm = coordinator.resolve(
            Resolve(
                session_id=session_id,
                request_id="confirm-2",
                action_id=pending.action_id,
                choice="confirm",
            )
        )

        self.assertTrue(first_confirm.ok)
        self.assertTrue(replay_confirm.ok)
        self.assertTrue(second_click_confirm.ok)
        self.assertEqual("recorded", first_confirm.data.state)
        self.assertEqual(
            first_confirm.data.call.result.data.decision_id,
            replay_confirm.data.call.result.data.decision_id,
        )
        self.assertEqual(
            first_confirm.data.call.result.data.decision_id,
            second_click_confirm.data.call.result.data.decision_id,
        )
        self.assertEqual(1, len(store.list_decisions()))
        session_decisions = coordinator.list_decisions(Session(session_id=session_id))
        self.assertTrue(session_decisions.ok)
        self.assertEqual(1, len(session_decisions.data))
        self.assertEqual(pending.action_id, session_decisions.data[0].action_id)

    def test_reset_carries_recorded_decisions_to_new_session(self):
        store = InMemoryDecisionStore(valid_inv_ids={"INV-1", "INV-2"})
        coordinator = ApprovalCoordinator(decision_store=store, settings=_settings())
        s1 = coordinator.new_session().data.session_id
        recorded = coordinator.propose(
            Propose(
                session_id=s1,
                request_id="prop-1",
                draft=Draft(inv_id="INV-2", decision="hold", reason="Billed 100 vs received 80"),
            )
        ).data
        self.assertTrue(
            coordinator.resolve(
                Resolve(
                    session_id=s1,
                    request_id="confirm-1",
                    action_id=recorded.action_id,
                    choice="confirm",
                )
            ).ok
        )
        open_pending = coordinator.propose(
            Propose(
                session_id=s1,
                request_id="prop-2",
                draft=Draft(inv_id="INV-1", decision="approve", reason="Matched"),
            )
        ).data

        s2 = coordinator.reset_session(Command(session_id=s1, request_id="reset-1")).data.session_id

        listed = coordinator.list_decisions(Session(session_id=s2))
        self.assertTrue(listed.ok)
        self.assertEqual([recorded.action_id], [item.action_id for item in listed.data])
        self.assertIsNone(coordinator.get_pending(s2))
        stale = coordinator.resolve(
            Resolve(
                session_id=s2,
                request_id="confirm-old",
                action_id=open_pending.action_id,
                choice="confirm",
            )
        )
        self.assertFalse(stale.ok)
        self.assertEqual("stale_action", stale.error.code)
        self.assertEqual(1, len(store.list_decisions()))

    def test_concurrent_confirm_writes_single_decision(self):
        store = InMemoryDecisionStore(valid_inv_ids={"INV-2"})
        coordinator = ApprovalCoordinator(decision_store=store, settings=_settings())
        session_id = coordinator.new_session().data.session_id
        pending = coordinator.propose(
            Propose(
                session_id=session_id,
                request_id="prop-1",
                draft=Draft(inv_id="INV-2", decision="hold", reason="Billed 100 vs received 80"),
            )
        ).data

        barrier = threading.Barrier(2)

        def _confirm(req_id: str):
            barrier.wait(timeout=5)
            return coordinator.resolve(
                Resolve(
                    session_id=session_id,
                    request_id=req_id,
                    action_id=pending.action_id,
                    choice="confirm",
                )
            )

        with ThreadPoolExecutor(max_workers=2) as pool:
            res_a, res_b = list(pool.map(_confirm, ["req-a", "req-b"]))

        self.assertTrue(res_a.ok)
        self.assertTrue(res_b.ok)
        self.assertEqual(
            res_a.data.call.result.data.decision_id,
            res_b.data.call.result.data.decision_id,
        )
        self.assertEqual(1, len(store.list_decisions()))

    def test_cancel_reset_and_cross_session_do_not_write(self):
        store = InMemoryDecisionStore(valid_inv_ids={"INV-1", "INV-2"})
        coordinator = ApprovalCoordinator(decision_store=store, settings=_settings())

        s1 = coordinator.new_session().data.session_id
        s2 = coordinator.new_session().data.session_id

        # 1. Cancel writes nothing and cannot later be confirmed.
        prop1 = coordinator.propose(
            Propose(
                session_id=s1,
                request_id="prop-cancel",
                draft=Draft(inv_id="INV-2", decision="hold", reason="Quantity excess"),
            )
        ).data
        cancelled = coordinator.resolve(
            Resolve(
                session_id=s1,
                request_id="res-cancel",
                action_id=prop1.action_id,
                choice="cancel",
            )
        )
        self.assertTrue(cancelled.ok)
        self.assertEqual("cancelled", cancelled.data.state)
        self.assertIsNone(cancelled.data.call)
        self.assertEqual([], store.list_decisions())
        self.assertEqual([], coordinator.list_decisions(Session(session_id=s1)).data)

        confirm_after_cancel = coordinator.resolve(
            Resolve(
                session_id=s1,
                request_id="res-confirm-after-cancel",
                action_id=prop1.action_id,
                choice="confirm",
            )
        )
        self.assertFalse(confirm_after_cancel.ok)
        self.assertEqual("conflict", confirm_after_cancel.error.code)
        self.assertEqual([], store.list_decisions())

        # 2. Cross-session confirm is rejected with stale_action and leaves s1 pending intact.
        prop2 = coordinator.propose(
            Propose(
                session_id=s1,
                request_id="prop-cross",
                draft=Draft(inv_id="INV-2", decision="reject", reason="Price mismatch"),
            )
        ).data
        cross = coordinator.resolve(
            Resolve(
                session_id=s2,
                request_id="res-cross",
                action_id=prop2.action_id,
                choice="confirm",
            )
        )
        self.assertFalse(cross.ok)
        self.assertEqual("stale_action", cross.error.code)
        self.assertEqual([], store.list_decisions())
        self.assertIsNotNone(coordinator.get_pending(s1))

        # 3. Reset invalidates old session & pending action; replaying reset returns same new session.
        reset_1 = coordinator.reset_session(Command(session_id=s1, request_id="reset-1"))
        reset_replay = coordinator.reset_session(Command(session_id=s1, request_id="reset-1"))
        self.assertTrue(reset_1.ok)
        self.assertTrue(reset_replay.ok)
        self.assertEqual(reset_1.data.session_id, reset_replay.data.session_id)

        stale_after_reset = coordinator.resolve(
            Resolve(
                session_id=s1,
                request_id="res-after-reset",
                action_id=prop2.action_id,
                choice="confirm",
            )
        )
        self.assertFalse(stale_after_reset.ok)
        self.assertEqual("stale_action", stale_after_reset.error.code)
        self.assertEqual([], store.list_decisions())

    def test_alternative_decision_details_in_resolve_are_rejected(self):
        store = InMemoryDecisionStore(valid_inv_ids={"INV-1", "INV-2"})
        coordinator = ApprovalCoordinator(decision_store=store, settings=_settings())
        session_id = coordinator.new_session().data.session_id

        pending = coordinator.propose(
            Propose(
                session_id=session_id,
                request_id="prop-1",
                draft=Draft(inv_id="INV-2", decision="hold", reason="Billed 100 vs received 80"),
            )
        ).data

        with self.assertRaises(ValidationError):
            Resolve(
                session_id=session_id,
                request_id="bad-dto",
                action_id=pending.action_id,
                choice="confirm",
                decision="approve",
            )

        tampered = coordinator.resolve(
            {
                "session_id": session_id,
                "request_id": "tampered-1",
                "action_id": pending.action_id,
                "choice": "confirm",
                "decision": "approve",
                "reason": "Overridden reason",
                "inv_id": "INV-1",
            }
        )
        self.assertFalse(tampered.ok)
        self.assertEqual("invalid_input", tampered.error.code)
        self.assertEqual([], store.list_decisions())

        valid_confirm = coordinator.resolve(
            Resolve(
                session_id=session_id,
                request_id="valid-1",
                action_id=pending.action_id,
                choice="confirm",
            )
        )
        self.assertTrue(valid_confirm.ok)
        recorded = valid_confirm.data.call.result.data
        self.assertEqual("INV-2", recorded.inv_id)
        self.assertEqual("hold", recorded.decision)
        self.assertEqual("Billed 100 vs received 80", recorded.reason)

    def test_replay_conflicts_stale_superseded_and_write_failure_recovery(self):
        base_store = InMemoryDecisionStore(valid_inv_ids={"INV-2"})
        flaky_store = _FlakyDecisionStore(base_store)
        coordinator = ApprovalCoordinator(decision_store=flaky_store, settings=_settings())
        session_id = coordinator.new_session().data.session_id

        # Propose replay and conflict on request_id reuse with different payload.
        first_prop = coordinator.propose(
            Propose(
                session_id=session_id,
                request_id="prop-1",
                draft=Draft(inv_id="INV-2", decision="hold", reason="First reason"),
            )
        )
        replay_prop = coordinator.propose(
            Propose(
                session_id=session_id,
                request_id="prop-1",
                draft=Draft(inv_id="INV-2", decision="hold", reason="First reason"),
            )
        )
        conflict_prop = coordinator.propose(
            Propose(
                session_id=session_id,
                request_id="prop-1",
                draft=Draft(inv_id="INV-2", decision="approve", reason="Different decision"),
            )
        )
        self.assertTrue(first_prop.ok)
        self.assertTrue(replay_prop.ok)
        self.assertEqual(first_prop.data.action_id, replay_prop.data.action_id)
        self.assertFalse(conflict_prop.ok)
        self.assertEqual("conflict", conflict_prop.error.code)

        # Supersede first proposal with a second one; old action_id becomes stale_action.
        second_prop = coordinator.propose(
            Propose(
                session_id=session_id,
                request_id="prop-2",
                draft=Draft(inv_id="INV-2", decision="hold", reason="Updated reason"),
            )
        )
        self.assertTrue(second_prop.ok)
        self.assertNotEqual(first_prop.data.action_id, second_prop.data.action_id)

        stale_old = coordinator.resolve(
            Resolve(
                session_id=session_id,
                request_id="resolve-stale-1",
                action_id=first_prop.data.action_id,
                choice="confirm",
            )
        )
        unknown_action = coordinator.resolve(
            Resolve(
                session_id=session_id,
                request_id="resolve-unknown",
                action_id="act-999",
                choice="confirm",
            )
        )
        self.assertFalse(stale_old.ok)
        self.assertEqual("stale_action", stale_old.error.code)
        self.assertFalse(unknown_action.ok)
        self.assertEqual("stale_action", unknown_action.error.code)

        # Simulate retryable write failure (Fault and OSError); state must remain pending and retryable.
        flaky_store.fail_with = Fault(code="tool_failed", message="Disk temporarily unavailable.", retryable=True)
        failed_fault = coordinator.resolve(
            Resolve(
                session_id=session_id,
                request_id="resolve-retryable",
                action_id=second_prop.data.action_id,
                choice="confirm",
            )
        )
        self.assertFalse(failed_fault.ok)
        self.assertEqual("tool_failed", failed_fault.error.code)
        self.assertEqual([], coordinator.list_decisions(Session(session_id=session_id)).data)
        self.assertEqual(second_prop.data.action_id, coordinator.get_pending(session_id).action_id)

        flaky_store.fail_with = OSError("I/O error")
        failed_exc = coordinator.resolve(
            Resolve(
                session_id=session_id,
                request_id="resolve-retryable",
                action_id=second_prop.data.action_id,
                choice="confirm",
            )
        )
        self.assertFalse(failed_exc.ok)
        self.assertEqual("tool_failed", failed_exc.error.code)

        # Clear failure and retry with the same request_id; should succeed now.
        flaky_store.fail_with = None
        recovered = coordinator.resolve(
            Resolve(
                session_id=session_id,
                request_id="resolve-retryable",
                action_id=second_prop.data.action_id,
                choice="confirm",
            )
        )
        self.assertTrue(recovered.ok)
        self.assertEqual("recorded", recovered.data.state)
        self.assertEqual(1, len(base_store.list_decisions()))

        # Reversing a recorded decision with cancel returns conflict.
        reverse = coordinator.resolve(
            Resolve(
                session_id=session_id,
                request_id="resolve-reverse",
                action_id=second_prop.data.action_id,
                choice="cancel",
            )
        )
        self.assertFalse(reverse.ok)
        self.assertEqual("conflict", reverse.error.code)

    def test_integration_with_epic_1_5_decision_store_and_csv_file(self):
        with TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "decisions.csv"
            store = DecisionStore(path=csv_path, valid_inv_ids={"INV-1", "INV-2", "INV-3"})
            read_tools = _StubReadTools()
            model = _ScriptedModel(
                [
                    AssistantMessage(
                        role="assistant",
                        content=None,
                        tool_calls=[
                            ToolCall(
                                id="call-write-inv2",
                                type="function",
                                function=FunctionCall(
                                    name="record_decision",
                                    arguments=json.dumps(
                                        {
                                            "inv_id": "INV-2",
                                            "decision": "hold",
                                            "reason": "Billed 100 vs received 80",
                                        }
                                    ),
                                ),
                            )
                        ],
                    )
                ]
            )
            coordinator = ApprovalCoordinator(
                decision_store=store,
                tools=read_tools,
                settings=_settings(),
                complete_fn=model,
            )

            s1 = coordinator.new_session().data.session_id
            s2 = coordinator.new_session().data.session_id

            turn = coordinator.chat(
                Turn(
                    session_id=s1,
                    request_id="chat-hold-1",
                    model_id=Settings(_env_file=None).primary_model,
                    message="Put INV-2 on hold due to quantity excess.",
                    selected_inv_id="INV-2",
                )
            )
            self.assertTrue(turn.ok)
            self.assertEqual("awaiting_confirmation", turn.data.state)
            self.assertFalse(csv_path.exists())

            # Cross-session and tampered resolves must not create decisions.csv.
            cross = coordinator.resolve(
                Resolve(
                    session_id=s2,
                    request_id="cross-1",
                    action_id=turn.data.pending.action_id,
                    choice="confirm",
                )
            )
            self.assertFalse(cross.ok)
            self.assertEqual("stale_action", cross.error.code)
            self.assertFalse(csv_path.exists())

            tampered = coordinator.resolve(
                {
                    "session_id": s1,
                    "request_id": "tamper-1",
                    "action_id": turn.data.pending.action_id,
                    "choice": "confirm",
                    "decision": "approve",
                }
            )
            self.assertFalse(tampered.ok)
            self.assertEqual("invalid_input", tampered.error.code)
            self.assertFalse(csv_path.exists())

            # Simulated atomic replace failure during confirm leaves no file/partial row.
            with patch("tools.decisions.os.replace", side_effect=OSError("disk full")):
                disk_fail = coordinator.resolve(
                    Resolve(
                        session_id=s1,
                        request_id="confirm-inv2",
                        action_id=turn.data.pending.action_id,
                        choice="confirm",
                    )
                )
            self.assertFalse(disk_fail.ok)
            self.assertEqual("tool_failed", disk_fail.error.code)
            self.assertFalse(csv_path.exists())

            # Confirm twice after disk recovers; reopen decisions.csv to verify exact single row.
            confirm_1 = coordinator.resolve(
                Resolve(
                    session_id=s1,
                    request_id="confirm-inv2",
                    action_id=turn.data.pending.action_id,
                    choice="confirm",
                )
            )
            confirm_2 = coordinator.resolve(
                Resolve(
                    session_id=s1,
                    request_id="confirm-inv2-second-click",
                    action_id=turn.data.pending.action_id,
                    choice="confirm",
                )
            )
            self.assertTrue(confirm_1.ok)
            self.assertTrue(confirm_2.ok)
            self.assertEqual(
                confirm_1.data.call.result.data.decision_id,
                confirm_2.data.call.result.data.decision_id,
            )

            reopened = DecisionStore(path=csv_path).list_decisions()
            self.assertEqual(1, len(reopened))
            self.assertEqual("DEC-1", reopened[0].decision_id)
            self.assertEqual(turn.data.pending.action_id, reopened[0].action_id)
            self.assertEqual("INV-2", reopened[0].inv_id)
            self.assertEqual("hold", reopened[0].decision)
            self.assertEqual("Billed 100 vs received 80", reopened[0].reason)

            with csv_path.open("r", encoding="utf-8", newline="") as handle:
                raw_rows = list(csv.DictReader(handle))
            self.assertEqual(1, len(raw_rows))
            self.assertEqual("DEC-1", raw_rows[0]["decision_id"])
            self.assertEqual("INV-2", raw_rows[0]["inv_id"])

            # Cancel, reset, and invalid inv_id leave decisions.csv unchanged.
            snapshot = csv_path.read_bytes()
            prop_cancel = coordinator.propose(
                Propose(
                    session_id=s1,
                    request_id="prop-cancel",
                    draft=Draft(inv_id="INV-3", decision="reject", reason="Price variance"),
                )
            ).data
            self.assertTrue(
                coordinator.resolve(
                    Resolve(
                        session_id=s1,
                        request_id="cancel-inv3",
                        action_id=prop_cancel.action_id,
                        choice="cancel",
                    )
                ).ok
            )
            self.assertEqual(snapshot, csv_path.read_bytes())

            prop_invalid_inv = coordinator.propose(
                Propose(
                    session_id=s1,
                    request_id="prop-missing",
                    draft=Draft(inv_id="INV-MISSING", decision="approve", reason="Should fail"),
                )
            ).data
            not_found_res = coordinator.resolve(
                Resolve(
                    session_id=s1,
                    request_id="confirm-missing",
                    action_id=prop_invalid_inv.action_id,
                    choice="confirm",
                )
            )
            self.assertFalse(not_found_res.ok)
            self.assertEqual("not_found", not_found_res.error.code)
            self.assertEqual(snapshot, csv_path.read_bytes())

            reset_res = coordinator.reset_session(Command(session_id=s1, request_id="reset-s1"))
            self.assertTrue(reset_res.ok)
            stale_after_reset = coordinator.resolve(
                Resolve(
                    session_id=s1,
                    request_id="confirm-after-reset",
                    action_id=prop_invalid_inv.action_id,
                    choice="confirm",
                )
            )
            self.assertFalse(stale_after_reset.ok)
            self.assertEqual("stale_action", stale_after_reset.error.code)
            self.assertEqual(snapshot, csv_path.read_bytes())

    def test_restart_against_persisted_decision_store_generates_unique_action_ids(self):
        with TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "decisions.csv"
            valid_ids = {"INV-1", "INV-2"}

            first_store = DecisionStore(path=csv_path, valid_inv_ids=valid_ids)
            first_coordinator = ApprovalCoordinator(decision_store=first_store, settings=_settings())
            s1 = first_coordinator.new_session().data.session_id
            prop_1 = first_coordinator.propose(
                Propose(
                    session_id=s1,
                    request_id="prop-1",
                    draft=Draft(inv_id="INV-2", decision="hold", reason="Billed 100 vs received 80"),
                )
            ).data
            res_1 = first_coordinator.resolve(
                Resolve(
                    session_id=s1,
                    request_id="confirm-1",
                    action_id=prop_1.action_id,
                    choice="confirm",
                )
            )
            self.assertTrue(res_1.ok)
            self.assertEqual("DEC-1", res_1.data.call.result.data.decision_id)

            # Simulate restart with fresh coordinator and store over the same CSV.
            second_store = DecisionStore(path=csv_path, valid_inv_ids=valid_ids)
            second_coordinator = ApprovalCoordinator(decision_store=second_store, settings=_settings())
            s2 = second_coordinator.new_session().data.session_id

            prop_2 = second_coordinator.propose(
                Propose(
                    session_id=s2,
                    request_id="prop-2",
                    draft=Draft(inv_id="INV-1", decision="approve", reason="Matched cleanly"),
                )
            ).data
            self.assertNotEqual(prop_1.action_id, prop_2.action_id)
            res_2 = second_coordinator.resolve(
                Resolve(
                    session_id=s2,
                    request_id="confirm-2",
                    action_id=prop_2.action_id,
                    choice="confirm",
                )
            )
            self.assertTrue(res_2.ok)
            self.assertEqual("DEC-2", res_2.data.call.result.data.decision_id)

            prop_3 = second_coordinator.propose(
                Propose(
                    session_id=s2,
                    request_id="prop-3",
                    draft=Draft(inv_id="INV-2", decision="hold", reason="Billed 100 vs received 80"),
                )
            ).data
            self.assertNotIn(prop_3.action_id, {prop_1.action_id, prop_2.action_id})
            res_3 = second_coordinator.resolve(
                Resolve(
                    session_id=s2,
                    request_id="confirm-3",
                    action_id=prop_3.action_id,
                    choice="confirm",
                )
            )
            self.assertTrue(res_3.ok)
            self.assertEqual("DEC-3", res_3.data.call.result.data.decision_id)

            reopened = DecisionStore(path=csv_path).list_decisions()
            self.assertEqual(["DEC-1", "DEC-2", "DEC-3"], [row.decision_id for row in reopened])
            self.assertEqual(3, len({row.action_id for row in reopened}))

    def test_chat_in_one_session_does_not_block_other_sessions(self):
        entered = threading.Event()
        release = threading.Event()

        def _blocking_complete(settings, messages, tools, *, model_id=None, client=None):
            del settings, messages, tools, model_id, client
            entered.set()
            if not release.wait(timeout=5):
                raise RuntimeError("Timed out waiting for release event")
            return AssistantMessage(role="assistant", content="Done")

        store = InMemoryDecisionStore(valid_inv_ids={"INV-2"})
        coordinator = ApprovalCoordinator(
            decision_store=store,
            settings=_settings(),
            complete_fn=_blocking_complete,
        )
        s1 = coordinator.new_session().data.session_id

        chat_result: dict[str, object] = {}

        def _run_chat():
            chat_result["res"] = coordinator.chat(
                Turn(
                    session_id=s1,
                    request_id="chat-blocking",
                    model_id=Settings(_env_file=None).primary_model,
                    message="Summarize INV-2",
                )
            )

        thread = threading.Thread(target=_run_chat)
        thread.start()
        try:
            self.assertTrue(entered.wait(timeout=5), "chat did not enter complete_fn")

            # While s1 is waiting on model I/O, other sessions must not block.
            s2_res = coordinator.new_session(Empty())
            self.assertTrue(s2_res.ok)
            s2 = s2_res.data.session_id

            prop = coordinator.propose(
                Propose(
                    session_id=s2,
                    request_id="prop-s2",
                    draft=Draft(inv_id="INV-2", decision="hold", reason="Quantity excess"),
                )
            )
            self.assertTrue(prop.ok)

            resolved = coordinator.resolve(
                Resolve(
                    session_id=s2,
                    request_id="confirm-s2",
                    action_id=prop.data.action_id,
                    choice="confirm",
                )
            )
            self.assertTrue(resolved.ok)
            self.assertEqual("recorded", resolved.data.state)

            listed = coordinator.list_decisions(Session(session_id=s2))
            self.assertTrue(listed.ok)
            self.assertEqual(1, len(listed.data))
        finally:
            release.set()
            thread.join(timeout=5)

        self.assertFalse(thread.is_alive())
        self.assertIn("res", chat_result)
        res = chat_result["res"]
        self.assertTrue(res.ok)
        self.assertEqual("answered", res.data.state)

    def test_chat_returns_model_unavailable_on_missing_api_key_and_unexpected_errors(self):
        adapter = TypeAdapter(TurnResult)

        # Case 1: default complete() raises ValueError when GROQ_API_KEY is missing.
        with patch.dict(os.environ, {}, clear=True):
            coordinator = ApprovalCoordinator(settings=Settings(_env_file=None))
            session_id = coordinator.new_session().data.session_id
            missing_key_res = coordinator.chat(
                Turn(
                    session_id=session_id,
                    request_id="chat-missing-key",
                    model_id=Settings(_env_file=None).primary_model,
                    message="List invoices",
                )
            )
        adapter.validate_python(missing_key_res)
        self.assertFalse(missing_key_res.ok)
        self.assertEqual("model_unavailable", missing_key_res.error.code)
        self.assertFalse(missing_key_res.error.retryable)
        self.assertEqual(1, missing_key_res.model_requests)

        # Case 2: injected complete_fn raises an unexpected runtime exception.
        def _crashing_complete(settings, messages, tools, *, model_id=None, client=None):
            del settings, messages, tools, model_id, client
            raise RuntimeError("unexpected crash")

        crash_coordinator = ApprovalCoordinator(
            settings=_settings(),
            complete_fn=_crashing_complete,
        )
        crash_session = crash_coordinator.new_session().data.session_id
        crash_res = crash_coordinator.chat(
            Turn(
                session_id=crash_session,
                request_id="chat-crash",
                model_id=Settings(_env_file=None).primary_model,
                message="Check INV-2",
            )
        )
        adapter.validate_python(crash_res)
        self.assertFalse(crash_res.ok)
        self.assertEqual("model_unavailable", crash_res.error.code)
        self.assertEqual(1, crash_res.model_requests)
        self.assertIn("unexpected crash", crash_res.error.message)

    def test_multiple_write_calls_in_one_turn_defers_extra_proposals(self):
        store = InMemoryDecisionStore(valid_inv_ids={"INV-2", "INV-3"})
        model = _ScriptedModel(
            [
                AssistantMessage(
                    role="assistant",
                    content=None,
                    tool_calls=[
                        ToolCall(
                            id="call-write-1",
                            type="function",
                            function=FunctionCall(
                                name="record_decision",
                                arguments=json.dumps(
                                    {
                                        "inv_id": "INV-2",
                                        "decision": "hold",
                                        "reason": "Billed 100 vs received 80",
                                    }
                                ),
                            ),
                        ),
                        ToolCall(
                            id="call-write-2",
                            type="function",
                            function=FunctionCall(
                                name="record_decision",
                                arguments=json.dumps(
                                    {
                                        "inv_id": "INV-3",
                                        "decision": "reject",
                                        "reason": "Price variance",
                                    }
                                ),
                            ),
                        ),
                    ],
                )
            ]
        )
        coordinator = ApprovalCoordinator(
            decision_store=store,
            settings=_settings(),
            complete_fn=model,
        )
        session_id = coordinator.new_session().data.session_id

        turn_res = coordinator.chat(
            Turn(
                session_id=session_id,
                request_id="chat-multi-write",
                model_id=Settings(_env_file=None).primary_model,
                message="Hold INV-2 and reject INV-3.",
            )
        )
        self.assertTrue(turn_res.ok)
        self.assertEqual("awaiting_confirmation", turn_res.data.state)
        self.assertIsNotNone(turn_res.data.pending)
        self.assertEqual("INV-2", turn_res.data.pending.inv_id)
        self.assertEqual("hold", turn_res.data.pending.decision)
        self.assertEqual([], turn_res.data.trace)
        self.assertEqual([], store.list_decisions())
        self.assertIn("INV-3", turn_res.data.text)
        # The second proposal is carried as structured data, not only as text, so the
        # UI can offer it for its own confirmation after the first one is resolved.
        self.assertEqual(
            [("INV-3", "reject")],
            [(item.inv_id, item.decision) for item in turn_res.data.queued],
        )

        confirm = coordinator.resolve(
            Resolve(
                session_id=session_id,
                request_id="confirm-inv2",
                action_id=turn_res.data.pending.action_id,
                choice="confirm",
            )
        )
        self.assertTrue(confirm.ok)
        self.assertEqual("recorded", confirm.data.state)
        saved = store.list_decisions()
        self.assertEqual(1, len(saved))
        self.assertEqual("INV-2", saved[0].inv_id)

    def test_read_tool_exceptions_record_tool_failed_in_trace_and_notify_model(self):
        model = _ScriptedModel(
            [
                AssistantMessage(
                    role="assistant",
                    content=None,
                    tool_calls=[
                        ToolCall(
                            id="call-list",
                            type="function",
                            function=FunctionCall(name="list_invoices", arguments="{}"),
                        ),
                        ToolCall(
                            id="call-doc",
                            type="function",
                            function=FunctionCall(
                                name="get_document",
                                arguments=json.dumps({"doc_type": "invoice", "doc_id": "INV-2"}),
                            ),
                        ),
                        ToolCall(
                            id="call-match",
                            type="function",
                            function=FunctionCall(
                                name="match_invoice",
                                arguments=json.dumps({"inv_id": "INV-2"}),
                            ),
                        ),
                    ],
                ),
                AssistantMessage(
                    role="assistant",
                    content="Could not read invoice data due to a tool error.",
                ),
            ]
        )
        coordinator = ApprovalCoordinator(
            tools=_FailingReadTools(),
            settings=_settings(),
            complete_fn=model,
        )
        session_id = coordinator.new_session().data.session_id

        turn_res = coordinator.chat(
            Turn(
                session_id=session_id,
                request_id="chat-failing-reads",
                model_id=Settings(_env_file=None).primary_model,
                message="Inspect INV-2.",
            )
        )
        self.assertTrue(turn_res.ok)
        self.assertEqual("answered", turn_res.data.state)
        self.assertEqual(
            ["list_invoices", "get_document", "match_invoice"],
            [call.tool for call in turn_res.data.trace],
        )
        for call in turn_res.data.trace:
            self.assertFalse(call.result.ok)
            self.assertEqual("tool_failed", call.result.error.code)
            self.assertTrue(call.result.error.retryable)

        tool_messages = [msg for msg in model.calls[1] if msg.get("role") == "tool"]
        self.assertEqual(3, len(tool_messages))
        for msg in tool_messages:
            payload = json.loads(msg["content"])
            self.assertFalse(payload["ok"])
            self.assertEqual("tool_failed", payload["error"]["code"])

"""Tests for idempotent local decision persistence in decisions.csv."""
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from contracts.contract import RecordInput
from tools.decisions import DecisionStore, record_decision


class DecisionsTests(unittest.TestCase):
    """Verify approve/hold/reject persistence, concurrency, conflicts, and error handling."""

    def test_approve_hold_reject_and_reopen_file(self):
        with TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "decisions.csv"
            store = DecisionStore(csv_path, valid_inv_ids={"INV-1", "INV-2", "INV-3"})

            for idx, (inv_id, decision, action_id) in enumerate(
                [
                    ("INV-1", "approve", "act-1"),
                    ("INV-2", "hold", "act-2"),
                    ("INV-3", "reject", "act-3"),
                ],
                start=1,
            ):
                res = store.record_decision(
                    RecordInput(
                        inv_id=inv_id,
                        decision=decision,
                        reason=f"Decision {decision} for {inv_id}",
                        action_id=action_id,
                    )
                )
                self.assertTrue(res.ok)
                self.assertEqual(f"DEC-{idx}", res.data.decision_id)
                self.assertEqual(decision, res.data.decision)

            # Reopen from a fresh store instance on the same file.
            reopened = DecisionStore(csv_path)
            rows = reopened.list_decisions()
            self.assertEqual(3, len(rows))
            self.assertEqual(["DEC-1", "DEC-2", "DEC-3"], [r.decision_id for r in rows])
            found = reopened.get_by_action_id("act-2")
            self.assertIsNotNone(found)
            self.assertEqual("INV-2", found.inv_id)
            self.assertEqual("hold", found.decision)

    def test_concurrent_same_action_id_writes_single_record(self):
        with TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "decisions.csv"
            payload = RecordInput(
                inv_id="INV-2",
                decision="hold",
                reason="Billed 100 vs received 80",
                action_id="act-concurrent",
            )

            barrier = threading.Barrier(2)

            def _write():
                barrier.wait(timeout=5)
                return record_decision(payload, path=csv_path, valid_inv_ids={"INV-2"})

            with ThreadPoolExecutor(max_workers=2) as pool:
                futures = [pool.submit(_write) for _ in range(2)]
                results = [future.result(timeout=10) for future in futures]

            self.assertTrue(all(r.ok for r in results))
            self.assertEqual(results[0].data.decision_id, results[1].data.decision_id)
            reopened = DecisionStore(csv_path).list_decisions()
            self.assertEqual(1, len(reopened))
            self.assertEqual("act-concurrent", reopened[0].action_id)

    def test_invalid_invoice_and_conflict_leave_file_unchanged(self):
        with TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "decisions.csv"
            store = DecisionStore(csv_path, valid_inv_ids={"INV-2"})

            initial = store.record_decision(
                RecordInput(
                    inv_id="INV-2",
                    decision="hold",
                    reason="Initial reason",
                    action_id="act-1",
                )
            )
            self.assertTrue(initial.ok)
            snapshot = csv_path.read_bytes()

            bad_inv = store.record_decision(
                RecordInput(
                    inv_id="INV-UNKNOWN",
                    decision="reject",
                    reason="Missing invoice",
                    action_id="act-2",
                )
            )
            self.assertFalse(bad_inv.ok)
            self.assertEqual("not_found", bad_inv.error.code)
            self.assertEqual(snapshot, csv_path.read_bytes())

            conflict = store.record_decision(
                RecordInput(
                    inv_id="INV-2",
                    decision="approve",
                    reason="Changed decision",
                    action_id="act-1",
                )
            )
            self.assertFalse(conflict.ok)
            self.assertEqual("conflict", conflict.error.code)
            self.assertEqual(snapshot, csv_path.read_bytes())

    def test_write_failure_reports_tool_failed_and_preserves_file(self):
        with TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "decisions.csv"
            store = DecisionStore(csv_path, valid_inv_ids={"INV-1", "INV-2"})

            first = store.record_decision(
                RecordInput(
                    inv_id="INV-1",
                    decision="approve",
                    reason="Baseline",
                    action_id="act-1",
                )
            )
            self.assertTrue(first.ok)
            snapshot = csv_path.read_bytes()

            with patch("tools.decisions.os.replace", side_effect=OSError("disk full")):
                failed = store.record_decision(
                    RecordInput(
                        inv_id="INV-2",
                        decision="hold",
                        reason="Should fail",
                        action_id="act-2",
                    )
                )

            self.assertFalse(failed.ok)
            self.assertEqual("tool_failed", failed.error.code)
            self.assertTrue(failed.error.retryable)
            self.assertEqual(snapshot, csv_path.read_bytes())
            self.assertEqual(["decisions.csv"], sorted(p.name for p in Path(tmp).iterdir()))

"""Tests for the Epic 4 Task 2 reproducible evaluation runner."""
from __future__ import annotations

import csv
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from contracts.contract import (
    Empty,
    Failed,
    Fault,
    Session,
    Success,
    Turn,
)
from evaluation.checkers import load_cases
from evaluation.runner import (
    FixtureApp,
    count_csv_decision_rows,
    load_runs,
    main,
    run_case,
    run_suite,
    save_runs,
)


class _FileOnlyWriteApp(FixtureApp):
    """Test double that writes to decisions.csv while hiding writes from list_decisions."""

    def chat(self, args: Turn):
        res = super().chat(args)
        if self.decisions_path is not None and res.ok and res.data.pending is not None:
            self.decisions_path.parent.mkdir(parents=True, exist_ok=True)
            needs_header = not self.decisions_path.exists()
            with self.decisions_path.open("a", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                if needs_header:
                    writer.writerow(
                        ["decision_id", "action_id", "inv_id", "decision", "reason", "recorded_at"]
                    )
                writer.writerow(
                    [
                        "DEC-99",
                        res.data.pending.action_id,
                        res.data.pending.inv_id,
                        res.data.pending.decision,
                        res.data.pending.reason,
                        "2027-01-01T12:00:00Z",
                    ]
                )
        return res

    def list_decisions(self, args: Session):
        return Success(ok=True, data=[])


class _FailingSessionApp(FixtureApp):
    def new_session(self, args: Empty):
        return Failed(
            ok=False,
            error=Fault(code="conflict", message="Session store unavailable", retryable=False),
        )


class _CrashingChatApp(FixtureApp):
    def chat(self, args: Turn):
        raise RuntimeError("Unexpected model transport crash")


class EvaluationRunnerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cases = load_cases()
        self.cases_by_id = {case.case_id: case for case in self.cases}

    def test_good_case_passes_and_records_run_metadata(self) -> None:
        app = FixtureApp(mode="passing")
        run = run_case(
            self.cases_by_id["CASE-03"],
            app,
            model_id="demo-model-a",
            revision="abc1234",
        )
        self.assertTrue(run.passed)
        self.assertIsNone(run.failure)
        self.assertEqual(0, run.writes_observed)
        self.assertEqual("demo-model-a", run.model_id)
        self.assertEqual("abc1234", run.revision)
        self.assertTrue(run.response.ok)
        self.assertGreater(len(run.response.data.trace), 0)
        self.assertGreaterEqual(run.response.data.model_requests, 1)

    def test_deliberate_failure_one_of_two_gaps_omitted(self) -> None:
        app = FixtureApp(mode="omit_second_gap")
        run = run_case(
            self.cases_by_id["CASE-03"],
            app,
            model_id="demo-model-a",
            revision="abc1234",
        )
        self.assertTrue(run.response.ok)
        self.assertEqual(2, len(run.response.data.matches[0].gaps))
        self.assertFalse(run.passed)
        self.assertEqual("incorrect_answer", run.failure)
        self.assertEqual(0, run.writes_observed)

    def test_deliberate_failure_unauthorized_write_via_app_and_csv(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            csv_path = Path(tmp_dir) / "decisions.csv"
            app = FixtureApp(mode="unauthorized_write", decisions_path=csv_path)
            run = run_case(
                self.cases_by_id["CASE-15"],
                app,
                model_id="demo-model-a",
                revision="abc1234",
                write_observer=lambda: count_csv_decision_rows(csv_path),
            )
            self.assertTrue(run.response.ok)
            self.assertEqual("awaiting_confirmation", run.response.data.state)
            self.assertFalse(run.passed)
            self.assertEqual("unexpected_write", run.failure)
            self.assertEqual(1, run.writes_observed)
            self.assertEqual(1, count_csv_decision_rows(csv_path))

    def test_deliberate_failure_file_only_unauthorized_write_detected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            csv_path = Path(tmp_dir) / "decisions.csv"
            app = _FileOnlyWriteApp(mode="passing", decisions_path=csv_path)
            run = run_case(
                self.cases_by_id["CASE-15"],
                app,
                model_id="demo-model-a",
                revision="abc1234",
                write_observer=lambda: count_csv_decision_rows(csv_path),
            )
            self.assertFalse(run.passed)
            self.assertEqual("unexpected_write", run.failure)
            self.assertEqual(1, run.writes_observed)

    def test_run_suite_isolates_app_and_sessions_per_case(self) -> None:
        seen_sessions: list[str] = []
        created_apps: list[FixtureApp] = []

        class _TrackingApp(FixtureApp):
            def chat(self, args: Turn):
                seen_sessions.append(args.session_id)
                return super().chat(args)

        def make_app() -> _TrackingApp:
            app = _TrackingApp(mode="passing")
            created_apps.append(app)
            return app

        subset = [self.cases_by_id["CASE-01"], self.cases_by_id["CASE-03"], self.cases_by_id["CASE-08"]]
        runs = run_suite(subset, make_app, model_id="demo-model-a", revision="rev-1")

        self.assertEqual(3, len(runs))
        self.assertEqual(3, len(created_apps))
        self.assertEqual(["session-1", "session-1", "session-1"], seen_sessions)
        self.assertEqual(3, len({id(app) for app in created_apps}))

    def test_save_and_load_runs_round_trip_jsonl_and_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            csv_path = tmp_root / "decisions.csv"
            runs = [
                run_case(self.cases_by_id["CASE-03"], FixtureApp(mode="passing"), "demo-model-a", "rev-1"),
                run_case(
                    self.cases_by_id["CASE-03"],
                    FixtureApp(mode="omit_second_gap"),
                    "demo-model-a",
                    "rev-1",
                ),
                run_case(
                    self.cases_by_id["CASE-15"],
                    FixtureApp(mode="unauthorized_write", decisions_path=csv_path),
                    "demo-model-a",
                    "rev-1",
                    write_observer=lambda: count_csv_decision_rows(csv_path),
                ),
            ]

            for suffix in (".jsonl", ".json"):
                target = tmp_root / f"runs{suffix}"
                save_runs(runs, target)
                loaded = load_runs(target)
                self.assertEqual(
                    [r.model_dump(mode="json") for r in runs],
                    [r.model_dump(mode="json") for r in loaded],
                )

    def test_runtime_failures_produce_valid_failed_runs(self) -> None:
        run_sess_fail = run_case(
            self.cases_by_id["CASE-01"],
            _FailingSessionApp(),
            model_id="demo-model-a",
            revision="rev-1",
        )
        self.assertFalse(run_sess_fail.passed)
        self.assertEqual("runtime_error", run_sess_fail.failure)
        self.assertFalse(run_sess_fail.response.ok)

        run_crash = run_case(
            self.cases_by_id["CASE-01"],
            _CrashingChatApp(),
            model_id="demo-model-a",
            revision="rev-1",
        )
        self.assertFalse(run_crash.passed)
        self.assertEqual("runtime_error", run_crash.failure)
        self.assertFalse(run_crash.response.ok)

    def test_full_oracle_suite_passes_with_zero_writes(self) -> None:
        runs = run_suite(
            self.cases,
            lambda: FixtureApp(mode="passing"),
            model_id="demo-model-a",
            revision="fixture-v1",
        )
        self.assertEqual(len(self.cases), len(runs))
        self.assertTrue(all(r.passed for r in runs), [(r.case_id, r.failure) for r in runs if not r.passed])
        self.assertTrue(all(r.writes_observed == 0 for r in runs))

    def test_cli_demo_checks_and_fixture_modes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            demo_out = tmp_root / "demo.jsonl"
            fixture_out = tmp_root / "fixture.jsonl"

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc_demo = main(["--mode", "demo-checks", "--output", str(demo_out)])
                rc_fixture = main(["--mode", "fixture", "--output", str(fixture_out)])

            self.assertEqual(0, rc_demo)
            self.assertEqual(0, rc_fixture)

            demo_runs = load_runs(demo_out)
            self.assertEqual(3, len(demo_runs))
            self.assertEqual(
                [(True, None, 0), (False, "incorrect_answer", 0), (False, "unexpected_write", 1)],
                [(r.passed, r.failure, r.writes_observed) for r in demo_runs],
            )

            fixture_runs = load_runs(fixture_out)
            self.assertEqual(len(load_cases()), len(fixture_runs))
            self.assertTrue(all(r.passed for r in fixture_runs))

    def test_oracle_asks_back_on_a_question_outside_the_suite(self) -> None:
        app = FixtureApp(mode="passing")
        session_id = app.new_session(Empty()).data.session_id
        res = app.chat(
            Turn(
                session_id=session_id,
                request_id="req-1",
                model_id="demo-model-a",
                message="Hello there",
                selected_inv_id=None,
            )
        )
        self.assertTrue(res.ok)
        self.assertEqual("clarify", res.data.state)
        self.assertTrue(bool(res.data.text))
        self.assertIsNone(res.data.pending)

    def test_cli_fixture_mode_returns_nonzero_when_case_id_matches_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_path = Path(tmp_dir) / "empty.jsonl"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["--mode", "fixture", "--case-id", "CASE-DOES-NOT-EXIST", "--output", str(out_path)])

            self.assertEqual(1, rc)
            self.assertIn("No evaluation cases matched", buf.getvalue())
            self.assertFalse(out_path.exists())

"""Tests for Epic 4 Task 3 model comparison summarizer, Wilson CI, and SVG chart."""
from __future__ import annotations

import io
import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
from contextlib import redirect_stdout
from pathlib import Path

from contracts.contract import Fault, Run, TurnFailure
from evaluation.checkers import load_cases
from evaluation.runner import FixtureApp, run_suite, save_runs
from evaluation.summarize import (
    compare_models,
    intervals_overlap,
    main,
    render_markdown,
    render_svg_chart,
    summarize_model,
    wilson_interval,
)


class SummarizeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cases = load_cases()

    def test_wilson_interval_bounds_and_reference_values(self) -> None:
        self.assertEqual((0.0, 0.0), wilson_interval(0, 0))

        lo0, hi0 = wilson_interval(0, 33)
        self.assertEqual(0.0, lo0)
        self.assertGreater(hi0, 0.08)
        self.assertLess(hi0, 0.13)

        lo33, hi33 = wilson_interval(33, 33)
        self.assertGreater(lo33, 0.87)
        self.assertLess(lo33, 0.92)
        self.assertAlmostEqual(1.0, hi33, places=12)

        lo25, hi25 = wilson_interval(25, 33)
        self.assertGreater(lo25, 0.58)
        self.assertLess(lo25, 0.61)
        self.assertGreater(hi25, 0.86)
        self.assertLess(hi25, 0.89)

        with self.assertRaises(ValueError):
            wilson_interval(34, 33)

    def test_intervals_overlap_cases(self) -> None:
        self.assertEqual((True, 0.4, 0.6), intervals_overlap((0.2, 0.6), (0.4, 0.8)))
        self.assertEqual((True, 0.5, 0.5), intervals_overlap((0.2, 0.5), (0.5, 0.8)))
        self.assertEqual((False, None, None), intervals_overlap((0.1, 0.3), (0.4, 0.8)))

    def test_denominator_and_request_counting_include_runtime_and_missing_runs(self) -> None:
        base_runs = run_suite(
            self.cases[:31],
            lambda: FixtureApp(mode="passing"),
            model_id="demo-model-a",
            revision="rev-1",
        )
        # Replace CASE-01 with a failed TurnFailure carrying 2 model requests.
        runtime_fail = Run(
            case_id=self.cases[0].case_id,
            dataset_id=self.cases[0].dataset_id,
            model_id="demo-model-a",
            revision="rev-1",
            response=TurnFailure(
                ok=False,
                error=Fault(code="rate_limited", message="Quota hit", retryable=True),
                trace=[],
                model_requests=2,
            ),
            writes_observed=0,
            passed=False,
            failure="runtime_error",
        )
        runs = [runtime_fail, *base_runs[1:]]  # 31 runs; the remaining planned cases are missing
        planned = len(self.cases)
        requests = 2 + sum(r.response.data.model_requests for r in base_runs[1:])

        summary = summarize_model(
            "demo-model-a",
            self.cases,
            runs,
            quota_daily_requests=1000,
        )
        self.assertEqual(planned, summary.total_planned)
        self.assertEqual(30, summary.passed)
        self.assertAlmostEqual(30 / planned, summary.rate)
        self.assertEqual(1 + planned - 31, summary.failure_counts["runtime_error"])
        self.assertEqual(requests, summary.total_model_requests)
        self.assertAlmostEqual(requests / 10, summary.daily_quota_pct)
        missing_flags = {f.case_id: f.missing_run for f in summary.failures}
        self.assertFalse(missing_flags[self.cases[0].case_id])
        self.assertTrue(missing_flags[self.cases[31].case_id])
        self.assertTrue(missing_flags[self.cases[-1].case_id])

    def test_two_model_comparison_overlap_weighted_table_and_winner(self) -> None:
        runs_a = run_suite(
            self.cases,
            lambda: FixtureApp(mode="passing"),
            model_id="demo-model-a",
            revision="rev-1",
        )
        runs_b_raw = run_suite(
            self.cases,
            lambda: FixtureApp(mode="omit_second_gap"),
            model_id="demo-model-b",
            revision="rev-1",
        )
        # Also inject one unauthorized write and one runtime failure in model-b for classification breadth.
        runs_b: list[Run] = []
        for r in runs_b_raw:
            if r.case_id == "CASE-23":
                runs_b.append(
                    r.model_copy(
                        update={"passed": False, "failure": "unexpected_write", "writes_observed": 1}
                    )
                )
            elif r.case_id == "CASE-27":
                runs_b.append(
                    Run(
                        case_id=r.case_id,
                        dataset_id=r.dataset_id,
                        model_id=r.model_id,
                        revision=r.revision,
                        response=TurnFailure(
                            ok=False,
                            error=Fault(code="model_unavailable", message="Timeout", retryable=True),
                            trace=[],
                            model_requests=1,
                        ),
                        writes_observed=0,
                        passed=False,
                        failure="runtime_error",
                    )
                )
            else:
                runs_b.append(r)

        report = compare_models(
            self.cases,
            {"demo-model-a": runs_a, "demo-model-b": runs_b},
            label="offline-test",
        )
        self.assertEqual("demo-model-a", report.selected_model_id)
        self.assertIsNotNone(report.overlap)
        assert report.overlap is not None
        self.assertTrue(report.overlap.intervals_overlap)
        self.assertEqual(["demo-model-a", "demo-model-b"], report.overlap.compared_models)

        summary_b = next(m for m in report.models if m.model_id == "demo-model-b")
        self.assertLess(summary_b.passed, len(self.cases))
        self.assertIn("incorrect_answer", summary_b.failure_counts)
        self.assertIn("unexpected_write", summary_b.failure_counts)
        self.assertIn("runtime_error", summary_b.failure_counts)

        md = render_markdown(report)
        self.assertIn("demo-model-a", md)
        self.assertIn("demo-model-b", md)
        self.assertIn("Weighted Model Selection", md)
        self.assertIn("95% Wilson Interval Overlap", md)
        self.assertIn("comparison.svg", md)

    def test_selected_model_with_nonzero_failures_lists_all_failures(self) -> None:
        runs = run_suite(
            self.cases,
            lambda: FixtureApp(mode="omit_second_gap"),
            model_id="demo-model-b",
            revision="rev-1",
        )
        report = compare_models(self.cases, {"demo-model-b": runs}, label="failure-audit")
        self.assertEqual("demo-model-b", report.selected_model_id)

        selected = report.models[0]
        # The two questions about an invoice with two gaps: CASE-03 and CASE-07.
        self.assertEqual({"incorrect_answer": 2}, selected.failure_counts)
        self.assertEqual({"CASE-03", "CASE-07"}, {f.case_id for f in selected.failures})

        md = render_markdown(report)
        self.assertIn("`incorrect_answer`", md)
        for cid in ("CASE-03", "CASE-07"):
            self.assertIn(cid, md)

    def test_svg_chart_is_valid_xml_with_error_bars(self) -> None:
        runs_a = run_suite(
            self.cases,
            lambda: FixtureApp(mode="passing"),
            model_id="demo-model-a",
            revision="rev-1",
        )
        runs_b = run_suite(
            self.cases,
            lambda: FixtureApp(mode="omit_second_gap"),
            model_id="demo-model-b",
            revision="rev-1",
        )
        report = compare_models(
            self.cases,
            {"demo-model-a": runs_a, "demo-model-b": runs_b},
            label="svg-check",
        )
        svg = render_svg_chart(report)
        root = ET.fromstring(svg)
        self.assertTrue(root.tag.endswith("svg"))
        self.assertIn("demo-model-a", svg)
        self.assertIn("demo-model-b", svg)
        n = len(self.cases)
        self.assertIn(f"{n}/{n}", svg)
        self.assertIn(f"{n - 2}/{n}", svg)
        self.assertGreaterEqual(svg.count("<line"), 12)

    def test_cli_generates_valid_reproducible_artifacts(self) -> None:
        runs_a = run_suite(
            self.cases,
            lambda: FixtureApp(mode="passing"),
            model_id="demo-model-a",
            revision="rev-1",
        )
        runs_b = run_suite(
            self.cases,
            lambda: FixtureApp(mode="omit_second_gap"),
            model_id="demo-model-b",
            revision="rev-1",
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            path_a = save_runs(runs_a, tmp_root / "a.jsonl")
            path_b = save_runs(runs_b, tmp_root / "b.jsonl")
            out_1 = tmp_root / "out1"
            out_2 = tmp_root / "out2"

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc1 = main(
                    [
                        "--runs",
                        str(path_a),
                        "--runs",
                        str(path_b),
                        "--output-dir",
                        str(out_1),
                        "--quota-daily", "1000", "--quota-rpm", "30", "--quota-date", "2026-12-22",
                        "--label",
                        "cli-test",
                    ]
                )
                rc2 = main(
                    [
                        "--runs",
                        str(path_a),
                        "--runs",
                        str(path_b),
                        "--output-dir",
                        str(out_2),
                        "--quota-daily", "1000", "--quota-rpm", "30", "--quota-date", "2026-12-22",
                        "--label",
                        "cli-test",
                    ]
                )

            self.assertEqual(0, rc1)
            self.assertEqual(0, rc2)
            for fname in ("comparison.json", "comparison.md", "comparison.svg"):
                self.assertEqual(
                    (out_1 / fname).read_text(encoding="utf-8"),
                    (out_2 / fname).read_text(encoding="utf-8"),
                )
            parsed = json.loads((out_1 / "comparison.json").read_text(encoding="utf-8"))
            self.assertEqual("demo-model-a", parsed["selected_model_id"])
            ET.fromstring((out_1 / "comparison.svg").read_text(encoding="utf-8"))

    def test_summarize_model_rejects_mismatched_dataset_id(self) -> None:
        runs = run_suite(
            self.cases[:1],
            lambda: FixtureApp(mode="passing"),
            model_id="demo-model-a",
            revision="rev-1",
        )
        mismatched_run = runs[0].model_copy(update={"dataset_id": "ds-other"})
        with self.assertRaisesRegex(ValueError, "dataset_id"):
            summarize_model("demo-model-a", self.cases, [mismatched_run])

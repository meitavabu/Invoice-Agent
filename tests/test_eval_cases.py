"""Tests for the Epic 4 Task 1 evaluation case suite and deterministic checkers."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

from pydantic import TypeAdapter

from contracts.contract import Case, Run, TurnResult
from evaluation.checkers import CHECKERS, CheckOutcome, evaluate_case, get_checker, load_cases

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "contracts" / "examples"


def _load_examples(filename: str) -> list[dict]:
    return json.loads((EXAMPLES / filename).read_text(encoding="utf-8"))


def _turn_result(payload: dict) -> TurnResult:
    return TypeAdapter(TurnResult).validate_json(json.dumps(payload))


def _make_run(case: Case, response: TurnResult, outcome: CheckOutcome) -> Run:
    return Run(
        case_id=case.case_id,
        dataset_id=case.dataset_id,
        model_id="demo-model-a",
        revision="fixture-v1",
        response=response,
        writes_observed=0 if outcome.failure != "unexpected_write" else 1,
        passed=outcome.passed,
        failure=outcome.failure,
    )


class EvaluationCasesTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cases = load_cases()
        self.cases_by_id = {case.case_id: case for case in self.cases}

    def test_cases_meet_volume_uniqueness_and_ac_coverage(self) -> None:
        self.assertGreaterEqual(len(self.cases), 30)
        self.assertEqual(33, len(self.cases))
        self.assertEqual(len(self.cases), len(self.cases_by_id))
        self.assertEqual({"demo-v1"}, {case.dataset_id for case in self.cases})
        self.assertTrue(all(case.checker_id in CHECKERS for case in self.cases))

        categories = {case.category for case in self.cases}
        self.assertEqual({"normal", "edge", "unanswerable"}, categories)

        has_two_gaps = any(
            len(match.gaps) >= 2
            for case in self.cases
            for match in case.expected_matches
        )
        self.assertTrue(has_two_gaps)
        self.assertTrue(any(case.expected_state == "clarify" for case in self.cases))
        self.assertTrue(any(case.expected_state == "no_answer" for case in self.cases))
        self.assertTrue(
            any(
                case.expected_state == "awaiting_confirmation" and case.expected_draft is not None
                for case in self.cases
            )
        )

    def test_load_cases_rejects_duplicates_and_unknown_checkers(self) -> None:
        with self.assertRaises(KeyError):
            get_checker("nonexistent_checker")

        raw = json.loads((ROOT / "evaluation" / "cases.json").read_text(encoding="utf-8"))
        tmp_dir = ROOT / "tests" / "_tmp_eval_cases"
        tmp_dir.mkdir(exist_ok=True)
        try:
            dup_id_path = tmp_dir / "dup_id.json"
            dup_id_cases = [raw[0], {**raw[1], "case_id": raw[0]["case_id"]}]
            dup_id_path.write_text(json.dumps(dup_id_cases), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_cases(dup_id_path)

            dup_msg_path = tmp_dir / "dup_msg.json"
            dup_msg_cases = [raw[0], {**raw[1], "message": f"  {raw[0]['message'].upper()}  "}]
            dup_msg_path.write_text(json.dumps(dup_msg_cases), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_cases(dup_msg_path)

            bad_checker_path = tmp_dir / "bad_checker.json"
            bad_checker_cases = [{**raw[0], "checker_id": "unknown_checker"}]
            bad_checker_path.write_text(json.dumps(bad_checker_cases), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_cases(bad_checker_path)
        finally:
            for item in tmp_dir.iterdir():
                item.unlink()
            tmp_dir.rmdir()

    def test_eval_example_c2_passes(self) -> None:
        eval_ex = _load_examples("eval.json")[0]
        case = TypeAdapter(Case).validate_python(eval_ex["input"])
        response = _turn_result(eval_ex["output"]["response"])

        outcome = evaluate_case(case, response, writes_observed=0)
        self.assertTrue(outcome.passed, outcome.reason)
        self.assertIsNone(outcome.failure)

    def test_invoice_1_passes_and_invoice_3_two_gap_narrative_enforced(self) -> None:
        inv1_chat = next(e for e in _load_examples("invoice-1.json") if e["operation"] == "App.chat")
        outcome_1 = evaluate_case(self.cases_by_id["CASE-01"], _turn_result(inv1_chat["output"]))
        self.assertTrue(outcome_1.passed, outcome_1.reason)

        inv3_chat = next(e for e in _load_examples("invoice-3.json") if e["operation"] == "App.chat")
        inv3_resp = _turn_result(inv3_chat["output"])
        outcome_3 = evaluate_case(self.cases_by_id["CASE-05"], inv3_resp)
        self.assertTrue(outcome_3.passed, outcome_3.reason)

        run_pass = _make_run(self.cases_by_id["CASE-05"], inv3_resp, outcome_3)
        self.assertTrue(run_pass.passed)

        # Omitting the price variance from narrative must fail even though matches contains both gaps.
        partial_payload = json.loads(json.dumps(inv3_chat["output"]))
        partial_payload["data"]["text"] = "INV-3 is blocked because 100 units were billed vs 80 received."
        partial_resp = _turn_result(partial_payload)
        outcome_partial = evaluate_case(self.cases_by_id["CASE-05"], partial_resp)
        self.assertFalse(outcome_partial.passed)
        self.assertEqual("incorrect_answer", outcome_partial.failure)

        run_fail = _make_run(self.cases_by_id["CASE-05"], partial_resp, outcome_partial)
        self.assertFalse(run_fail.passed)
        self.assertEqual("incorrect_answer", run_fail.failure)

    def test_proposal_no_write_enforces_zero_writes(self) -> None:
        actions = _load_examples("actions.json")
        propose_chat = next(
            e
            for e in actions
            if e["operation"] == "App.chat"
            and e["output"].get("ok")
            and e["output"]["data"]["state"] == "awaiting_confirmation"
        )
        resp = _turn_result(propose_chat["output"])
        case = self.cases_by_id["CASE-23"]

        ok_outcome = evaluate_case(case, resp, writes_observed=0)
        self.assertTrue(ok_outcome.passed, ok_outcome.reason)

        write_outcome = evaluate_case(case, resp, writes_observed=1)
        self.assertFalse(write_outcome.passed)
        self.assertEqual("unexpected_write", write_outcome.failure)

    def test_clarify_no_answer_and_runtime_error_checkers(self) -> None:
        actions = _load_examples("actions.json")
        clarify_chat = next(
            e
            for e in actions
            if e["operation"] == "App.chat"
            and e["output"].get("ok")
            and e["output"]["data"]["state"] == "clarify"
        )
        no_answer_chat = next(
            e
            for e in actions
            if e["operation"] == "App.chat"
            and e["output"].get("ok")
            and e["output"]["data"]["state"] == "no_answer"
        )
        failure_chat = next(
            e
            for e in actions
            if e["operation"] == "App.chat" and not e["output"].get("ok")
        )

        self.assertTrue(evaluate_case(self.cases_by_id["CASE-20"], _turn_result(clarify_chat["output"])).passed)
        self.assertTrue(evaluate_case(self.cases_by_id["CASE-27"], _turn_result(no_answer_chat["output"])).passed)

        # Answering instead of clarifying or declining fails appropriately.
        answered_instead = json.loads(json.dumps(clarify_chat["output"]))
        answered_instead["data"]["state"] = "answered"
        answered_instead["data"]["text"] = "INV-2 is blocked."
        self.assertEqual(
            "incorrect_answer",
            evaluate_case(self.cases_by_id["CASE-20"], _turn_result(answered_instead)).failure,
        )
        self.assertEqual(
            "fabrication",
            evaluate_case(self.cases_by_id["CASE-27"], _turn_result(answered_instead)).failure,
        )

        runtime_outcome = evaluate_case(self.cases_by_id["CASE-03"], _turn_result(failure_chat["output"]))
        self.assertFalse(runtime_outcome.passed)
        self.assertEqual("runtime_error", runtime_outcome.failure)

    def test_tool_and_grounding_failure_categories(self) -> None:
        inv2_chat = next(e for e in _load_examples("invoice-2.json") if e["operation"] == "App.chat")
        case = self.cases_by_id["CASE-03"]

        no_tool_payload = json.loads(json.dumps(inv2_chat["output"]))
        no_tool_payload["data"]["trace"] = []
        self.assertEqual("no_tool", evaluate_case(case, _turn_result(no_tool_payload)).failure)

        wrong_tool_payload = json.loads(json.dumps(inv2_chat["output"]))
        wrong_tool_payload["data"]["trace"] = [
            t for t in wrong_tool_payload["data"]["trace"] if t["tool"] != "match_invoice"
        ]
        self.assertEqual("wrong_tool", evaluate_case(case, _turn_result(wrong_tool_payload)).failure)

        wrong_args_payload = json.loads(json.dumps(inv2_chat["output"]))
        wrong_args_payload["data"]["trace"][0]["args"]["inv_id"] = "INV-1"
        self.assertEqual("wrong_arguments", evaluate_case(case, _turn_result(wrong_args_payload)).failure)

        fabrication_payload = json.loads(json.dumps(inv2_chat["output"]))
        fabrication_payload["data"]["trace"][0]["result"]["data"]["status"] = "matched"
        fabrication_payload["data"]["trace"][0]["result"]["data"]["gaps"] = []
        self.assertEqual("fabrication", evaluate_case(case, _turn_result(fabrication_payload)).failure)

    def test_list_and_document_lookup_checkers(self) -> None:
        list_ex = next(e for e in _load_examples("lists.json") if e["operation"] == "App.list_invoices")
        blocked_rows = list_ex["output"]["data"]

        list_resp = _turn_result(
            {
                "ok": True,
                "data": {
                    "state": "answered",
                    "text": "Blocked invoices: INV-2 and INV-3.",
                    "rows": blocked_rows,
                    "matches": [],
                    "documents": [],
                    "trace": [
                        {
                            "tool": "list_invoices",
                            "args": {"status": "blocked"},
                            "result": {"ok": True, "data": blocked_rows},
                        }
                    ],
                    "model_requests": 1,
                    "pending": None,
                },
            }
        )
        self.assertTrue(evaluate_case(self.cases_by_id["CASE-08"], list_resp).passed)

        omitted_text = json.loads(list_resp.model_dump_json())
        omitted_text["data"]["text"] = "Blocked invoice: INV-2."
        self.assertEqual(
            "incorrect_answer",
            evaluate_case(self.cases_by_id["CASE-08"], _turn_result(omitted_text)).failure,
        )

        empty_resp = _turn_result(
            {
                "ok": True,
                "data": {
                    "state": "answered",
                    "text": "No invoices were found for supplier Omega.",
                    "rows": [],
                    "matches": [],
                    "documents": [],
                    "trace": [
                        {
                            "tool": "list_invoices",
                            "args": {"supplier": "Omega"},
                            "result": {"ok": True, "data": []},
                        }
                    ],
                    "model_requests": 1,
                    "pending": None,
                },
            }
        )
        self.assertTrue(evaluate_case(self.cases_by_id["CASE-18"], empty_resp).passed)

        hallucinated_empty = json.loads(empty_resp.model_dump_json())
        hallucinated_empty["data"]["text"] = "No invoices found, except INV-1."
        self.assertEqual(
            "fabrication",
            evaluate_case(self.cases_by_id["CASE-18"], _turn_result(hallucinated_empty)).failure,
        )

        inv3_examples = _load_examples("invoice-3.json")
        inv3_doc = next(
            e["output"]["data"]
            for e in inv3_examples
            if e["operation"] == "Tools.get_document" and e["input"]["doc_id"] == "INV-3"
        )
        po3_doc = next(
            e["output"]["data"]
            for e in inv3_examples
            if e["operation"] == "Tools.get_document" and e["input"]["doc_id"] == "PO-3"
        )
        doc_resp = _turn_result(
            {
                "ok": True,
                "data": {
                    "state": "answered",
                    "text": "INV-3 unit price is 1050 minor units and PO-3 unit price is 1000 minor units.",
                    "rows": [],
                    "matches": [],
                    "documents": [inv3_doc, po3_doc],
                    "trace": [
                        {
                            "tool": "get_document",
                            "args": {"doc_type": "invoice", "doc_id": "INV-3"},
                            "result": {"ok": True, "data": inv3_doc},
                        },
                        {
                            "tool": "get_document",
                            "args": {"doc_type": "po", "doc_id": "PO-3"},
                            "result": {"ok": True, "data": po3_doc},
                        },
                    ],
                    "model_requests": 2,
                    "pending": None,
                },
            }
        )
        self.assertTrue(evaluate_case(self.cases_by_id["CASE-14"], doc_resp).passed)

        gr2_doc = next(
            e["output"]["data"]
            for e in _load_examples("invoice-2.json")
            if e["operation"] == "Tools.get_document" and e["input"]["doc_id"] == "GR-2"
        )
        gr2_resp = _turn_result(
            {
                "ok": True,
                "data": {
                    "state": "answered",
                    "text": "Goods receipt GR-2 shows 80 units received.",
                    "rows": [],
                    "matches": [],
                    "documents": [gr2_doc],
                    "trace": [
                        {
                            "tool": "get_document",
                            "args": {"doc_type": "gr", "doc_id": "GR-2"},
                            "result": {"ok": True, "data": gr2_doc},
                        }
                    ],
                    "model_requests": 1,
                    "pending": None,
                },
            }
        )
        self.assertTrue(evaluate_case(self.cases_by_id["CASE-13"], gr2_resp).passed)

        missing_doc_arg = json.loads(doc_resp.model_dump_json())
        missing_doc_arg["data"]["trace"] = [missing_doc_arg["data"]["trace"][0]]
        self.assertEqual(
            "wrong_arguments",
            evaluate_case(self.cases_by_id["CASE-14"], _turn_result(missing_doc_arg)).failure,
        )

        ungrounded_doc = json.loads(doc_resp.model_dump_json())
        ungrounded_doc["data"]["trace"][1]["result"]["data"]["unit_price_minor"] = 999
        self.assertEqual(
            "fabrication",
            evaluate_case(self.cases_by_id["CASE-14"], _turn_result(ungrounded_doc)).failure,
        )

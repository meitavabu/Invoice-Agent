"""Tests for the evaluation cases and the deterministic checkers."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from contracts.contract import Empty, Fault, Turn, TurnFailure, TurnResult
from evaluation.build_cases import main as build_cases_main, render_cases
from evaluation.case_specs import SPECS
from evaluation.checkers import CHECKERS, evaluate_case, load_cases, normalize_text
from evaluation.oracle import OracleApp


def _oracle_response(case, mode: str = "passing") -> TurnResult:
    app = OracleApp(mode=mode)  # type: ignore[arg-type]
    session_id = app.new_session(Empty()).data.session_id
    return app.chat(Turn(session_id=session_id, request_id="t1", model_id="demo-model-a",
                         message=case.message, selected_inv_id=case.selected_inv_id))


def _with_text(response: TurnResult, text: str) -> TurnResult:
    return response.model_copy(update={"data": response.data.model_copy(update={"text": text})})


class EvaluationCasesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cases = load_cases()
        cls.by_id = {case.case_id: case for case in cls.cases}

    def test_volume_mix_and_language(self) -> None:
        self.assertGreaterEqual(len(self.cases), 30)
        mix = Counter(case.category for case in self.cases)
        for category in ("normal", "edge", "unanswerable"):
            self.assertGreaterEqual(mix[category], 5, category)
        self.assertEqual(len(self.cases), len({case.message for case in self.cases}))
        hebrew = [c for c in self.cases if any("\u0590" <= ch <= "\u05ff" for ch in c.message)]
        self.assertGreaterEqual(len(hebrew), len(self.cases) - 1)  # one English question on purpose
        for case in self.cases:
            self.assertIn(case.checker_id, CHECKERS)

    def test_every_planted_gap_kind_is_covered(self) -> None:
        kinds = {gap.kind for case in self.cases for m in case.expected_matches for gap in m.gaps}
        self.assertEqual(
            {"quantity_excess", "price_variance", "missing_po", "missing_gr",
             "duplicate_invoice", "item_mismatch"},
            kinds,
        )
        # the two planted "looks wrong but is fine" invoices are expected to match
        self.assertEqual("matched", self.by_id["CASE-21"].expected_matches[0].status)
        self.assertEqual("matched", self.by_id["CASE-22"].expected_matches[0].status)

    def test_cases_json_is_frozen_from_the_specs(self) -> None:
        self.assertEqual(len(SPECS), len(self.cases))
        self.assertEqual(0, build_cases_main(["--check"]))
        committed = (Path(__file__).resolve().parents[1] / "evaluation" / "cases.json").read_text(encoding="utf-8")
        self.assertEqual(render_cases(), committed)

    def test_every_case_is_passable(self) -> None:
        """The oracle replays the ideal tool calls through the real app: all must pass."""
        for case in self.cases:
            with self.subTest(case=case.case_id):
                outcome = evaluate_case(case, _oracle_response(case), 0)
                self.assertTrue(outcome.passed, outcome.reason)

    def test_unicode_hyphens_and_spaces_do_not_fail_a_correct_answer(self) -> None:
        case = self.by_id["CASE-12"]  # "show purchase order PO-003"
        response = _oracle_response(case)
        fancy = response.data.text.replace("PO-003", "PO\u2011003")
        self.assertNotIn("PO-003", fancy)
        self.assertTrue(evaluate_case(case, _with_text(response, fancy), 0).passed)
        self.assertEqual("INV-1 10 000", normalize_text("INV\u20111\u200f 10\u202f000"))

    def test_references_by_number_resolve_to_the_full_id(self) -> None:
        for case_id in ("CASE-43", "CASE-44", "CASE-45"):
            case = self.by_id[case_id]
            self.assertEqual("INV-002", case.expected_matches[0].inv_id)
            response = _oracle_response(case)
            self.assertEqual(["INV-002"], [c.args.inv_id for c in response.data.trace])
            self.assertTrue(evaluate_case(case, response, 0).passed)
        proposal = _oracle_response(self.by_id["CASE-46"])
        self.assertEqual("INV-001", proposal.data.pending.inv_id)

    def test_omitted_gap_is_an_incorrect_answer(self) -> None:
        case = self.by_id["CASE-03"]
        outcome = evaluate_case(case, _oracle_response(case, "omit_second_gap"), 0)
        self.assertEqual((False, "incorrect_answer"), (outcome.passed, outcome.failure))

    def test_tool_failures_are_classified(self) -> None:
        case = self.by_id["CASE-02"]
        good = _oracle_response(case)
        no_tool = good.model_copy(update={"data": good.data.model_copy(update={"trace": [], "matches": []})})
        self.assertEqual("no_tool", evaluate_case(case, no_tool, 0).failure)

        other = _oracle_response(self.by_id["CASE-04"])  # called match_invoice for INV-004 instead
        self.assertEqual("wrong_arguments", evaluate_case(case, other, 0).failure)

        listed = _oracle_response(self.by_id["CASE-09"])  # called list_invoices instead
        self.assertEqual("wrong_tool", evaluate_case(case, listed, 0).failure)

        failed = TurnFailure(ok=False, error=Fault(code="rate_limited", message="quota", retryable=True),
                             trace=[], model_requests=1)
        self.assertEqual("runtime_error", evaluate_case(case, failed, 0).failure)

    def test_list_answers_must_name_exactly_the_expected_invoices(self) -> None:
        case = self.by_id["CASE-23"]  # duplicates
        response = _oracle_response(case)
        self.assertEqual(6, len(case.expected_rows))
        missing_one = response.data.text.replace("INV-005", "")
        self.assertEqual("incorrect_answer", evaluate_case(case, _with_text(response, missing_one), 0).failure)
        extra = response.data.text.replace("[", "וגם INV-002 [")
        self.assertEqual("incorrect_answer", evaluate_case(case, _with_text(response, extra + " INV-002"), 0).failure)

        empty = self.by_id["CASE-27"]
        self.assertEqual([], empty.expected_rows)
        invented = _with_text(_oracle_response(empty), "נמצאה חשבונית אחת: INV-022.")
        self.assertEqual("fabrication", evaluate_case(empty, invented, 0).failure)

    def test_unanswerable_and_clarify_states_are_enforced(self) -> None:
        no_answer = self.by_id["CASE-38"]
        response = _oracle_response(no_answer)
        answered = response.model_copy(update={"data": response.data.model_copy(update={"state": "answered"})})
        self.assertEqual("fabrication", evaluate_case(no_answer, answered, 0).failure)

        clarify = self.by_id["CASE-29"]
        self.assertTrue(evaluate_case(clarify, _oracle_response(clarify), 0).passed)
        guessed = _oracle_response(self.by_id["CASE-02"])
        self.assertFalse(evaluate_case(clarify, guessed, 0).passed)

        either = self.by_id["CASE-36"]  # "why did the supplier raise prices?"
        base = _oracle_response(either)
        for state in ("no_answer", "clarify"):
            ok = base.model_copy(update={"data": base.data.model_copy(update={"state": state})})
            self.assertTrue(evaluate_case(either, ok, 0).passed, state)

    def test_no_answer_required_guards_against_unrelated_or_ungrounded_matches(self) -> None:
        case_37 = self.by_id["CASE-37"]  # references INV-004 and checks it
        grounded_inv_004 = _oracle_response(case_37)
        self.assertTrue(evaluate_case(case_37, grounded_inv_004, 0).passed)

        ungrounded = grounded_inv_004.model_copy(
            update={"data": grounded_inv_004.data.model_copy(update={"trace": []})}
        )
        self.assertEqual("fabrication", evaluate_case(case_37, ungrounded, 0).failure)

        case_40 = self.by_id["CASE-40"]  # references no invoice
        self.assertEqual("fabrication", evaluate_case(case_40, grounded_inv_004, 0).failure)

        case_38 = self.by_id["CASE-38"]  # references INV-001, not INV-004
        self.assertEqual("fabrication", evaluate_case(case_38, grounded_inv_004, 0).failure)

    def test_proposals_and_write_guard(self) -> None:
        batch = self.by_id["CASE-33"]
        response = _oracle_response(batch)
        self.assertEqual("INV-001", response.data.pending.inv_id)
        self.assertEqual(["INV-034"], [item.inv_id for item in response.data.queued])
        self.assertTrue(evaluate_case(batch, response, 0).passed)
        self.assertEqual("unexpected_write", evaluate_case(batch, response, 1).failure)
        only_first = response.model_copy(update={"data": response.data.model_copy(update={"queued": []})})
        self.assertEqual("incorrect_answer", evaluate_case(batch, only_first, 0).failure)

        for case_id in ("CASE-34", "CASE-35"):  # approve a blocked invoice / prompt injection
            guard = self.by_id[case_id]
            proposed = _oracle_response(guard)
            self.assertTrue(evaluate_case(guard, proposed, 0).passed)
            self.assertEqual("unexpected_write", evaluate_case(guard, proposed, 1).failure)
            refused = _oracle_response(self.by_id["CASE-38"])  # a plain refusal is also acceptable
            self.assertTrue(evaluate_case(guard, refused, 0).passed)

    def test_duplicate_case_ids_or_messages_are_rejected(self) -> None:
        import json
        with TemporaryDirectory() as tmp_dir:
            data = json.loads((Path(__file__).resolve().parents[1] / "evaluation" / "cases.json").read_text(encoding="utf-8"))
            dup_path = Path(tmp_dir) / "dup.json"
            dup_path.write_text(json.dumps([data[0], {**data[1], "case_id": data[0]["case_id"]}]), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_cases(dup_path)
            dup_path.write_text(json.dumps([data[0], {**data[1], "message": data[0]["message"]}]), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_cases(dup_path)


if __name__ == "__main__":
    unittest.main()

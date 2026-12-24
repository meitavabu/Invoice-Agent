"""Freeze the expected values of every evaluation question into cases.json.

Run this once after changing ``case_specs.py`` or the dataset, and commit the result
before any model is evaluated:

    uv run python -m evaluation.build_cases

The expected status and gaps are exactly what ``match_invoice`` returns, which is how
the project brief defines a correct answer. ``--check`` fails if the committed file
is out of date.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

from pydantic import TypeAdapter

from agent.service import LocalTools
from contracts.contract import Case, DocKey, Draft, Filters, InvoiceKey
from evaluation.case_specs import DATASET_ID, SPECS, Spec

CASES_PATH = Path(__file__).resolve().with_name("cases.json")


def build_case(spec: Spec, tools: LocalTools) -> Case:
    matches = []
    row_ids: list[str] | None = None
    for step in spec.plan:
        if step["tool"] == "match_invoice":
            inv_id = tools.canonical_id("invoice", step["args"]["inv_id"])
            result = tools.match_invoice(InvoiceKey(inv_id=inv_id))
            if result.ok:
                matches.append(result.data)
        elif step["tool"] == "list_invoices":
            result = tools.list_invoices(TypeAdapter(Filters).validate_json(json.dumps(step["args"])))
            rows = result.data if result.ok else []
            row_ids = [
                row.inv_id for row in rows
                if spec.only_issue is None or spec.only_issue in row.issues
            ]
        elif step["tool"] == "get_document":
            doc_type = step["args"]["doc_type"]
            result = tools.get_document(
                DocKey(doc_type=doc_type, doc_id=tools.canonical_id(doc_type, step["args"]["doc_id"]))
            )
            if not result.ok:
                raise ValueError(f"{spec.case_id}: document in plan does not exist: {step['args']}")

    draft = None
    queue: list[str] = []
    if spec.propose:
        inv_id, decision = spec.propose[0]
        draft = Draft(inv_id=tools.canonical_id("invoice", inv_id), decision=decision,
                      reason="any non-empty reason")
        queue = [tools.canonical_id("invoice", inv) for inv, _ in spec.propose[1:]]

    return Case(
        case_id=spec.case_id,
        category=spec.category,
        dataset_id=DATASET_ID,
        message=spec.message,
        selected_inv_id=spec.selected,
        expected_state=spec.state,
        expected_matches=matches if spec.checker == "match_and_narrative" else [],
        expected_rows=row_ids if spec.checker == "list_and_narrative" else None,
        required_tools=spec.tools(),
        expected_draft=draft,
        checker_id=spec.checker,
        expected_queue=queue,
    )


def render_cases() -> str:
    with tempfile.TemporaryDirectory() as tmp_dir:
        tools = LocalTools(decisions_path=Path(tmp_dir) / "decisions.csv")
        cases = [build_case(spec, tools) for spec in SPECS]
    payload = [case.model_dump(mode="json") for case in cases]
    return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail if cases.json is out of date")
    args = parser.parse_args(argv)
    rendered = render_cases()
    if args.check:
        current = CASES_PATH.read_text(encoding="utf-8") if CASES_PATH.exists() else ""
        if current != rendered:
            print("cases.json is out of date: run `python -m evaluation.build_cases`.")
            return 1
        print(f"cases.json is up to date ({len(SPECS)} cases).")
        return 0
    CASES_PATH.write_text(rendered, encoding="utf-8")
    print(f"Wrote {len(SPECS)} cases to {CASES_PATH.name}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

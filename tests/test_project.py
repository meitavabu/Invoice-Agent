"""Standard-library checks for the scaffold and the shared example corpus."""
import json
import re
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class ProjectTests(unittest.TestCase):
    def test_target_python(self):
        metadata = tomllib.loads((ROOT / "pyproject.toml").read_text())
        self.assertEqual(">=3.13,<3.14", metadata["project"]["requires-python"])
        self.assertEqual("3.13", (ROOT / ".python-version").read_text().strip())

    def test_specs_and_relative_links(self):
        epics = sorted((ROOT / "docs").glob("epic-*"))
        self.assertEqual(4, len(epics))
        for epic in epics:
            specs = sorted(epic.glob("[0-9][0-9]-*.md"))
            self.assertGreaterEqual(len(specs), 5)
            for spec in specs:
                content = spec.read_text()
                for heading in ("(AC)", "(DoD)"):
                    self.assertIn(heading, content)
        for page in ROOT.rglob("*.md"):
            if ".venv" in page.parts:
                continue
            for href in re.findall(r"\]\(([^()]+)\)", page.read_text()):
                if "://" not in href:
                    self.assertTrue((page.parent / href.split("#")[0]).exists(), (page, href))

    def test_fixture_coverage(self):
        contracts = ROOT / "contracts"
        operations = set(json.loads((contracts / "schemas.json").read_text()))
        examples = [case for file in (contracts / "examples").glob("*.json")
                    for case in json.loads(file.read_text()) if "invalid" not in case]
        self.assertEqual(operations, {case["operation"] for case in examples})

    def test_reference_scenarios(self):
        for idx, expected in enumerate([[], ["quantity_excess"], ["quantity_excess", "price_variance"]], 1):
            cases = json.loads((ROOT / f"contracts/examples/invoice-{idx}.json").read_text())
            result = next(case["output"]["data"] for case in cases if case["operation"] == "Tools.match_invoice")
            self.assertEqual(expected, [gap["kind"] for gap in result["gaps"]])

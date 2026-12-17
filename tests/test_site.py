"""Tests for Epic 4 Task 5 static project submission site and asset builder."""
from __future__ import annotations

import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from evaluation.build_report import count_pdf_pages
from evaluation.build_site import build_site_assets, validate_site_links

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"


class ProjectSiteTests(unittest.TestCase):
    def test_gitignore_allows_tracking_site_directory(self) -> None:
        lines = [line.strip() for line in (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()]
        self.assertNotIn("/site", lines)

    def test_site_files_assets_and_links_are_valid(self) -> None:
        for rel in (
            "index.html",
            "styles.css",
            "README.md",
            "assets/report.pdf",
            "assets/comparison-offline.svg",
        ):
            self.assertTrue((SITE / rel).exists(), f"Missing site artifact: {rel}")

        self.assertEqual([], validate_site_links(SITE))

        pdf_path = SITE / "assets" / "report.pdf"
        self.assertTrue(pdf_path.read_bytes().startswith(b"%PDF-"))
        pages = count_pdf_pages(pdf_path)
        self.assertGreaterEqual(pages, 2)
        self.assertLessEqual(pages, 3)

        svg_text = (SITE / "assets" / "comparison-offline.svg").read_text(encoding="utf-8")
        root = ET.fromstring(svg_text)
        self.assertTrue(root.tag.endswith("svg"))
        self.assertIn("33/33", svg_text)
        self.assertIn("29/33", svg_text)

    def test_index_html_contains_all_required_ac_sections(self) -> None:
        html_text = (SITE / "index.html").read_text(encoding="utf-8")
        required_tokens = [
            "shirarot24",
            "meitavabu",
            "shiryaron",
            "OhadRosenson",
            "https://github.com/meitavabu/Invoice-Agent",
            "assets/report.pdf",
            "assets/comparison-offline.svg",
            "Cold-Start Note",
            "backup",
            "5-Minute Presentation Plan",
            "Appendix B",
            "openai/gpt-oss-120b",
            "openai/gpt-oss-20b",
            "CASE-26",
            "Template credit",
            "33/33",
            "29/33",
        ]
        for token in required_tokens:
            self.assertIn(token, html_text, f"Missing required site token: {token}")

    def test_build_site_assets_raises_when_live_svg_is_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            pdf_src = tmp_path / "source.pdf"
            pdf_src.write_bytes(b"%PDF-1.4\n%%EOF\n")
            missing_svg = tmp_path / "does-not-exist.svg"

            with self.assertRaises(FileNotFoundError):
                build_site_assets(
                    tmp_path / "site",
                    report_pdf=pdf_src,
                    live_svg=missing_svg,
                )

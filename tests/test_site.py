"""Tests for Epic 4 Task 5 static project submission site and asset builder."""
from __future__ import annotations

import tempfile
import unittest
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
        for rel in ("index.html", "README.md", "assets/report.pdf",
                    "static/css/bulma.min.css", "static/css/index.css"):
            self.assertTrue((SITE / rel).exists(), f"Missing site artifact: {rel}")
        self.assertEqual([], validate_site_links(SITE))
        pdf_path = SITE / "assets" / "report.pdf"
        self.assertTrue(pdf_path.read_bytes().startswith(b"%PDF-"))
        # The page shows measured results only, never a chart of the offline oracle.
        self.assertFalse((SITE / "assets" / "comparison-offline.svg").exists())

    def test_index_html_has_what_the_brief_requires(self) -> None:
        html_text = (SITE / "index.html").read_text(encoding="utf-8")
        for token in (
            'id="video"',                       # embedded demo video
            'id="demo"',                        # link to the live demo
            "first load can take",              # cold-start note
            "https://github.com/meitavabu/Invoice-Agent",
            "assets/report.pdf",
            'id="results"',                     # model comparison with Wilson intervals
            "Wilson",
            "https://github.com/nerfies/nerfies.github.io",  # template credit (CC BY-SA)
            "creativecommons.org/licenses/by-sa/4.0",
        ):
            self.assertIn(token, html_text, f"Missing required site token: {token}")
        # Nothing from the superseded Groq run may appear on the page.
        for stale in ("openai/gpt-oss-120b", "Groq", "33/33"):
            self.assertNotIn(stale, html_text)
        # Both evaluated Cloudflare Workers AI models must be listed.
        for model_id in ("@cf/google/gemma-4-26b-a4b-it", "@cf/openai/gpt-oss-20b"):
            self.assertIn(model_id, html_text)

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

    def test_build_site_assets_end_to_end_and_broken_link_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            site_dir = tmp_path / "site"
            site_dir.mkdir()
            pdf_src = ROOT / "report.pdf"
            live_svg = tmp_path / "live.svg"
            live_svg.write_text('<svg xmlns="http://www.w3.org/2000/svg"></svg>', encoding="utf-8")

            (site_dir / "index.html").write_text(
                '<html><body>'
                '<a href="assets/report.pdf">Report</a>'
                '<img src="assets/comparison.svg">'
                '<a href="https://example.com/demo">External</a>'
                '</body></html>',
                encoding="utf-8",
            )

            written = build_site_assets(site_dir, report_pdf=pdf_src, live_svg=live_svg)
            self.assertEqual(
                {"report_pdf", "comparison_live_svg"},
                set(written),
            )
            self.assertEqual(pdf_src.read_bytes(), written["report_pdf"].read_bytes())
            self.assertFalse((site_dir / "assets" / "comparison-offline.svg").exists())
            self.assertEqual([], validate_site_links(site_dir))

            (site_dir / "index.html").write_text(
                '<html><head><link rel="stylesheet" href="missing.css?v=1"></head>'
                '<body><img src="assets/missing.png#hero">'
                '<a href="https://example.com/ok">External</a></body></html>',
                encoding="utf-8",
            )
            self.assertEqual(
                ["assets/missing.png", "missing.css"],
                validate_site_links(site_dir),
            )
            with self.assertRaises(FileNotFoundError):
                build_site_assets(site_dir, report_pdf=pdf_src)

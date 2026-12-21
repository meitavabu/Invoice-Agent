"""Build static project submission site assets and validate local site links.

Usage:
``uv run python -m evaluation.build_site [--site-dir site] [--live-svg <path>]``
"""
from __future__ import annotations

import argparse
import shutil
from collections.abc import Sequence
from html.parser import HTMLParser
from pathlib import Path

from evaluation.checkers import load_cases
from evaluation.runner import FixtureApp, get_git_revision, run_suite
from evaluation.summarize import compare_models, render_svg_chart

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SITE_DIR = REPO_ROOT / "site"
DEFAULT_REPORT_PDF = REPO_ROOT / "report.pdf"
_EXTERNAL_PREFIXES = ("http://", "https://", "mailto:", "tel:", "data:", "#")


class _SiteLinkParser(HTMLParser):
    """Collect href and src attributes from an HTML file."""

    def __init__(self) -> None:
        super().__init__()
        self.refs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        for name, value in attrs:
            if name in ("href", "src") and value:
                self.refs.append(value)


def validate_site_links(site_dir: Path = DEFAULT_SITE_DIR) -> list[str]:
    """Return a sorted list of missing local href/src targets referenced by site/index.html."""
    index_path = site_dir / "index.html"
    if not index_path.exists():
        return ["index.html"]
    parser = _SiteLinkParser()
    parser.feed(index_path.read_text(encoding="utf-8"))

    missing: set[str] = set()
    for ref in parser.refs:
        if ref.startswith(_EXTERNAL_PREFIXES):
            continue
        clean = ref.split("#", 1)[0].split("?", 1)[0].strip()
        if not clean:
            continue
        if not (site_dir / clean).exists():
            missing.add(clean)
    return sorted(missing)


def build_site_assets(
    site_dir: Path = DEFAULT_SITE_DIR,
    *,
    report_pdf: Path = DEFAULT_REPORT_PDF,
    live_svg: Path | None = None,
) -> dict[str, Path]:
    """Copy report.pdf and render the offline comparison SVG into site/assets/."""
    assets_dir = site_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    if not report_pdf.exists():
        raise FileNotFoundError(f"Missing report PDF at {report_pdf}")
    dest_pdf = assets_dir / "report.pdf"
    shutil.copyfile(report_pdf, dest_pdf)
    written["report_pdf"] = dest_pdf

    cases = load_cases()
    rev = get_git_revision()
    runs_a = run_suite(
        cases,
        lambda: FixtureApp(mode="passing"),
        model_id="demo-model-a",
        revision=rev,
    )
    runs_b = run_suite(
        cases,
        lambda: FixtureApp(mode="omit_second_gap"),
        model_id="demo-model-b",
        revision=rev,
    )
    report = compare_models(
        cases,
        {"demo-model-a": runs_a, "demo-model-b": runs_b},
        label="offline-fixture-baseline",
    )
    dest_offline_svg = assets_dir / "comparison-offline.svg"
    dest_offline_svg.write_text(render_svg_chart(report), encoding="utf-8")
    written["comparison_offline_svg"] = dest_offline_svg

    if live_svg is not None:
        if not live_svg.exists():
            raise FileNotFoundError(f"Missing live comparison SVG at {live_svg}")
        dest_live_svg = assets_dir / "comparison.svg"
        shutil.copyfile(live_svg, dest_live_svg)
        written["comparison_live_svg"] = dest_live_svg

    if (site_dir / "index.html").exists():
        missing = validate_site_links(site_dir)
        if missing:
            raise FileNotFoundError(
                f"Broken local link(s) in {site_dir / 'index.html'}: {', '.join(missing)}"
            )

    return written


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point to regenerate static submission site assets and verify links."""
    parser = argparse.ArgumentParser(description="Build site assets and verify local links.")
    parser.add_argument("--site-dir", type=Path, default=DEFAULT_SITE_DIR, help="Site directory.")
    parser.add_argument("--report-pdf", type=Path, default=DEFAULT_REPORT_PDF, help="Source PDF path.")
    parser.add_argument("--live-svg", type=Path, default=None, help="Optional live comparison.svg path.")
    args = parser.parse_args(argv)

    written = build_site_assets(
        args.site_dir,
        report_pdf=args.report_pdf,
        live_svg=args.live_svg,
    )
    print(f"Built site assets in {args.site_dir}: {', '.join(sorted(written))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

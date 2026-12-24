"""Build a 2-3 page print-ready report.pdf from docs/report.md using stdlib + headless browser.

Usage:
``uv run python -m evaluation.build_report [--input docs/report.md] [--output report.pdf]``
"""
from __future__ import annotations

import argparse
import html
import re
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPORT_MD = REPO_ROOT / "docs" / "report.md"
DEFAULT_REPORT_PDF = REPO_ROOT / "report.pdf"

_CODE_SPAN_RE = re.compile(r"`([^`]+)`")
_BOLD_RE = re.compile(r"\*\*([^*]+)\*\*")
_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
_ORDERED_RE = re.compile(r"^(\d+)\.\s+(.*)$")
_PDF_PAGE_RE = re.compile(rb"/Type\s*/Page(?!s\b)")

_PRINT_CSS = """
@page {
  size: A4;
  margin: 11mm 13mm;
}
body {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Arial, sans-serif;
  font-size: 8.8pt;
  line-height: 1.33;
  color: #1f2328;
  margin: 0;
  padding: 0;
}
h1 {
  font-size: 15pt;
  margin: 0 0 8px 0;
  padding-bottom: 4px;
  border-bottom: 2px solid #1f6feb;
  color: #0d1117;
}
h2 {
  font-size: 11.2pt;
  margin: 11px 0 4px 0;
  color: #1f6feb;
  page-break-after: avoid;
}
h3 {
  font-size: 9.8pt;
  margin: 8px 0 3px 0;
  page-break-after: avoid;
}
p {
  margin: 4px 0 6px 0;
}
ul, ol {
  margin: 3px 0 6px 0;
  padding-left: 18px;
}
li {
  margin-bottom: 3px;
}
code {
  font-family: Consolas, "Courier New", monospace;
  font-size: 8.2pt;
  background: #f6f8fa;
  padding: 1px 3px;
  border-radius: 3px;
}
pre {
  font-family: Consolas, "Courier New", monospace;
  font-size: 7.8pt;
  line-height: 1.28;
  background: #f6f8fa;
  border: 1px solid #d0d7de;
  border-radius: 4px;
  padding: 6px 8px;
  margin: 5px 0 7px 0;
  white-space: pre;
  page-break-inside: avoid;
}
pre code {
  background: transparent;
  padding: 0;
}
table {
  width: 100%;
  border-collapse: collapse;
  margin: 5px 0 8px 0;
  font-size: 8.2pt;
  page-break-inside: avoid;
}
th, td {
  border: 1px solid #d0d7de;
  padding: 4px 6px;
  text-align: left;
  vertical-align: top;
}
th {
  background: #f6f8fa;
  font-weight: 600;
}
a {
  color: #0969da;
  text-decoration: none;
}
"""


def _render_inline(text: str) -> str:
    tokens: list[str] = []

    def _stash_code(match: re.Match[str]) -> str:
        idx = len(tokens)
        tokens.append(f"<code>{html.escape(match.group(1))}</code>")
        return f"\x00TOKEN{idx}\x00"

    def _stash_link(match: re.Match[str]) -> str:
        idx = len(tokens)
        label = html.escape(match.group(1))
        url = html.escape(match.group(2), quote=True)
        tokens.append(f'<a href="{url}">{label}</a>')
        return f"\x00TOKEN{idx}\x00"

    protected = _CODE_SPAN_RE.sub(_stash_code, text)
    protected = _LINK_RE.sub(_stash_link, protected)
    escaped = html.escape(protected)
    escaped = _BOLD_RE.sub(r"<strong>\1</strong>", escaped)
    for idx in range(len(tokens) - 1, -1, -1):
        escaped = escaped.replace(f"\x00TOKEN{idx}\x00", tokens[idx])
    return escaped


def _split_table_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [cell.strip() for cell in stripped.split("|")]


def _is_table_separator(line: str) -> bool:
    cells = _split_table_row(line)
    return bool(cells) and all(re.fullmatch(r":?-{3,}:?", c) for c in cells)


def markdown_to_html(md_text: str, title: str = "Invoice Agent Technical Report") -> str:
    """Convert Markdown prose, lists, tables, and fenced code blocks into standalone HTML."""
    lines = md_text.splitlines()
    out: list[str] = []
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        if stripped.startswith("```"):
            code_lines: list[str] = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(html.escape(lines[i]))
                i += 1
            i += 1
            out.append("<pre><code>" + "\n".join(code_lines) + "</code></pre>")
            continue

        if stripped.startswith("#"):
            level = len(stripped) - len(stripped.lstrip("#"))
            level = min(max(level, 1), 6)
            heading_text = stripped[level:].strip()
            out.append(f"<h{level}>{_render_inline(heading_text)}</h{level}>")
            i += 1
            continue

        if (
            stripped.startswith("|")
            and i + 1 < n
            and lines[i + 1].strip().startswith("|")
            and _is_table_separator(lines[i + 1])
        ):
            headers = _split_table_row(line)
            i += 2
            rows: list[list[str]] = []
            while i < n and lines[i].strip().startswith("|"):
                rows.append(_split_table_row(lines[i]))
                i += 1
            out.append("<table><thead><tr>")
            out.extend(f"<th>{_render_inline(h)}</th>" for h in headers)
            out.append("</tr></thead><tbody>")
            for row in rows:
                out.append("<tr>")
                out.extend(f"<td>{_render_inline(cell)}</td>" for cell in row)
                out.append("</tr>")
            out.append("</tbody></table>")
            continue

        if stripped.startswith("- ") or stripped.startswith("* "):
            out.append("<ul>")
            while i < n and (lines[i].strip().startswith("- ") or lines[i].strip().startswith("* ")):
                item = lines[i].strip()[2:].strip()
                out.append(f"<li>{_render_inline(item)}</li>")
                i += 1
            out.append("</ul>")
            continue

        if _ORDERED_RE.match(stripped):
            out.append("<ol>")
            while i < n:
                match = _ORDERED_RE.match(lines[i].strip())
                if not match:
                    break
                out.append(f"<li>{_render_inline(match.group(2).strip())}</li>")
                i += 1
            out.append("</ol>")
            continue

        para_lines: list[str] = []
        while i < n:
            cur = lines[i].strip()
            if (
                not cur
                or cur.startswith("#")
                or cur.startswith("```")
                or cur.startswith("- ")
                or cur.startswith("* ")
                or _ORDERED_RE.match(cur)
                or (cur.startswith("|") and i + 1 < n and _is_table_separator(lines[i + 1]))
            ):
                break
            para_lines.append(cur)
            i += 1
        out.append(f"<p>{_render_inline(' '.join(para_lines))}</p>")

    body = "\n".join(out)
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n<head>\n<meta charset="utf-8" />\n'
        f"<title>{html.escape(title)}</title>\n"
        f"<style>{_PRINT_CSS}</style>\n</head>\n<body>\n{body}\n</body>\n</html>\n"
    )


def count_pdf_pages(pdf_path: Path) -> int:
    """Count page objects in a PDF file."""
    data = pdf_path.read_bytes()
    return len(_PDF_PAGE_RE.findall(data))


def find_headless_browser() -> Path:
    """Locate a Chromium-based browser executable for headless PDF printing."""
    candidates = [
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
        Path("/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    for name in ("msedge", "chrome", "chromium", "google-chrome", "chromium-browser"):
        found = shutil.which(name)
        if found:
            return Path(found)
    raise RuntimeError("No Chromium/Edge executable found for headless PDF generation.")


def build_report_pdf(
    md_path: Path = DEFAULT_REPORT_MD,
    pdf_path: Path = DEFAULT_REPORT_PDF,
) -> tuple[Path, int]:
    """Render md_path to pdf_path via headless Chromium/Edge and return (path, page_count)."""
    md_text = md_path.read_text(encoding="utf-8")
    html_doc = markdown_to_html(md_text)
    browser = find_headless_browser()
    pdf_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_root = Path(tmp_dir)
        html_file = tmp_root / "report.html"
        profile_dir = tmp_root / "profile"
        profile_dir.mkdir()
        html_file.write_text(html_doc, encoding="utf-8")

        completed = subprocess.run(
            [
                str(browser),
                "--headless=new",
                "--disable-gpu",
                "--no-pdf-header-footer",
                f"--user-data-dir={profile_dir}",
                f"--print-to-pdf={pdf_path.resolve()}",
                html_file.resolve().as_uri(),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode != 0 or not pdf_path.exists():
            raise RuntimeError(
                f"Headless PDF print failed (rc={completed.returncode}): {completed.stderr.strip()}"
            )

    if not pdf_path.read_bytes().startswith(b"%PDF-"):
        raise RuntimeError(f"Generated file {pdf_path} is not a valid PDF.")
    return pdf_path, count_pdf_pages(pdf_path)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point to regenerate report.pdf from docs/report.md."""
    parser = argparse.ArgumentParser(description="Build report.pdf from Markdown.")
    parser.add_argument("--input", type=Path, default=DEFAULT_REPORT_MD, help="Input Markdown file.")
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT_PDF, help="Output PDF path.")
    args = parser.parse_args(argv)

    out_path, pages = build_report_pdf(args.input, args.output)
    print(f"Generated {out_path} ({pages} pages).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Build a 2-3 page print-ready report.pdf from docs/report.md using stdlib + headless browser.

Usage:
``uv run python -m evaluation.build_report [--input docs/report.md] [--output report.pdf]``
``uv run python -m evaluation.build_report --lang he --input docs/report_he.md --output report_he.pdf``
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
DEFAULT_REPORT_HE_MD = REPO_ROOT / "docs" / "report_he.md"
DEFAULT_REPORT_HE_PDF = REPO_ROOT / "report_he.pdf"

_RTL_LANGS = frozenset({"he"})
_HEBREW_RE = re.compile(r"[\u0590-\u05FF]")
_STRONG_RE = re.compile(r"[A-Za-z\u0590-\u05FF]")
_HEBREW_QUOTE_RE = re.compile(r'"([^"\n]*[\u0590-\u05FF][^"\n]*)"')

_CODE_SPAN_RE = re.compile(r"`([^`]+)`")
_BOLD_RE = re.compile(r"\*\*([^*]+)\*\*")
_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
_ORDERED_RE = re.compile(r"^(\d+)\.\s+(.*)$")
_PDF_PAGE_RE = re.compile(rb"/Type\s*/Page(?!s\b)")

_PRINT_CSS = """
@page {
  size: A4;
  margin: 9.5mm 12mm;
}
body {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Arial, sans-serif;
  font-size: 8.5pt;
  line-height: 1.29;
  color: #1f2328;
  margin: 0;
  padding: 0;
}
h1 {
  font-size: 14.5pt;
  margin: 0 0 6px 0;
  padding-bottom: 4px;
  border-bottom: 2px solid #1f6feb;
  color: #0d1117;
}
h2 {
  font-size: 10.8pt;
  margin: 8px 0 3px 0;
  color: #1f6feb;
  page-break-after: avoid;
}
h3 {
  font-size: 9.8pt;
  margin: 8px 0 3px 0;
  page-break-after: avoid;
}
p {
  margin: 3px 0 4.5px 0;
}
ul, ol {
  margin: 2px 0 4.5px 0;
  padding-left: 18px;
}
li {
  margin-bottom: 2px;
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
  margin: 4px 0 6px 0;
  font-size: 8pt;
  page-break-inside: avoid;
}
th, td {
  border: 1px solid #d0d7de;
  padding: 3px 5px;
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
code, bdi {
  unicode-bidi: isolate;
}
pre {
  direction: ltr;
  text-align: left;
}
.flow {
  display: flex;
  flex-direction: column;
  gap: 3px;
  margin: 4px 0 5px 0;
  font-size: 7.5pt;
  page-break-inside: avoid;
}
.flow-row {
  display: flex;
  align-items: center;
  gap: 4px;
}
.flow .box {
  white-space: nowrap;
  border: 1px solid #d0d7de;
  border-radius: 4px;
  background: #f6f8fa;
  padding: 2px 5px;
}
.flow .box.model {
  border-color: #1f6feb;
}
.flow .box.data {
  background: #fff8c5;
}
.flow .arrow {
  color: #57606a;
  white-space: nowrap;
}
.flow .note {
  color: #57606a;
  font-size: 7.3pt;
}
html[dir="rtl"] body {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Arial, "Noto Sans Hebrew", sans-serif;
  font-size: 8.6pt;
}
html[dir="rtl"] ul,
html[dir="rtl"] ol {
  padding-left: 0;
  padding-right: 18px;
}
html[dir="rtl"] th,
html[dir="rtl"] td {
  text-align: right;
}
"""


def text_direction(text: str) -> str:
    """Return 'rtl' when the first strong (Latin or Hebrew) letter of text is Hebrew, else 'ltr'."""
    match = _STRONG_RE.search(text)
    return "rtl" if match and _HEBREW_RE.match(match.group(0)) else "ltr"


def _render_inline(text: str, rtl: bool = False) -> str:
    tokens: list[str] = []

    def _stash_code(match: re.Match[str]) -> str:
        idx = len(tokens)
        content = match.group(1)
        span_dir = text_direction(content)
        doc_dir = "rtl" if rtl else "ltr"
        # Isolate each span with its own direction so Hebrew quotes stay in order inside
        # English prose and identifiers stay intact inside Hebrew prose.
        dir_attr = f' dir="{span_dir}"' if span_dir != doc_dir else ""
        tokens.append(f"<code{dir_attr}>{html.escape(content)}</code>")
        return f"\x00TOKEN{idx}\x00"

    def _stash_hebrew_quote(match: re.Match[str]) -> str:
        idx = len(tokens)
        tokens.append(f'"<bdi dir="rtl">{html.escape(match.group(1))}</bdi>"')
        return f"\x00TOKEN{idx}\x00"

    def _stash_link(match: re.Match[str]) -> str:
        idx = len(tokens)
        label = html.escape(match.group(1))
        url = html.escape(match.group(2), quote=True)
        tokens.append(f'<a href="{url}">{label}</a>')
        return f"\x00TOKEN{idx}\x00"

    protected = _CODE_SPAN_RE.sub(_stash_code, text)
    protected = _LINK_RE.sub(_stash_link, protected)
    if not rtl:
        # Hebrew quoted inside English prose: isolate it so its words keep their order.
        protected = _HEBREW_QUOTE_RE.sub(_stash_hebrew_quote, protected)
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


def _cell_attrs(cell: str, rtl: bool) -> str:
    # In a right-to-left table, a cell without Hebrew (numbers, model IDs) reads left to right.
    return ' dir="ltr"' if rtl and not _HEBREW_RE.search(cell) else ""


def markdown_to_html(
    md_text: str,
    title: str = "Invoice Agent Technical Report",
    lang: str = "en",
) -> str:
    """Convert Markdown prose, lists, tables, and fenced code blocks into standalone HTML.

    A fenced block tagged ``html`` is copied verbatim (used for the architecture diagram).
    ``lang="he"`` sets a right-to-left document.
    """
    rtl = lang in _RTL_LANGS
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
            raw_html = stripped[3:].strip() == "html"
            code_lines: list[str] = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i] if raw_html else html.escape(lines[i]))
                i += 1
            i += 1
            if raw_html:
                out.append("\n".join(code_lines))
            else:
                out.append("<pre><code>" + "\n".join(code_lines) + "</code></pre>")
            continue

        if stripped.startswith("#"):
            level = len(stripped) - len(stripped.lstrip("#"))
            level = min(max(level, 1), 6)
            heading_text = stripped[level:].strip()
            out.append(f"<h{level}>{_render_inline(heading_text, rtl)}</h{level}>")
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
            out.extend(f"<th{_cell_attrs(h, rtl)}>{_render_inline(h, rtl)}</th>" for h in headers)
            out.append("</tr></thead><tbody>")
            for row in rows:
                out.append("<tr>")
                out.extend(f"<td{_cell_attrs(cell, rtl)}>{_render_inline(cell, rtl)}</td>" for cell in row)
                out.append("</tr>")
            out.append("</tbody></table>")
            continue

        if stripped.startswith("- ") or stripped.startswith("* "):
            out.append("<ul>")
            while i < n and (lines[i].strip().startswith("- ") or lines[i].strip().startswith("* ")):
                item = lines[i].strip()[2:].strip()
                out.append(f"<li>{_render_inline(item, rtl)}</li>")
                i += 1
            out.append("</ul>")
            continue

        if _ORDERED_RE.match(stripped):
            out.append("<ol>")
            while i < n:
                match = _ORDERED_RE.match(lines[i].strip())
                if not match:
                    break
                out.append(f"<li>{_render_inline(match.group(2).strip(), rtl)}</li>")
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
        out.append(f"<p>{_render_inline(' '.join(para_lines), rtl)}</p>")

    body = "\n".join(out)
    direction = "rtl" if rtl else "ltr"
    return (
        "<!DOCTYPE html>\n"
        f'<html lang="{html.escape(lang)}" dir="{direction}">\n<head>\n<meta charset="utf-8" />\n'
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
    lang: str = "en",
) -> tuple[Path, int]:
    """Render md_path to pdf_path via headless Chromium/Edge and return (path, page_count)."""
    md_text = md_path.read_text(encoding="utf-8")
    title = "Invoice Agent — דוח פרויקט" if lang == "he" else "Invoice Agent Technical Report"
    html_doc = markdown_to_html(md_text, title=title, lang=lang)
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
    parser.add_argument("--lang", choices=("en", "he"), default="en", help="Report language.")
    parser.add_argument("--input", type=Path, default=None, help="Input Markdown file.")
    parser.add_argument("--output", type=Path, default=None, help="Output PDF path.")
    args = parser.parse_args(argv)

    hebrew = args.lang == "he"
    md_path = args.input or (DEFAULT_REPORT_HE_MD if hebrew else DEFAULT_REPORT_MD)
    pdf_path = args.output or (DEFAULT_REPORT_HE_PDF if hebrew else DEFAULT_REPORT_PDF)
    out_path, pages = build_report_pdf(md_path, pdf_path, lang=args.lang)
    print(f"Generated {out_path} ({pages} pages).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

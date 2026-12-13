"""Convert project Markdown guides to styled A4 PDFs via headless Edge/Chrome."""

from __future__ import annotations

import argparse
import html
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import markdown

DEFAULT_BROWSER_CANDIDATES = (
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
)

DEFAULT_TARGETS = (
    ("docs/TEKNIK_MIMARI_VE_ML_REHBERI.md", "docs/pdf/TEKNIK_MIMARI_VE_ML_REHBERI.pdf"),
    ("docs/KAVRAM_REHBERI.md", "docs/pdf/KAVRAM_REHBERI.pdf"),
    ("docs/SOZLUK.md", "docs/pdf/SOZLUK.pdf"),
)

PRINT_CSS = """
@page {
  size: A4;
  margin: 18mm 16mm 18mm 16mm;
}

* {
  box-sizing: border-box;
}

html, body {
  margin: 0;
  padding: 0;
  font-family: "Segoe UI", "Inter", "Helvetica Neue", Arial, sans-serif;
  font-size: 10.2pt;
  line-height: 1.62;
  color: #1e293b;
  background: #ffffff;
  -webkit-print-color-adjust: exact;
  print-color-adjust: exact;
}

.doc-shell {
  max-width: 100%;
}

h1, h2, h3, h4 {
  color: #0f172a;
  font-weight: 700;
  line-height: 1.28;
  break-after: avoid;
  page-break-after: avoid;
}

h1 {
  font-size: 20pt;
  margin: 0 0 12pt 0;
  padding-bottom: 8pt;
  border-bottom: 2.5pt solid #1d4ed8;
  letter-spacing: -0.01em;
}

h2 {
  font-size: 14pt;
  margin: 20pt 0 8pt 0;
  padding: 4pt 0 4pt 9pt;
  border-left: 3.5pt solid #2563eb;
  background: #f8fafc;
}

h3 {
  font-size: 11.5pt;
  margin: 14pt 0 6pt 0;
  color: #1e3a8a;
}

h4 {
  font-size: 10.5pt;
  margin: 11pt 0 4pt 0;
  color: #334155;
}

p {
  margin: 0 0 8pt 0;
  orphans: 3;
  widows: 3;
}

ul, ol {
  margin: 4pt 0 10pt 0;
  padding-left: 18pt;
}

li {
  margin: 3pt 0;
}

hr {
  border: none;
  border-top: 1pt solid #cbd5e1;
  margin: 14pt 0;
}

a {
  color: #1d4ed8;
  text-decoration: none;
}

strong {
  color: #0f172a;
}

code {
  font-family: "Cascadia Code", "Consolas", "Courier New", monospace;
  font-size: 8.8pt;
  background: #f1f5f9;
  color: #0f172a;
  padding: 1pt 3.5pt;
  border-radius: 3pt;
  border: 0.5pt solid #e2e8f0;
}

pre {
  font-family: "Cascadia Code", "Consolas", "Courier New", monospace;
  font-size: 8.5pt;
  line-height: 1.48;
  background: #0f172a;
  color: #f8fafc;
  padding: 10pt 12pt;
  border-radius: 5pt;
  margin: 8pt 0 12pt 0;
  white-space: pre-wrap;
  word-break: break-word;
  break-inside: avoid;
  page-break-inside: avoid;
}

pre code {
  background: transparent;
  color: inherit;
  padding: 0;
  border: none;
  font-size: inherit;
}

blockquote {
  margin: 10pt 0;
  padding: 8pt 12pt;
  border-left: 3.5pt solid #3b82f6;
  background: #eff6ff;
  color: #1e293b;
  border-radius: 0 4pt 4pt 0;
  break-inside: avoid;
  page-break-inside: avoid;
}

blockquote p:last-child {
  margin-bottom: 0;
}

.callout-important {
  border-left-color: #d97706;
  background: #fffbeb;
}

.callout-title {
  display: block;
  font-weight: 700;
  color: #b45309;
  margin-bottom: 3pt;
  font-size: 9.5pt;
  text-transform: uppercase;
  letter-spacing: 0.03em;
}

table {
  width: 100%;
  border-collapse: collapse;
  margin: 10pt 0 14pt 0;
  font-size: 9pt;
  break-inside: avoid;
  page-break-inside: avoid;
}

thead {
  display: table-header-group;
}

tr {
  break-inside: avoid;
  page-break-inside: avoid;
}

th, td {
  border: 0.75pt solid #cbd5e1;
  padding: 6pt 8pt;
  text-align: left;
  vertical-align: top;
}

th {
  background: #f1f5f9;
  color: #0f172a;
  font-weight: 700;
}

tbody tr:nth-child(even) td {
  background: #f8fafc;
}

.math-block {
  margin: 10pt 0;
  padding: 8pt 12pt;
  background: #f8fafc;
  border: 0.75pt solid #e2e8f0;
  border-radius: 4pt;
  text-align: center;
  font-family: "Cambria Math", "Georgia", "Times New Roman", serif;
  font-size: 10.8pt;
  color: #0f172a;
  break-inside: avoid;
  page-break-inside: avoid;
}

.math-inline {
  font-family: "Cambria Math", "Georgia", "Times New Roman", serif;
  font-size: 10.3pt;
  color: #0f172a;
  white-space: nowrap;
}

.math-frac {
  display: inline-flex;
  flex-direction: column;
  align-items: center;
  vertical-align: middle;
  margin: 0 2pt;
  font-size: 0.9em;
  line-height: 1.15;
}

.math-frac > .math-num {
  padding: 0 3pt 1pt 3pt;
  border-bottom: 0.75pt solid #0f172a;
}

.math-frac > .math-den {
  padding: 1pt 3pt 0 3pt;
}
"""

_LATEX_SYMBOLS = {
    r"\alpha": "α",
    r"\beta": "β",
    r"\tau": "τ",
    r"\sigma": "σ",
    r"\mu": "μ",
    r"\sum": "∑",
    r"\times": "×",
    r"\cdot": "·",
    r"\pm": "±",
    r"\le": "≤",
    r"\ge": "≥",
    r"\approx": "≈",
    r"\neq": "≠",
    r"\in": "∈",
    r"\rightarrow": "→",
    r"\to": "→",
    r"\top": "ᵀ",
    r"\mathcal{L}": "ℒ",
    r"\mathbb{R}": "ℝ",
    r"\max": "max",
    r"\cos": "cos",
    r"\big(": "(",
    r"\big)": ")",
    r"\|": "‖",
    r"\{": "{",
    r"\}": "}",
    r"\qquad": "\u00a0\u00a0\u00a0\u00a0",
    r"\quad": "\u00a0\u00a0",
    r"\;": "\u00a0",
    r"\,": "\u2009",
}


def _extract_braced(text: str, start: int) -> tuple[str, int]:
    """Return content inside {...} starting at start (index of '{') and end index."""
    if start >= len(text) or text[start] != "{":
        return "", start
    depth = 0
    for idx in range(start, len(text)):
        if text[idx] == "{":
            depth += 1
        elif text[idx] == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1 : idx], idx + 1
    return text[start + 1 :], len(text)


def _format_latex_to_html(expr: str) -> str:
    """Convert common inline/display LaTeX expressions into clean HTML without external JS."""
    work = expr.strip()
    work = work.replace(r"\_", "@@UNDERSCORE@@")

    # Handle \hat{x}, \bar{...}, \mathbf{...}, \text{...} before escaping
    work = re.sub(r"\\hat\{([^{}]+)\}", lambda m: f"{m.group(1)}\u0302", work)
    work = re.sub(
        r"\\bar\{\\mathbf\{([^{}]+)\}\}",
        lambda m: f"<b>{m.group(1)}\u0304</b>",
        work,
    )
    work = re.sub(r"\\bar\{([^{}]+)\}", lambda m: f"{m.group(1)}\u0304", work)
    work = re.sub(r"\\mathbf\{([^{}]+)\}", lambda m: f"<b>{m.group(1)}</b>", work)
    work = re.sub(r"\\text\{([^{}]+)\}", lambda m: m.group(1), work)

    # Convert \frac{num}{den} iteratively (handles nested braces cleanly)
    while r"\frac{" in work:
        pos = work.find(r"\frac{")
        num, after_num = _extract_braced(work, pos + len(r"\frac"))
        if after_num < len(work) and work[after_num] == "{":
            den, after_den = _extract_braced(work, after_num)
            num_html = _format_latex_to_html(num)
            den_html = _format_latex_to_html(den)
            frag = (
                f'<span class="math-frac">'
                f'<span class="math-num">{num_html}</span>'
                f'<span class="math-den">{den_html}</span>'
                f"</span>"
            )
            work = work[:pos] + frag + work[after_den:]
        else:
            break

    # Protect already-generated HTML tags temporarily
    tag_tokens: list[str] = []

    def _save_tag(match: re.Match[str]) -> str:
        tag_tokens.append(match.group(0))
        return f"@@HTMLTAG{len(tag_tokens) - 1}@@"

    work = re.sub(r"<[^>]+>", _save_tag, work)
    work = html.escape(work, quote=False)

    for latex_tok, unicode_val in sorted(_LATEX_SYMBOLS.items(), key=lambda item: -len(item[0])):
        work = work.replace(latex_tok, unicode_val)

    # Restore HTML tags
    for idx, tag in enumerate(tag_tokens):
        work = work.replace(f"@@HTMLTAG{idx}@@", tag)

    # Subscripts and superscripts (braced then single-char)
    work = re.sub(r"_\{([^{}]+)\}", r"<sub>\1</sub>", work)
    work = re.sub(r"\^\{([^{}]+)\}", r"<sup>\1</sup>", work)
    work = re.sub(r"_([A-Za-z0-9])", r"<sub>\1</sub>", work)
    work = re.sub(r"\^([A-Za-z0-9ᵀ*])", r"<sup>\1</sup>", work)
    work = work.replace("@@UNDERSCORE@@", "_")

    return work


def _preprocess_markdown(md_text: str) -> tuple[str, dict[str, str]]:
    """Protect code spans/blocks and replace LaTeX math with placeholders."""
    placeholders: dict[str, str] = {}
    code_store: list[str] = []

    def _stash_code(match: re.Match[str]) -> str:
        code_store.append(match.group(0))
        return f"@@CODETOKEN{len(code_store) - 1}@@"

    # Protect fenced code blocks and inline code spans first
    protected = re.sub(r"```[\s\S]*?```", _stash_code, md_text)
    protected = re.sub(r"`[^`\n]+`", _stash_code, protected)

    def _add_placeholder(html_frag: str) -> str:
        key = f"XMATHPLACEHOLDER{len(placeholders)}X"
        placeholders[key] = html_frag
        return key

    # Block math $$...$$
    def _replace_block_math(match: re.Match[str]) -> str:
        rendered = _format_latex_to_html(match.group(1))
        return f"\n\n{_add_placeholder(f'<div class=\"math-block\">{rendered}</div>')}\n\n"

    protected = re.sub(r"\$\$([\s\S]+?)\$\$", _replace_block_math, protected)

    # Inline math $...$ (avoid matching prices like $100 followed by space/punctuation if unpaired)
    def _replace_inline_math(match: re.Match[str]) -> str:
        rendered = _format_latex_to_html(match.group(1))
        return _add_placeholder(f'<span class="math-inline">{rendered}</span>')

    protected = re.sub(r"(?<!\\)\$([^$\n]+?)(?<!\\)\$", _replace_inline_math, protected)

    # Restore code spans/blocks before Markdown parsing
    for idx, snippet in enumerate(code_store):
        protected = protected.replace(f"@@CODETOKEN{idx}@@", snippet)

    return protected, placeholders


def _postprocess_html(raw_html: str, placeholders: dict[str, str]) -> str:
    """Restore math placeholders and style GitHub-style alert blockquotes."""
    for key, val in placeholders.items():
        raw_html = raw_html.replace(f"<p>{key}</p>", val)
        raw_html = raw_html.replace(key, val)

    # Style GitHub alert blockquotes (> [!IMPORTANT] ...)
    raw_html = re.sub(
        r"<blockquote>\s*<p>\[!IMPORTANT\]\s*(?:<br\s*/?>)?\s*",
        '<blockquote class="callout-important"><span class="callout-title">Önemli Not</span><p>',
        raw_html,
    )
    return raw_html


def markdown_to_html(md_text: str, title: str) -> str:
    """Render Markdown text into a complete standalone UTF-8 HTML document."""
    prepared_md, placeholders = _preprocess_markdown(md_text)
    body_html = markdown.markdown(
        prepared_md,
        extensions=["tables", "fenced_code", "sane_lists", "toc"],
    )
    body_html = _postprocess_html(body_html, placeholders)
    escaped_title = html.escape(title)
    return (
        "<!DOCTYPE html>\n"
        '<html lang="tr">\n'
        "<head>\n"
        '  <meta charset="utf-8">\n'
        f"  <title>{escaped_title}</title>\n"
        f"  <style>{PRINT_CSS}</style>\n"
        "</head>\n"
        "<body>\n"
        f'  <main class="doc-shell">\n{body_html}\n  </main>\n'
        "</body>\n"
        "</html>\n"
    )


def find_browser(explicit_path: str | None = None) -> Path:
    """Locate a Chromium-based browser executable (Edge or Chrome)."""
    if explicit_path:
        candidate = Path(explicit_path)
        if candidate.is_file():
            return candidate
        raise FileNotFoundError(f"Browser executable not found: {candidate}")

    for candidate in DEFAULT_BROWSER_CANDIDATES:
        if candidate.is_file():
            return candidate

    for cmd in ("msedge", "chrome", "google-chrome", "chromium"):
        resolved = shutil.which(cmd)
        if resolved:
            return Path(resolved)

    raise FileNotFoundError(
        "Headless PDF generation requires Microsoft Edge or Google Chrome."
    )


def convert_md_to_pdf(
    md_path: Path,
    pdf_path: Path,
    browser_path: Path,
) -> None:
    """Convert a single Markdown file to PDF using headless Edge/Chrome."""
    md_text = md_path.read_text(encoding="utf-8")
    title = md_path.stem.replace("_", " ")
    html_content = markdown_to_html(md_text, title=title)

    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="md_to_pdf_") as tmp_dir:
        tmp_html = Path(tmp_dir) / f"{md_path.stem}.html"
        tmp_html.write_text(html_content, encoding="utf-8")

        cmd = [
            str(browser_path),
            "--headless",
            "--disable-gpu",
            "--no-pdf-header-footer",
            "--allow-file-access-from-files",
            f"--print-to-pdf={pdf_path.resolve()}",
            tmp_html.resolve().as_uri(),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            raise RuntimeError(
                f"Browser PDF export failed ({result.returncode}): {result.stderr.strip()}"
            )

    if not pdf_path.is_file() or pdf_path.stat().st_size == 0:
        raise RuntimeError(f"PDF output was not created or is empty: {pdf_path}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for Markdown-to-PDF conversion."""
    parser = argparse.ArgumentParser(
        description="Convert project Markdown docs into print-ready PDFs via Edge/Chrome."
    )
    parser.add_argument(
        "--input",
        type=Path,
        help="Input Markdown file path (if omitted, converts all default docs).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Output PDF file path (used together with --input).",
    )
    parser.add_argument(
        "--browser",
        type=str,
        default=None,
        help="Optional explicit path to msedge.exe or chrome.exe.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    browser = find_browser(args.browser)

    if args.input:
        out_path = args.output or (
            args.input.parent / "pdf" / f"{args.input.stem}.pdf"
        )
        pairs = [(args.input, out_path)]
    else:
        repo_root = Path(__file__).resolve().parent.parent
        pairs = [(repo_root / src, repo_root / dst) for src, dst in DEFAULT_TARGETS]

    for src_path, dst_path in pairs:
        if not src_path.is_file():
            print(f"[ERROR] Source file not found: {src_path}", file=sys.stderr)
            return 1
        convert_md_to_pdf(src_path, dst_path, browser)
        size_kb = dst_path.stat().st_size / 1024
        print(f"[OK] {src_path} -> {dst_path} ({size_kb:.1f} KB)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""
Convert all Ownership Markdown Guides to Publication-Quality PDFs using WeasyPrint.
Usage:
    /home/t-dorgam/ml-env/bin/python scripts/convert_ownership_docs_to_pdf.py
"""

import os
import glob
from pathlib import Path
import markdown
import weasyprint

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OWNERSHIP_DIR = PROJECT_ROOT / "docs" / "ownership"

CSS_STYLES = """
@page {
    size: A4;
    margin: 20mm 15mm 20mm 15mm;
    @bottom-right {
        content: counter(page) " / " counter(pages);
        font-size: 8pt;
        color: #6a737d;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }
}
body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    font-size: 9.5pt;
    line-height: 1.55;
    color: #24292e;
}
h1 {
    color: #1a56db;
    font-size: 20pt;
    border-bottom: 2px solid #eaecef;
    padding-bottom: 0.3em;
    margin-top: 0;
    page-break-after: avoid;
}
h2 {
    color: #1e429f;
    font-size: 14pt;
    border-bottom: 1px solid #eaecef;
    padding-bottom: 0.2em;
    margin-top: 1.2em;
    page-break-after: avoid;
}
h3 {
    color: #233876;
    font-size: 11.5pt;
    margin-top: 1em;
    page-break-after: avoid;
}
h4 {
    color: #1f2937;
    font-size: 10pt;
    margin-top: 0.8em;
    page-break-after: avoid;
}
p {
    margin: 0.6em 0;
}
table {
    border-collapse: collapse;
    width: 100%;
    margin: 1.2em 0;
    page-break-inside: avoid;
}
th, td {
    border: 1px solid #d1d5db;
    padding: 6px 8px;
    font-size: 8.5pt;
    text-align: left;
}
th {
    background-color: #f3f4f6;
    font-weight: 600;
    color: #111827;
}
tr:nth-child(even) {
    background-color: #f9fafb;
}
img {
    max-width: 95%;
    height: auto;
    display: block;
    margin: 0.8em auto;
    border-radius: 4px;
    page-break-inside: avoid;
}
blockquote {
    border-left: 4px solid #3b82f6;
    background-color: #eff6ff;
    padding: 8px 12px;
    margin: 0.8em 0;
    color: #1e40af;
    border-radius: 0 4px 4px 0;
    page-break-inside: avoid;
}
blockquote strong {
    color: #1e3a8a;
}
code {
    background-color: #f3f4f6;
    padding: 2px 4px;
    border-radius: 3px;
    font-family: SFMono-Regular, Consolas, "Liberation Mono", Menlo, monospace;
    font-size: 85%;
    color: #eb5757;
}
pre {
    background-color: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 4px;
    padding: 10px;
    overflow-x: auto;
    font-size: 8pt;
    line-height: 1.4;
    page-break-inside: avoid;
}
pre code {
    background-color: transparent;
    padding: 0;
    color: #334155;
    font-size: 8pt;
}
hr {
    border: 0;
    height: 1px;
    background: #e5e7eb;
    margin: 1.5em 0;
}
"""


def convert_all():
    md_files = sorted(glob.glob(str(OWNERSHIP_DIR / "*.md")))
    print(f"Converting {len(md_files)} Markdown files to PDF...")

    for fpath in md_files:
        pdf_path = fpath.replace(".md", ".pdf")
        with open(fpath, "r", encoding="utf-8") as f:
            text = f.read()

        html_body = markdown.markdown(text, extensions=["tables", "fenced_code"])
        html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>{os.path.basename(fpath)}</title>
<style>{CSS_STYLES}</style>
</head>
<body>
{html_body}
</body>
</html>"""

        weasyprint.HTML(string=html, base_url=str(OWNERSHIP_DIR)).write_pdf(pdf_path)
        size_kb = os.path.getsize(pdf_path) / 1024
        print(f"  ✓ {os.path.basename(pdf_path)} ({size_kb:,.1f} KB)")

    print("\n✅ All 14 documents converted to PDF successfully!")


if __name__ == "__main__":
    convert_all()

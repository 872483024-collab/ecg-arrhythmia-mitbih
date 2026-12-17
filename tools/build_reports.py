#!/usr/bin/env python3
"""Build the two final PDF deliverables from the generated, verified results.

Usage (from the repository root):
    python tools/build_reports.py

Requires: markdown, playwright (Python package), pypdf, and an installed Google
Chrome or Microsoft Edge.  The script renders HTML to PDF with headless Chrome
via Playwright, then merges an unnumbered cover with the numbered document.
"""

from __future__ import annotations

import html
import json
import os
import re
import sys
from pathlib import Path

import markdown
import numpy as np
import pandas as pd
from pypdf import PdfReader, PdfWriter
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ecg_arrhythmia.data import load_record  # noqa: E402
from ecg_arrhythmia.features import condition_ecg  # noqa: E402

META = json.loads((ROOT / "configs" / "report_metadata.json").read_text(encoding="utf-8"))
SUMMARY = json.loads((ROOT / "results" / "summary.json").read_text(encoding="utf-8"))
TEST = SUMMARY["test_metrics"]
DET = SUMMARY["detection_summary"]
CV = pd.read_csv(ROOT / "results" / "cv_results.csv")
BOOT = pd.read_csv(ROOT / "results" / "bootstrap_ci.csv").set_index("metric")
REF = pd.read_csv(ROOT / "results" / "record_summary.csv")
DIST = pd.read_csv(ROOT / "results" / "class_distribution.csv")
PERREC = pd.read_csv(ROOT / "results" / "test_per_record_metrics.csv")
BYCLASS = pd.read_csv(ROOT / "results" / "test_by_original_class.csv")
DET_BY_CLASS = pd.read_csv(ROOT / "results" / "detection_by_class.csv")
IMPORTANCE = pd.read_csv(ROOT / "results" / "feature_importance.csv")
RAW_VEB_DS2 = int(TEST["raw_ds2_veb_annotations"])
BUILD = ROOT / "build" / "reports"
REPORTS = ROOT / "reports"
FIG = ROOT / "results" / "figures"


def esc(text) -> str:
    return html.escape(str(text), quote=True)


def pct(x: float, digits: int = 2, multiply: bool = True) -> str:
    if pd.isna(x):
        return "—"
    return f"{100.0 * x:.{digits}f}%" if multiply else f"{x:.{digits}f}%"


def f4(x: float) -> str:
    return "—" if pd.isna(x) else f"{x:.4f}"


def ci_text(metric: str, digits: int = 3) -> str:
    row = BOOT.loc[metric]
    return f"{row['estimate']:.{digits}f} ({row['ci_low']:.{digits}f}–{row['ci_high']:.{digits}f})"


# ---------------------------------------------------------------------------
# HTML building blocks
# ---------------------------------------------------------------------------

REPORT_CSS = r"""
@page { size: A4; margin: 20mm 18mm 17mm 18mm; }
* { box-sizing: border-box; }
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body { margin: 0; font-family: Cambria, Georgia, "Times New Roman", serif; font-size: 10.35pt; line-height: 1.46; color: #1F2937; }
p { margin: 0 0 5.4pt 0; text-align: justify; hyphens: auto; }
strong { color: #12263A; }
em { color: inherit; }
a { color: #0F766E; text-decoration: none; }
h1, h2, h3, .sans { font-family: "Segoe UI", Calibri, Arial, sans-serif; }
h1 { font-size: 19.5pt; line-height: 1.18; color: #17324D; margin: 0 0 11pt 0; padding: 0 0 6pt 0; border-bottom: 1.8pt solid #0F766E; break-after: avoid; }
section.chapter > h1 { margin-top: 13pt; }
section.chapter.newpage > h1 { break-before: page; }
h2 { font-size: 12.6pt; line-height: 1.25; color: #0F5F5A; margin: 15pt 0 5.5pt 0; break-after: avoid; }
h3 { font-size: 10.8pt; line-height: 1.3; color: #17324D; margin: 11pt 0 3.5pt 0; break-after: avoid; }
ul, ol { margin: 3pt 0 7pt 0; padding-left: 17pt; }
li { margin: 0 0 3.2pt 0; text-align: justify; }
.kicker { font-family: "Segoe UI", Arial, sans-serif; font-size: 8.4pt; font-weight: 700; letter-spacing: 1.9pt; color: #0F766E; text-transform: uppercase; margin-bottom: 3pt; }
.abstract-page { padding-top: 6mm; }
.abstract-page h1 { border-bottom: none; margin-bottom: 4pt; padding-bottom: 0; font-size: 27pt; }
.abstract-page .subtitle { font-family: "Segoe UI", Arial, sans-serif; font-size: 12.2pt; line-height: 1.35; color: #475569; margin-bottom: 11pt; }
.abstract-text { font-size: 10.8pt; line-height: 1.52; }
.keywords { margin-top: 9pt; padding-top: 7pt; border-top: 0.6pt solid #CBD5E1; font-size: 9.3pt; color: #475569; }
.metric-strip { display: grid; grid-template-columns: repeat(4, 1fr); gap: 7pt; margin: 10pt 0 10pt 0; }
.metric-card { border-top: 2.4pt solid #0F766E; background: #F1F7F6; padding: 7pt 7pt 6pt 7pt; }
.metric-card .v { font-family: "Segoe UI", Arial, sans-serif; font-weight: 700; font-size: 20pt; color: #17324D; line-height: 1.15; }
.metric-card .l { font-family: "Segoe UI", Arial, sans-serif; font-size: 7.7pt; letter-spacing: 0.45pt; color: #475569; text-transform: uppercase; margin-top: 1pt; }
.callout { border-left: 3.5pt solid #0F766E; background: #F0F8F6; padding: 7pt 10pt 5pt 10pt; margin: 8pt 0 10pt 0; break-inside: avoid; font-size: 9.8pt; }
.callout.warm { border-left-color: #D97706; background: #FFF8EC; }
.callout .label { font-family: "Segoe UI", Arial, sans-serif; font-size: 7.5pt; font-weight: 700; color: #0F766E; letter-spacing: 1.2pt; text-transform: uppercase; margin-bottom: 2pt; }
.callout.warm .label { color: #B45309; }
.equation { font-family: Cambria, Georgia, serif; font-size: 10.6pt; text-align: center; margin: 7pt 0 8pt 0; padding: 5pt 0; background: #F8FAFC; border-top: 0.5pt solid #E2E8F0; border-bottom: 0.5pt solid #E2E8F0; break-inside: avoid; }
.equation .eqnum { float: right; color: #64748B; font-size: 9pt; padding-right: 8pt; }
figure { margin: 10pt 0 12pt 0; break-inside: avoid; }
figure img { display: block; width: 100%; height: auto; margin: 0 auto; }
figure.medium img { width: 86%; }
figure.narrow img { width: 72%; }
figure.tall img { width: 82%; }
figcaption { font-family: "Segoe UI", Calibri, Arial, sans-serif; font-size: 8.55pt; line-height: 1.34; color: #475569; margin-top: 4pt; text-align: left; }
figcaption b { color: #17324D; }
.table-block { margin: 10pt 0 12pt 0; break-inside: avoid; }
.table-block.allow-break { break-inside: auto; }
.caption { font-family: "Segoe UI", Calibri, Arial, sans-serif; font-size: 8.55pt; line-height: 1.33; color: #475569; margin: 0 0 4pt 0; text-align: left; }
.caption b { color: #17324D; }
table { width: 100%; border-collapse: collapse; font-family: "Segoe UI", Calibri, Arial, sans-serif; font-size: 8.35pt; line-height: 1.34; color: #1F2937; }
thead th { background: #17324D; color: white; font-weight: 600; text-align: left; padding: 4pt 5pt; vertical-align: bottom; }
tbody td { padding: 3.3pt 5pt; border-bottom: 0.45pt solid #DCE4EB; vertical-align: top; }
tbody tr:nth-child(even) td { background: #F6F8FA; }
tbody tr.selected td { background: #E6F3F0 !important; color: #0B4F4A; font-weight: 700; }
table.numeric td:not(:first-child), table.numeric th:not(:first-child) { text-align: right; }
table.center td, table.center th { text-align: center; }
.table-note { font-family: "Segoe UI", Calibri, Arial, sans-serif; font-size: 7.8pt; line-height: 1.35; color: #64748B; margin-top: 3.5pt; }
.two-col { column-count: 2; column-gap: 22pt; }
.keep { break-inside: avoid; }
.toc-page { }
.toc-title { font-family: "Segoe UI", Arial, sans-serif; font-size: 23pt; font-weight: 700; color: #17324D; border-bottom: 1.8pt solid #0F766E; padding-bottom: 6pt; margin: 0 0 10pt 0; }
.toc-row { display: flex; align-items: baseline; font-family: "Segoe UI", Calibri, Arial, sans-serif; color: #334155; margin: 0; line-height: 1.62; }
.toc-row.l1 { font-weight: 700; color: #17324D; margin-top: 4.2pt; font-size: 10.05pt; }
.toc-row.l2 { font-size: 9.15pt; padding-left: 15pt; line-height: 1.48; }
.toc-dots { flex: 1; border-bottom: 0.65pt dotted #94A3B8; margin: 0 5pt 2pt 5pt; min-width: 12pt; }
.toc-page-num { min-width: 16pt; text-align: right; font-variant-numeric: tabular-nums; }
.toc-note { margin-top: 12pt; font-family: "Segoe UI", Calibri, Arial, sans-serif; font-size: 8.2pt; color: #64748B; border-top: 0.5pt solid #CBD5E1; padding-top: 5pt; }
.page-break { break-after: page; }
.small { font-size: 8.7pt; color: #64748B; }
.muted { color: #64748B; }
.tag { display: inline-block; font-family: "Segoe UI", Arial, sans-serif; font-size: 7.6pt; font-weight: 700; color: #0F766E; border: 0.6pt solid #5FAFA7; border-radius: 2pt; padding: 0.3pt 3.5pt; margin-right: 3pt; }
.formula { font-style: italic; }
.ref-list { padding-left: 0; list-style: none; margin: 0; }
.ref-list li { margin: 0 0 6pt 0; padding-left: 20pt; text-indent: -20pt; font-size: 9.35pt; line-height: 1.39; text-align: left; }
.small-table { font-size: 7.9pt; }
.appendix-table td, .appendix-table th { padding: 2.5pt 4pt; }
.center-caption { text-align:center; }
"""

README_CSS = r"""
@page { size: A4; margin: 20mm 18mm 17mm 18mm; }
* { box-sizing: border-box; }
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body { margin: 0; font-family: "Segoe UI", Calibri, Arial, sans-serif; font-size: 9.45pt; line-height: 1.46; color: #243447; }
h1, h2, h3, h4 { font-family: "Segoe UI", Calibri, Arial, sans-serif; color: #17324D; break-after: avoid; }
h1 { font-size: 23pt; margin: 0 0 8pt 0; padding-bottom: 6pt; border-bottom: 2pt solid #0F766E; }
h2 { font-size: 15.2pt; margin: 17pt 0 6pt 0; padding-bottom: 3pt; border-bottom: 0.8pt solid #CBD5E1; }
h3 { font-size: 11.6pt; margin: 12pt 0 4pt 0; color: #0F5F5A; }
p { margin: 0 0 6pt 0; }
ul, ol { margin: 3pt 0 8pt 0; padding-left: 17pt; }
li { margin: 0 0 3pt 0; }
li p { margin-bottom: 3pt; }
a { color: #0F766E; text-decoration: none; }
code { font-family: Consolas, "Cascadia Mono", monospace; font-size: 8.35pt; background: #EDF2F6; color: #17324D; padding: 0.6pt 2.2pt; border-radius: 1.6pt; }
pre { background: #102A43; color: #E2E8F0; border-radius: 3pt; padding: 8pt 10pt; margin: 5pt 0 10pt 0; white-space: pre-wrap; word-break: break-word; font-size: 8.0pt; line-height: 1.42; break-inside: avoid; }
pre code { background: transparent; color: inherit; font-size: inherit; padding: 0; }
blockquote { margin: 7pt 0 10pt 0; padding: 6pt 10pt 2pt 10pt; background: #F0F8F6; border-left: 3.5pt solid #0F766E; color: #334155; }
blockquote p { margin-bottom: 4pt; }
table { width: 100%; border-collapse: collapse; font-size: 8.05pt; line-height: 1.33; margin: 5pt 0 11pt 0; break-inside: avoid; }
th { background: #17324D; color: white; text-align: left; font-weight: 600; padding: 4pt 5pt; }
td { border-bottom: 0.45pt solid #DCE4EB; padding: 3.2pt 5pt; vertical-align: top; }
tr:nth-child(even) td { background: #F6F8FA; }
img { display: block; max-width: 100%; height: auto; margin: 9pt auto 10pt auto; }
hr { border: none; border-top: 0.8pt solid #CBD5E1; margin: 13pt 0; }
strong { color: #12263A; }
"""

COVER_CSS = r"""
@page { size: A4; margin: 0; }
* { box-sizing: border-box; }
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body { margin: 0; }
.cover { position: relative; width: 210mm; height: 297mm; overflow: hidden; background: #F5F8FA; color: #17324D; font-family: "Segoe UI", Calibri, Arial, sans-serif; }
.hero { position: relative; width: 210mm; height: 163mm; overflow: hidden; padding: 20mm 22mm 0 22mm; color: white; background: linear-gradient(132deg, #10263A 0%, #17324D 56%, #0B514C 118%); }
.hero-top { display: flex; justify-content: space-between; align-items: center; font-size: 8.2pt; letter-spacing: 1.8pt; font-weight: 600; color: #BFD8E3; }
.hero-top .uni { color: #E6FFFA; }
.kicker { margin-top: 22mm; font-size: 9.2pt; letter-spacing: 2.5pt; color: #5EEAD4; font-weight: 700; }
.hero h1 { margin: 5mm 0 3mm 0; padding: 0; border: none; font-family: "Segoe UI", Calibri, Arial, sans-serif; font-size: 42pt; line-height: 1.03; letter-spacing: -1.0pt; color: white; font-weight: 700; }
.hero h1 .accent { color: #5EEAD4; }
.hero .subtitle { margin-top: 6mm; width: 151mm; font-size: 14.2pt; line-height: 1.36; color: #D7E6EE; font-weight: 300; }
.hero .rule { width: 28mm; height: 1.6mm; background: #F59E0B; border-radius: 1mm; margin-top: 9mm; }
.hero .ecg { position: absolute; left: 0; bottom: 0; width: 210mm; height: 43mm; }
.cover-body { position: relative; padding: 15mm 22mm 0 22mm; }
.meta-label { font-size: 7.4pt; font-weight: 700; letter-spacing: 1.35pt; color: #0F766E; text-transform: uppercase; margin-bottom: 1.4mm; }
.meta-grid { display: grid; grid-template-columns: 1fr 1fr; column-gap: 18mm; row-gap: 6.5mm; }
.meta-val { font-size: 12.1pt; font-weight: 600; color: #17324D; line-height: 1.28; }
.meta-val.small-val { font-size: 9.3pt; font-weight: 500; }
.meta-val.placeholder { color: #B45309; }
.cover-foot { position: absolute; left: 22mm; right: 22mm; bottom: 12mm; border-top: 0.6pt solid #CBD5E1; padding-top: 3.5mm; display: flex; justify-content: space-between; align-items: center; font-size: 8.1pt; color: #64748B; }
.cover-foot .right { font-weight: 600; color: #17324D; }
"""


def _image_tag(filename: str) -> str:
    return (FIG / filename).resolve().as_uri()


def cover_ecg_path() -> str:
    """A real conditioned ECG trace used as the cover's decorative line."""

    rec = load_record(ROOT / "data" / "mitdb", "208")
    filtered = condition_ecg(rec.signal, rec.fs)
    a, b = int(62.2 * rec.fs), int(70.2 * rec.fs)
    y = filtered[a:b]
    # Downsample only for drawing; keep all local peaks visible.
    step = 2
    xvals = np.arange(0, y.size, step)
    y = y[xvals]
    x = np.linspace(16, 194, y.size)
    center = 21.5
    gain = 16.5 / max(np.max(np.abs(y)), 1e-6)
    pts = " ".join(f"{xx:.2f},{center - yy * gain:.2f}" for xx, yy in zip(x, y))
    return f'<svg class="ecg" viewBox="0 0 210 43" preserveAspectRatio="none" xmlns="http://www.w3.org/2000/svg"><polyline points="{pts}" fill="none" stroke="#5EEAD4" stroke-width="0.48" stroke-linejoin="round" stroke-linecap="round" opacity="0.72"/><line x1="0" y1="63" x2="210" y2="63" stroke="#BFD8E3" stroke-width="0.14" opacity="0.22"/></svg>'


def cover_html(kind: str = "report") -> str:
    if kind == "report":
        kicker = "COURSE DESIGN REPORT"
        title = 'From ECG Signal<br>to <span class="accent">Ventricular<br>Ectopic Beats</span>'
        subtitle = esc(META["report_subtitle"])
        foot_left = f'{META["institution"]} · {META["course"]} ({META["term"]})'
        meta_html = f"""
        <div><div class="meta-label">Author</div><div class="meta-val">{esc(META['student_name'])}</div></div>
        <div><div class="meta-label">Student ID</div><div class="meta-val placeholder">{esc(META['student_id'])}</div></div>
        <div><div class="meta-label">Course · {esc(META['term'])}</div><div class="meta-val">{esc(META['course'])}</div></div>
        <div><div class="meta-label">Instructor</div><div class="meta-val">{esc(META['instructor'])}</div></div>
        <div><div class="meta-label">Institution</div><div class="meta-val">Huaqiao University</div></div>
        <div><div class="meta-label">Date</div><div class="meta-val">{esc(META['report_date'])}</div></div>
        """
    else:
        kicker = "CODE DOCUMENTATION · README"
        title = 'Reproducible ECG<br><span class="accent">Arrhythmia Analysis</span>'
        subtitle = "Code documentation and README for the inter-patient ventricular ectopic beat detection pipeline — setup, methods, outputs and verification"
        foot_left = f'Companion to the Course Design Report · {META["course"]} · {META["term"]}'
        meta_html = f"""
        <div><div class="meta-label">Project</div><div class="meta-val">ecg-arrhythmia-mitbih</div></div>
        <div><div class="meta-label">Version / date</div><div class="meta-val">1.0.0 · {esc(META['report_date'])}</div></div>
        <div><div class="meta-label">Author</div><div class="meta-val">{esc(META['student_name'])}</div></div>
        <div><div class="meta-label">Document type</div><div class="meta-val">Code documentation / README</div></div>
        <div><div class="meta-label">GitHub repository</div><div class="meta-val small-val">{esc(META['github_url'])}</div></div>
        <div><div class="meta-label">Licence</div><div class="meta-val">Code: MIT · Data: ODC-By 1.0</div></div>
        """
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{esc(kicker)}</title><style>{COVER_CSS}</style></head>
<body><div class="cover">
  <div class="hero">
    <div class="hero-top"><span class="uni">HUAQIAO UNIVERSITY</span><span>{esc(kicker)} · 2026</span></div>
    <div class="kicker">{esc(kicker)}</div>
    <h1>{title}</h1>
    <div class="subtitle">{subtitle}</div>
    {cover_ecg_path()}
  </div>
  <div class="cover-body"><div class="meta-grid">{meta_html}</div></div>
  <div class="cover-foot"><div>{foot_left}</div><div class="right">{esc(META['student_name'])} · {esc(META['report_date'])}</div></div>
</div></body></html>"""


def _find_chrome() -> str:
    candidates = [
        os.environ.get("CHROME_PATH", ""),
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/usr/bin/google-chrome",
        "/usr/bin/chromium",
        "/usr/bin/chromium-browser",
    ]
    for c in candidates:
        if c and Path(c).is_file():
            return c
    raise RuntimeError("No Chrome/Edge executable found. Set CHROME_PATH.")


def _hf_templates(kind: str) -> tuple[str, str]:
    if kind == "report":
        left = "Huaqiao University · Biomedical Signal Processing (Fall 2026)"
        right = "Course Design Report · Ventricular Ectopic Beat Detection"
        foot_left = f"{META['student_name']} · Individual course project · {META['report_date']}"
    else:
        left = "ecg-arrhythmia-mitbih · Code Documentation / README"
        right = "Reproducible ECG ventricular ectopic beat detection"
        foot_left = f"{META['student_name']} · Version 1.0.0 · {META['report_date']}"
    base = "font-family:'Segoe UI',Arial,sans-serif;font-size:7.2pt;color:#64748B;width:100%;padding:0 18mm;"
    header = (
        f'<div style="{base}display:flex;justify-content:space-between;border-bottom:0.5pt solid #CBD5E1;padding-bottom:2mm;">'
        f"<span>{left}</span><span>{right}</span></div>"
    )
    footer = (
        f'<div style="{base}display:flex;justify-content:space-between;border-top:0.5pt solid #CBD5E1;padding-top:2mm;">'
        f'<span>{foot_left}</span><span>Page <span class="pageNumber"></span> of <span class="totalPages"></span></span></div>'
    )
    return header, footer


PLAYWRIGHT = None
BROWSER = None
PAGE = None


def _start_browser():
    global PLAYWRIGHT, BROWSER, PAGE
    if PAGE is not None:
        return
    PLAYWRIGHT = sync_playwright().start()
    BROWSER = PLAYWRIGHT.chromium.launch(
        executable_path=_find_chrome(),
        headless=True,
        args=["--allow-file-access-from-files", "--disable-dev-shm-usage"],
    )
    PAGE = BROWSER.new_page()


def _stop_browser():
    global PLAYWRIGHT, BROWSER, PAGE
    if PAGE is not None:
        PAGE.close()
    if BROWSER is not None:
        BROWSER.close()
    if PLAYWRIGHT is not None:
        PLAYWRIGHT.stop()
    PAGE = BROWSER = PLAYWRIGHT = None


def render_pdf(html_text: str, stem: str, *, kind: str, numbered: bool) -> Path:
    """Write an HTML file in build/ and render it with headless Chrome."""

    BUILD.mkdir(parents=True, exist_ok=True)
    html_path = BUILD / f"{stem}.html"
    pdf_path = BUILD / f"{stem}.pdf"
    html_path.write_text(html_text, encoding="utf-8")
    _start_browser()
    PAGE.goto(html_path.resolve().as_uri(), wait_until="load")
    PAGE.evaluate("document.fonts.ready")
    PAGE.emulate_media(media="print")
    header, footer = _hf_templates(kind)
    PAGE.pdf(
        path=str(pdf_path),
        format="A4",
        print_background=True,
        display_header_footer=numbered,
        header_template=header if numbered else "<div></span>",
        footer_template=footer if numbered else "<div></span>",
        margin={"top": "20mm", "bottom": "17mm", "left": "18mm", "right": "18mm"} if numbered else {"top": "0mm", "bottom": "0mm", "left": "0mm", "right": "0mm"},
        prefer_css_page_size=False,
    )
    return pdf_path


def norm_text(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", s.lower())


def find_heading_pages(pdf_path: Path, entries: list[tuple[int, str, str]]) -> dict[str, int]:
    reader = PdfReader(str(pdf_path))
    texts = [norm_text(page.extract_text() or "") for page in reader.pages]
    toc_pages = {i for i, t in enumerate(texts) if sum(norm_text(title) in t for _, title, _ in entries) >= 6}
    pages: dict[str, int] = {}
    for level, title, sid in entries:
        key = norm_text(title)
        for i, text in enumerate(texts):
            if i in toc_pages:
                continue
            if key in text:
                pages[sid] = i + 1
                break
    return pages


# ---------------------------------------------------------------------------
# README → code documentation PDF
# ---------------------------------------------------------------------------


def build_readme_pdf() -> Path:
    cover = cover_html("readme")
    cover_pdf = render_pdf(cover, "readme_cover", kind="readme", numbered=False)
    src = (ROOT / "README.md").read_text(encoding="utf-8")
    # The title is on the cover; keep the rest of README intact.
    src = re.sub(r"^# .*\n", "", src, count=1).lstrip("\n")
    md = markdown.Markdown(extensions=["tables", "fenced_code", "sane_lists"])
    body = md.convert(src)

    def fix_link(m):
        attr, target = m.group(1), m.group(2)
        if target.startswith(("#", "http://", "https://", "mailto:", "file:")):
            return m.group(0)
        clean = target.split("#", 1)[0]
        if attr == "src":
            return f'{attr}="{(ROOT / clean).resolve().as_uri()}"'
        base = META["github_url"].rstrip("/")
        repo_path = ROOT / clean
        kind = "tree" if repo_path.is_dir() else "blob"
        suffix = "#" + target.split("#", 1)[1] if "#" in target else ""
        return f'{attr}="{base}/{kind}/main/{clean}{suffix}"'

    body = re.sub(r'(src|href)="([^"]+)"', fix_link, body)
    html_text = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Code Documentation and README — ecg-arrhythmia-mitbih</title><style>{README_CSS}</style></head>
<body>{body}</body></html>"""
    body_pdf = render_pdf(html_text, "readme_body", kind="readme", numbered=True)
    REPORTS.mkdir(exist_ok=True)
    out = REPORTS / "Code_Documentation_README.pdf"
    writer = PdfWriter()
    writer.append(str(cover_pdf))
    writer.append(str(body_pdf))
    writer.add_metadata(
        {
            "/Title": "Code Documentation and README — Reproducible ECG Ventricular Ectopic Beat Detection",
            "/Author": META["student_name"],
            "/Subject": "Biomedical Signal Processing — Course Project Code Documentation",
            "/Keywords": "MIT-BIH; ECG; VEB; Pan-Tompkins; reproducible research; README",
            "/Creator": "tools/build_reports.py (Playwright/Chrome + pypdf)",
        }
    )
    with open(out, "wb") as f:
        writer.write(f)
    return out


# ---------------------------------------------------------------------------
# Course report content
# ---------------------------------------------------------------------------

TOC_ENTRIES: list[tuple[int, str, str]] = []


def _chapter(num: str, title: str, sid: str, content: str) -> str:
    TOC_ENTRIES.append((1, f"{num}. {title}", sid))
    return f'<section class="chapter" id="{sid}"><h1 id="{sid}">{esc(num)}. {esc(title)}</h1>{content}</section>'


def _sub(num: str, title: str, sid: str, content: str) -> str:
    TOC_ENTRIES.append((2, f"{num} {title}", sid))
    return f'<h2 id="{sid}">{esc(num)} {esc(title)}</h2>{content}'


def _table(num: str, caption: str, headers: list[str], rows: list[list[str]], *, numeric: bool = True, selected_row: int | None = None, cls: str = "", note: str = "") -> str:
    head = "".join(f"<th>{h}</th>" for h in headers)
    body_rows = []
    for i, row in enumerate(rows):
        klass = ' class="selected"' if selected_row is not None and i == selected_row else ""
        body_rows.append(f"<tr{klass}>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>")
    note_html = f'<div class="table-note">{note}</div>' if note else ""
    return (
        f'<div class="table-block {cls}"><div class="caption"><b>Table {num}.</b> {caption}</div>'
        f'<table class="{"numeric" if numeric else ""}"><thead><tr>{head}</tr></thead><tbody>{"".join(body_rows)}</tbody></table>{note_html}</div>'
    )


def _figure(num: str, filename: str, caption: str, *, cls: str = "medium") -> str:
    return (
        f'<figure class="{cls}"><img src="{_image_tag(filename)}" alt="Figure {num}">'
        f'<figcaption><b>Figure {num}.</b> {caption}</figcaption></figure>'
    )


def get_test_metrics_rows():
    labels = {
        "accuracy": ("Accuracy", "accuracy"),
        "balanced_accuracy": ("Balanced accuracy", "balanced_accuracy"),
        "sensitivity_recall": ("VEB sensitivity / recall", "sensitivity_recall"),
        "specificity": ("Specificity", "specificity"),
        "precision_ppv": ("VEB precision / PPV", "precision_ppv"),
        "f1": ("VEB F1", "f1"),
    }
    rows = []
    for display, key in labels.values():
        ci = BOOT.loc[key] if key in BOOT.index else None
        ci_s = "—" if ci is None else f"{ci['ci_low']:.4f}–{ci['ci_high']:.4f}"
        rows.append([display, f"{TEST[key]:.4f}", ci_s])
    rows.append(["ROC-AUC", f"{TEST['roc_auc']:.4f}", "—"])
    rows.append(["PR-AUC (average precision)", f"{TEST['pr_auc']:.4f}", "—"])
    return rows


def build_report_html(page_map: dict[str, int] | None = None) -> str:
    TOC_ENTRIES.clear()
    # ---------------------------------------------------------------- abstract
    abstract = f"""
<section id="abstract">
  <div class="kicker">Course Design Report · Individual Project</div>
  <h1>Abstract</h1>
  <div class="subtitle">Detecting ventricular ectopic beats in unseen patients with a compact, reproducible pipeline</div>
  <p class="abstract-text">Ventricular ectopic beats (VEBs) are common arrhythmic events with a wide, abnormal QRS morphology. Automated detection is difficult in practice because normal beats dominate and because morphology varies between patients. This report presents an end-to-end, reproducible pipeline on the <strong>MIT-BIH Arrhythmia Database v1.0.0</strong>: a custom offline Pan–Tompkins detector, zero-phase 0.5–40 Hz conditioning, −250…+450 ms beat windows, 26 rhythm and morphology descriptors, and classical classifiers evaluated on record-disjoint data.</p>
  <p class="abstract-text">The study uses the standard de Chazal partition of the 44 non-paced records (22 development, 22 held-out). All model and feature-set choices were made by three-fold grouped cross-validation on the development set. A random forest on 26 compact features was locked and refitted once; on <strong>49,552 held-out beats</strong> from unseen records it achieved <strong>VEB F1 = {TEST['f1']:.4f}, recall = {TEST['sensitivity_recall']:.4f}, precision = {TEST['precision_ppv']:.4f}, specificity = {TEST['specificity']:.4f}</strong>, accuracy = {TEST['accuracy']:.4f}, ROC-AUC = {TEST['roc_auc']:.4f}, and PR-AUC = {TEST['pr_auc']:.4f}. The custom QRS detector independently reached {pct(DET['all_48']['sensitivity'], 3)} sensitivity and {pct(DET['all_48']['ppv'], 3)} positive predictive value over all 109,494 reference heartbeats in the 48 records. Counting beats missed before classification, VEB sensitivity against every held-out VEB annotation is {pct(TEST['end_to_end_veb_recall_vs_all_ds2_annotations'], 2)}.</p>
  <p class="abstract-text">Feature ablations show that compact morphology plus rhythm outperforms both rhythm alone and the raw 127-sample waveform template. The most informative descriptors are patient-adaptive distances and correlations between a beat and the surrounding local template. Remaining errors are strongly concentrated in two held-out records, including a record dominated by left bundle-branch-block beats that the detector systematically over-calls as ventricular. The project demonstrates that careful problem scoping, signal processing, grouped evaluation, and reproducible engineering can yield a strong classical baseline — while making its limitations explicit.</p>
  <div class="metric-strip">
    <div class="metric-card"><div class="v">{TEST['f1']:.3f}</div><div class="l">VEB F1 · DS2</div></div>
    <div class="metric-card"><div class="v">{TEST['sensitivity_recall']:.3f}</div><div class="l">Recall · DS2</div></div>
    <div class="metric-card"><div class="v">{TEST['precision_ppv']:.3f}</div><div class="l">Precision · DS2</div></div>
    <div class="metric-card"><div class="v">{TEST['pr_auc']:.3f}</div><div class="l">PR-AUC · DS2</div></div>
  </div>
  <div class="keywords"><strong>Keywords:</strong> electrocardiogram; MIT-BIH Arrhythmia Database; ventricular ectopic beat; Pan–Tompkins; random forest; inter-patient evaluation; class imbalance; reproducibility</div>
  <div class="callout"><div class="label">Research question</div><strong>Can a fully reproducible classical ECG pipeline detect ventricular ectopic beats in patients it has never seen, with useful F1 under strong class imbalance?</strong> The answer on this benchmark is yes — with important patient-specific failure modes reported in Section 6.5.</div>
</section>
<div class="page-break"></div>
"""
    # ---------------------------------------------------------------- chapter 1
    c1 = f"""
<p>An electrocardiogram (ECG) is a non-invasive recording of the heart's electrical activity. Each heartbeat leaves a characteristic sequence of deflections — the P wave from atrial depolarisation, the QRS complex from ventricular depolarisation, and the T wave from ventricular repolarisation. When a beat originates outside the normal timing or conduction pathway, its timing and morphology change. A ventricular ectopic beat (VEB), for example, is typically premature, broad, and discordant relative to the normal beat. Clinicians use VEB burden and morphology to assess ectopic activity and arrhythmic risk, so reliable automated detection is a meaningful signal-processing problem.</p>
<p>Long ambulatory recordings contain roughly one hundred thousand beats per 24 hours per patient, making manual annotation impractical. Automated analysis is now routine in research, but two issues repeatedly inflate reported performance. First, many classifiers are trained and tested on beats from the <em>same</em> patients; a model can then recognise patient-specific QRS shape rather than the physiology of an ectopic beat. Second, the classes are severely imbalanced: a model that predicts “normal” for every beat can be more than 90% accurate while detecting no abnormalities. A credible study must therefore separate patients between training and test, and must lead with F1, recall, precision and precision–recall analysis rather than accuracy alone.</p>
<p>This project addresses both issues for a focused, clinically recognisable target: detection of ventricular ectopic beats from a single surface lead. It uses the MIT-BIH Arrhythmia Database, the de Chazal inter-patient split, and a deliberately classical processing chain that can run on a CPU in under two minutes. The point is not to propose the largest possible network, but to build a transparent baseline whose every stage — from checksum-verified raw waveform to the final held-out number — can be inspected and reproduced.</p>
<div class="callout"><div class="label">Primary research question</div><strong>Can a completely reproducible classical ECG pipeline — Pan–Tompkins detection, 0.5–40 Hz conditioning, compact interpretable features, and a class-imbalance-aware classifier — detect ventricular ectopic beats in patients it has never seen with useful F1?</strong></div>
<p>The specific objectives were to: (i) implement QRS detection rather than relying only on provided reference peaks; (ii) condition and segment beats following standard biomedical signal-processing practice; (iii) compare compact rhythm and morphology descriptors against strong baselines including raw waveform templates; (iv) select a model on the development records only and evaluate it once on held-out records; and (v) release all code, environment constraints, processed metrics, predictions and rendering scripts publicly.</p>
<p>The main contributions are reflected in the report's results. A custom Pan–Tompkins detector achieves high event-level accuracy on all 48 records. A 26-feature random forest reaches held-out VEB F1 {TEST['f1']:.3f} with a record-cluster bootstrap interval of {BOOT.loc['f1','ci_low']:.3f}–{BOOT.loc['f1','ci_high']:.3f}. A controlled comparison shows that a compact representation outperforms the raw beat template, and a feature-importance analysis identifies patient-adaptive template-relative descriptors as the main signal. Finally, an explicit error analysis exposes strong patient heterogeneity and a bundle-branch-block confounder that aggregate metrics hide.</p>
<p>The rest of the report is organised as follows. Section 2 provides the clinical and methodological background. Section 3 describes the dataset, label mapping, split and leakage controls. Section 4 details the signal-processing, feature and evaluation methods. Section 5 reports detection, cross-validation, held-out classification and error analysis. Section 6 discusses interpretation and limitations, and Section 7 concludes with future directions. Reproducibility details and per-record results are placed in the appendices; the complete code documentation is the companion PDF <em>Code Documentation / README</em>.</p>
"""
    # ---------------------------------------------------------------- chapter 2
    c2 = f"""
{_sub('2.1', 'The ECG and AAMI heartbeat superclasses', 'bg-ecg', '''
<p>The QRS complex is the dominant high-frequency event of the cardiac cycle. Its duration, polarity and sequence of deflections depend on the path of ventricular activation. A normal-beat label does not mean “narrow QRS”: in the AAMI convention, bundle-branch-block beats are conducted beats and belong to the normal superclass, even though they are wide. This distinction matters for a VEB detector because left or right bundle-branch block can resemble ventricular ectopy in a single lead.</p>
<p>MIT-BIH annotations are expert labels at specific sample positions. Following the AAMI EC57 convention and the inter-patient benchmark of de Chazal et al. (2004), annotated beats are grouped into five superclasses: <strong>N</strong> (normal, bundle-branch block, escape), <strong>S</strong> (supraventricular ectopic), <strong>V</strong> (ventricular ectopic), <strong>F</strong> (fusion of ventricular and normal), and <strong>Q</strong> (paced, fusion of paced and normal, or unclassifiable). Table 1 gives the mapping used here. The <strong>V</strong> superclass is the positive target; N, S and F form the negative class; Q is excluded from supervised rows because only 15 such beats occur in the 44 classification records.</p>
''')}
{_table('1', 'AAMI heartbeat superclasses used in this project. The binary task uses V as the positive class and N/S/F as the negative class.', ['AAMI class', 'MIT-BIH symbols', 'Meaning', 'Role in this study'], [
    ['<strong>N</strong>', 'N, L, R, e, j, n', 'Normal; left/right bundle-branch block; escape beats', 'Negative'],
    ['<strong>S</strong>', 'A, a, J, S', 'Atrial, aberrated atrial, nodal or supraventricular premature beat', 'Negative'],
    ['<strong>V</strong>', 'V, E, r', 'Premature ventricular contraction; ventricular escape; R-on-T PVC', '<strong>Positive (VEB)</strong>'],
    ['<strong>F</strong>', 'F', 'Fusion of ventricular and normal beat', 'Negative'],
    ['<strong>Q</strong>', '/, f, Q', 'Paced; fusion of paced and normal; unclassifiable', 'Excluded from modelling'],
], numeric=False)}
{_sub('2.2', 'QRS detection and Pan–Tompkins', 'bg-pan', '''
<p>Pan and Tompkins (1985) proposed a now-classic real-time QRS detector that exploits the high slope and concentrated energy of the QRS complex. A 5–15 Hz band-pass suppresses baseline wander and high-frequency muscle noise while retaining QRS energy. Differentiation emphasises steep slopes; squaring makes all deflections positive and nonlinearly amplifies large slopes; moving-window integration creates a smooth energy envelope with one dominant hump per QRS. Adaptive signal/noise levels then set a changing threshold, with a refractory period and search-back logic to handle missed beats.</p>
<p>The classical algorithm is not a solved problem on mitdb. Large P or T waves can be mistaken for QRS complexes, wide premature beats may have lower integrated energy than surrounding normal beats, and ventricular flutter in record 207 produces high-energy waves that are not beat-level AAMI annotations. These cases motivate a careful implementation, one-to-one event matching, and reporting detector performance separately from downstream classification.</p>
''')}
{_sub('2.3', 'Inter-patient beat classification and imbalance', 'bg-ml', '''
<p>De Chazal et al. (2004) established an influential benchmark using ECG morphology and heartbeat-interval features with the inter-patient DS1/DS2 split. Their central lesson is that both timing and shape matter: a premature beat is often recognised by a shortened pre-RR interval and a longer post-RR interval, while a ventricular beat also changes QRS width, polarity and the T wave. The benchmark split used here is the standard 22/22 record partition of the 44 non-paced records.</p>
<p>We compare a linear probabilistic baseline (logistic regression), a random forest (Breiman, 2001), and histogram gradient boosting. A random forest averages many de-correlated decision trees, each trained on a bootstrap sample with random feature subsampling; it is robust to feature scaling, provides impurity-based importance, and is fast for a 50,000×26 tabular problem. Logistic regression and random forest receive inverse-frequency class weights so that a VEB contributes more to the loss than a normal beat. Gradient boosting is left unweighted because, in our development-set comparison, weighting did not improve its F1.</p>
<p>Accuracy is not the headline metric under a {pct(1 - DIST.loc[(DIST['split']=='DS1_development') & (DIST['class']=='V'),'percent'].iloc[0]/100, 1)} VEB prevalence. We therefore report sensitivity/recall, precision/PPV, F1, specificity, balanced accuracy, ROC-AUC and PR-AUC. F1 is the harmonic mean of precision and recall; PR-AUC summarises the precision–recall trade-off and is more informative than accuracy when positives are rare.</p>
''')}
"""
    # ---------------------------------------------------------------- chapter 3
    ds1_ref = {k: int(REF.loc[REF['split'] == 'DS1_development', f'n_{k}'].sum()) for k in ['N', 'S', 'V', 'F', 'Q']}
    ds2_ref = {k: int(REF.loc[REF['split'] == 'DS2_evaluation', f'n_{k}'].sum()) for k in ['N', 'S', 'V', 'F', 'Q']}
    paced_ref = {k: int(REF.loc[REF['split'] == 'excluded_paced', f'n_{k}'].sum()) for k in ['N', 'S', 'V', 'F', 'Q']}
    d1 = DIST[DIST['split'] == 'DS1_development'].set_index('class')
    d2 = DIST[DIST['split'] == 'DS2_evaluation'].set_index('class')

    def split_row(label, records, d):
        return [label, str(records), f"{d['n']:,}", f"{d['percent']:.2f}%"]
    split_rows = [
        split_row('DS1 development (reference)', 22, pd.Series({'n': sum(ds1_ref.values()), 'percent': 100.0})),
        [f"&nbsp;&nbsp;N / S / V / F", "45,866 / 944 / 3,788 / 415", "51,013", "100.0%"],
        split_row('DS2 evaluation (reference)', 22, pd.Series({'n': sum(ds2_ref.values()), 'percent': 100.0})),
        [f"&nbsp;&nbsp;N / S / V / F", "44,259 / 1,837 / 3,221 / 388", "49,705", "100.0%"],
        ['Paced records (audit only)', '4', f"{sum(paced_ref.values()):,}", '—'],
    ]
    # Replace the placeholder split table with a clean explicit layout.
    t2_rows = [
        ['<strong>DS1 development</strong>', '22', f"{ds1_ref['N']:,}", f"{ds1_ref['S']:,}", f"{ds1_ref['V']:,}", f"{ds1_ref['F']:,}", f"{ds1_ref['Q']:,}", '50,760: 3,710 / 47,050'],
        ['<strong>DS2 evaluation</strong>', '22', f"{ds2_ref['N']:,}", f"{ds2_ref['S']:,}", f"{ds2_ref['V']:,}", f"{ds2_ref['F']:,}", f"{ds2_ref['Q']:,}", '49,552: 3,157 / 46,395'],
        ['Paced records (audit only)', '4', f"{paced_ref['N']:,}", f"{paced_ref['S']:,}", f"{paced_ref['V']:,}", f"{paced_ref['F']:,}", f"{paced_ref['Q']:,}", 'excluded'],
    ]
    c3 = f"""
<p>The MIT-BIH Arrhythmia Database contains 48 half-hour excerpts from 24-hour ambulatory recordings of 47 subjects. Each record has two leads sampled at 360 Hz and is accompanied by expert beat and rhythm annotations. The database and PhysioNet are credited in <em>NOTICE.md</em>; the data are made available under ODC-By 1.0 and are downloaded, not redistributed, by this project. The project audits 144 core files against PhysioNet's SHA-256 manifest before any processing.</p>
{_sub('3.1', 'Acquisition, leads and annotation hygiene', 'data-acq', '''
<p>Every record contains 650,000 samples per lead (about 30 minutes 5.6 seconds). Lead II (MLII) is preferred because it is the most common single lead in the database and is available in 46 of 48 records. Record 114 stores MLII as the second channel, so the loader selects by lead name rather than by column index. Records 102 and 104 do not contain MLII and fall back to V5; both belong to the four paced records excluded from classification. Physical values in millivolts are used throughout.</p>
<p>WFDB `.atr` annotations were audited for all 48 records. Only the heartbeat symbols in Table 1 define reference beats and labels. Twenty-four distinct annotation symbols occur in the database; rhythm-change markers (`+`), signal-quality markers (`~`), isolated QRS-like artifacts (`|`), non-conducted P waves (`x`), comment annotations (&quot;), waveform onset/end markers, and the ventricular-flutter episode in record 207 (`[`, `!`, `]`) are not heartbeat annotations. In particular, record 207 contains 472 `!` flutter waves inside annotated episodes; they are not included in QRS reference counts, but detector false positives inside those episodes are still counted honestly in PPV and are analysed separately in Section 5.1.</p>
''')}
{_sub('3.2', 'Standard inter-patient split', 'data-split', '''
<p>The four paced records (102, 104, 107, 217) are excluded from supervised classification. The remaining 44 records follow de Chazal's development/evaluation partition (DS1/DS2), with 22 records and about 11 hours of signal per split. A heartbeat is eligible for the supervised feature table only when its detected peak is matched one-to-one within 150 ms to a reference heartbeat of class N, S, V or F and the beat has a complete −250…+450 ms window. Thus, Table 2 distinguishes raw reference counts from modelled rows; the small difference is caused by Q exclusion, boundary beats, and detection/matching misses. The final evaluation set contains 3,157 modelled VEB rows, with 3,221 VEB annotations in the raw DS2 records.</p>
''')}
{_figure('2', 'fig02_dataset_overview.png', 'Reference-annotation composition of the two record-disjoint splits. (A) AAMI superclass counts on a logarithmic axis. (B) Within-split prevalence. N dominates both sets; the VEB positive class is 7.4% of DS1 and 6.5% of DS2 annotations. The four paced records (not shown) are excluded from classification.', cls='full')}
{_table('2', 'Record-disjoint split and class distribution. Reference columns count AAMI heartbeat annotations in the raw data; the final column counts modelled feature rows (VEB / non-VEB). The difference is explained by the eligibility rules above.', ['Split', 'Records', 'N', 'S', 'V', 'F', 'Q', 'Modelled rows (V / non-V)'], t2_rows, note='Note. N/S/V/F/Q counts are reference annotations from MIT-BIH. DS1 has 51,013 and DS2 has 49,705 annotations in the four supervised classes; modelled rows are slightly fewer because not every reference beat survives detection matching, boundary exclusion and the removal of Q.')}
<div class="callout warm"><div class="label">Known caveat of the standard split</div>The MIT-BIH database contains 48 records from 47 subjects: records 201 and 202 come from the same subject. Under the standard record-disjoint de Chazal split, 201 is in DS1 and 202 is in DS2. The evaluation is therefore record-disjoint and nearly subject-disjoint, but not perfectly subject-disjoint for that pair. We retain the standard split for comparability and state this explicitly as a limitation (Section 6.4).</div>
"""
    # ---------------------------------------------------------------- chapter 4
    det_config = SUMMARY['detection_config']
    c4 = f"""
{_figure('1', 'fig01_pipeline.png', 'Project workflow. The 144 core dataset files are checksum-verified; a custom Pan–Tompkins front end detects QRS complexes; a 0.5–40 Hz branch provides conditioned beats; 26 compact features feed eight pre-specified candidates. Candidate selection uses grouped cross-validation on DS1, after which the winner is refitted once and evaluated on DS2. Figures and PDF reports are generated from the result artifacts.', cls='full')}
<p>Figure 1 gives the complete data flow. The design separates three concerns that are often entangled: (i) finding QRS events, (ii) representing each beat, and (iii) estimating generalisation to new patients. Each stage is deterministic and its output is either saved in <code>results/</code> or reproducible by a single CLI command.</p>
{_sub('4.1', 'Acquisition and lead selection', 'meth-acq', '''
<p>For each record, physical MLII samples (or the first lead only when MLII is absent; Section 3.1) are loaded with WFDB and converted to a one-dimensional float64 vector. The record sampling rate is asserted to be 360 Hz. Signals contain no missing samples; a defensive interpolation path exists for non-finite values. All downstream indices are sample indices in this original 360 Hz time base.</p>
''')}
{_sub('4.2', 'Pan–Tompkins QRS detection', 'meth-qrs', '''<p>The detector in <code>ecg_arrhythmia/detection.py</code> follows the five Pan–Tompkins stages and adds an offline refinement step. Let <em>x</em>[n] be the selected lead. A third-order Butterworth band-pass <em>H</em><sub>5–15</sub> is applied with forward–backward filtering, giving a zero-phase signal <em>x</em><sub>b</sub>[n]. The five-point derivative, squaring and moving-window integration are:</p>
<div class="equation"><span class="eqnum">(1)</span><em>d</em>[n] = (1/8) (<em>x</em><sub>b</sub>[n+2] + 2<em>x</em><sub>b</sub>[n+1] − 2<em>x</em><sub>b</sub>[n−1] − <em>x</em><sub>b</sub>[n−2])</div>
<div class="equation"><span class="eqnum">(2)</span><em>z</em>[n] = <em>d</em>[n]<sup>2</sup>, &nbsp;&nbsp;&nbsp; <em>w</em>[n] = (1/<em>N</em>) Σ<sub>k=0</sub><sup><em>N</em>−1</sup> <em>z</em>[n−k], &nbsp;&nbsp; <em>N</em> = round(0.150 × 360) = 54</div>
<p>Local maxima of <em>w</em> at least 200 ms apart are candidates. Running signal and noise levels are initialised from the first 3 s and updated after every candidate. At candidate <em>j</em> with integrated height <em>h<sub>j</sub></em> the adaptive primary threshold is</p>
<div class="equation"><span class="eqnum">(3)</span>θ<sub>j</sub> = NPKI<sub>j</sub> + 0.10 (SPKI<sub>j</sub> − NPKI<sub>j</sub>), &nbsp;&nbsp; SPKI ← (1/8)<em>h</em> + (7/8)SPKI, &nbsp; NPKI ← (1/8)<em>h</em> + (7/8)NPKI</div>
<p>A candidate below θ is classified as noise. A candidate above θ is suppressed as a possible T wave if it arrives within 360 ms of the previous accepted QRS and has height below 50% of it; accepted beats are separated by at least 250 ms. A taller candidate arriving within 250 ms of a weaker accepted hump (ratio ≥ 1.25) replaces it — this recovers a true QRS that follows a large mistaken P wave. A search-back branch can reassign previously sub-threshold candidates when an RR gap exceeds 1.66× the initial median RR. Finally, each integrated-domain event is refined to the location of the largest absolute band-passed deflection in a ±100 ms neighbourhood. The primary threshold fraction 0.10 was selected on DS1 only: it improved sensitivity over the textbook 0.25 while keeping DS1 PPV above 99.4%.</p>
<p>Detected events are compared with reference heartbeat annotations using a globally greedy one-to-one nearest assignment within <strong>150 ms</strong>. A detected event can match at most one reference beat, and a reference beat can be claimed by at most one detection. This prevents double-counting close false detections and makes the event-level sensitivity and PPV unambiguous.</p>
''')}
{_figure('3', 'fig03_ecg_detection_example.png', 'Detector illustration on development record 208 (62.2–72.2 s). Top: raw MLII, the 0.5–40 Hz conditioned trace, reference beat markers coloured by AAMI class, and refined detector peaks (×). Bottom: Pan–Tompkins integrated squared-derivative envelope for the same window. For wide negative VEBs, the refined fiducial is the large negative deflection rather than the annotation’s positive peak.', cls='full')}
{_sub('4.3', 'Conditioning, segmentation and normalization', 'meth-cond', f'''<p>The morphology branch is band-pass filtered at <strong>0.5–40 Hz</strong> (third-order Butterworth, zero-phase), directly implementing the assignment recommendation to remove baseline wander and muscle noise while retaining QRS/T shape. Neither branch uses the reference annotations to locate beats in the evaluated pipeline. Figure 4 shows the Welch power spectral density of raw and conditioned record 208 on a logarithmic frequency axis: power below 0.5 Hz and above 40 Hz is strongly attenuated.</p>
<p>Around every refined detector peak we extract a window from <strong>−250 ms to +450 ms</strong>. The conditioned signal is sampled at 180 Hz (every second sample; the 40 Hz low-pass makes this alias-free), producing <strong>127 samples</strong>. Each window is baseline-corrected by subtracting the mean of its first ten decimated points (about −250 to −200 ms). It is then divided by the maximum absolute deflection inside ±90 ms of the fiducial. The normalized template is thus amplitude-scale invariant while retaining polarity and relative wave shape; absolute QRS amplitude in mV is kept as a separate feature. The coarse deflection for the VEB example in Figure 3 explains why normalized wide-beat templates can be centred on a trough.</p>''')}
{_figure('4', 'fig04_psd_conditioning.png', 'Welch power spectral density of record 208 before and after 0.5–40 Hz zero-phase conditioning. The retained diagnostic band is shaded; dashed lines mark the 0.5 Hz and 40 Hz cut-offs.', cls='medium')}
{_sub('4.4', 'Compact feature set', 'meth-feat', '''<p>The primary compact representation contains <strong>26 features</strong>: eight RR-interval descriptors and eighteen morphology descriptors. It deliberately excludes the 127 raw normalized samples; the full 153-feature variant is retained as a model candidate to test whether raw template information transfers across patients.</p>''')}
{_table('3', 'Compact feature groups (26 features). Raw normalized waveform samples (127) are not used by the selected compact model; adding them gives the 153-dimensional full-template variant.', ['Group', 'Count', 'Features and definitions'], [
    ['<strong>Rhythm</strong>', '8', '<code>rr_prev_s</code>, <code>rr_next_s</code>, <code>rr_local_median_s</code> (median of up to 10 recent RR intervals), <code>rr_prev_to_local_median</code>, <code>rr_next_to_local_median</code>, <code>rr_next_minus_prev_s</code>, <code>rr_next_to_prev_ratio</code>, <code>rr_local_cv</code>'],
    ['<strong>QRS descriptors</strong>', '6', 'absolute QRS amplitude in mV, contiguous QRS width at 12% of normalized peak (≤2-sample zero-crossing gap), normalized QRS energy, net area, maximum absolute slope, number of zero crossings in QRS'],
    ['<strong>Wave amplitudes</strong>', '3', 'signed mean T-wave amplitude (120–400 ms), mean absolute T amplitude, signed mean P-wave amplitude (−220 to −100 ms)'],
    ['<strong>Spectral</strong>', '3', 'power ratios 1–5 Hz, 5–15 Hz and 15–40 Hz from the Hann-windowed template FFT'],
    ['<strong>Template-relative morphology</strong>', '6', 'distance and correlation to the median of the previous five beats; distance and correlation to the local median of up to ten surrounding beats (excluding current); the same distance/correlation restricted to the QRS mask'],
], numeric=False, cls='small-table')}
{_sub('4.5', 'Patient-adaptive template-relative descriptors', 'meth-adaptive', '''<p>Let <em>s<sub>j</sub></em> be the normalized 127-sample template of beat <em>j</em>. For the surrounding local reference we take the element-wise median of up to five preceding and five following beats, excluding <em>j</em> itself, yielding <em>m<sub>j</sub></em>. Two descriptors are defined on the full window and two on the QRS mask:</p>
<div class="equation"><span class="eqnum">(4)</span><em>d<sub>j</sub></em> = (1/<em>L</em>) Σ<sub>i=1</sub><sup><em>L</em></sup> |<em>s<sub>j</sub></em>[i] − <em>m<sub>j</sub></em>[i]|, &nbsp;&nbsp;&nbsp; <em>r<sub>j</sub></em> = corr(<em>s<sub>j</sub></em>, <em>m<sub>j</sub></em>)</div>
<p>Two further descriptors use only the five preceding beats as reference (distance and correlation). These quantities are label-free and dimensionless, making them transferable across patients: a beat that matches the local background rhythm has small distance and high correlation, while a ventricular ectopic beat is an outlier even when its absolute shape differs across individuals. The reference window includes future beats and the rhythm set includes the next RR interval. The whole pipeline is therefore explicitly <strong>retrospective</strong>; a streaming monitor would need a short look-ahead or causal redesign.</p>''')}
{_sub('4.6', 'Classifiers, imbalance handling and candidates', 'meth-models', '''<p>All eight candidates were pre-specified before the locked DS2 evaluation. Tree models use raw features; logistic regression is preceded by <code>StandardScaler</code>. The class weight for class <em>c</em> in the balanced logistic regression and random forest is <em>w<sub>c</sub></em> = <em>n</em> / (2<em>n<sub>c</sub></em>) in the binary problem, where <em>n<sub>c</sub></em> is the training-fold count. The histogram gradient boosting baseline is left unweighted because inverse-frequency weighting did not improve its DS1 F1. Random forests use 300 trees, bootstrap sampling, <code>max_features="sqrt"</code> and a minimum leaf size of two. The final random forest predicts class VEB when <em>P</em>(VEB | <em>x</em>) ≥ 0.5; probabilities are class-weighted tree votes rather than calibrated clinical probabilities.</p>''')}
{_table('4', 'Pre-specified binary classifier candidates and feature views. RR = rhythm (8); morphology = 18 descriptors; compact = 26; full = compact + 127 normalized template samples.', ['Candidate', 'Model and fixed hyper-parameters', 'Feature view', 'Imbalance handling'], [
    ['<code>logreg_compact</code>', 'Logistic regression, C=0.03, lbfgs, max_iter=2000, StandardScaler', 'compact (26)', 'balanced class weights'],
    ['<code>rf_rr</code>', 'Random forest: 300 trees, leaf ≥2, max_features=sqrt', 'RR (8)', 'balanced class weights'],
    ['<code>rf_morphology</code>', 'Random forest: same settings', 'morphology (18)', 'balanced class weights'],
    ['<code>rf_compact</code>', 'Random forest: same settings', 'compact (26)', 'balanced class weights'],
    ['<code>rf_full_template</code>', 'Random forest: same settings', 'full (153)', 'balanced class weights'],
    ['<code>hgb_rr</code>', 'Histogram gradient boosting: 250 iter, lr 0.08, 31 leaves, leaf ≥20, L2 1.0', 'RR (8)', 'unweighted'],
    ['<code>hgb_morphology</code>', 'Histogram gradient boosting: same settings', 'morphology (18)', 'unweighted'],
    ['<code>hgb_compact</code>', 'Histogram gradient boosting: same settings', 'compact (26)', 'unweighted'],
], numeric=False, cls='small-table')}
{_sub('4.7', 'Grouped cross-validation, locked test and uncertainty', 'meth-eval', f'''<p>The 50,760 DS1 feature rows from 22 records were split with <code>GroupKFold(n_splits=3)</code> using the record identifier as group. Every validation fold is therefore disjoint from its training folds at the record level. The pooled out-of-fold predictions from all three folds were used to select the candidate with the highest <strong>F1 at the fixed 0.5 threshold</strong>. No threshold was re-optimised on DS2. The selected candidate was refitted on all DS1 rows and used to predict DS2 exactly once. This mirrors a prospective deployment in which the final model is trained on all available development data after the algorithm has been chosen.</p>
<p>For binary predictions we use TP (VEB called VEB), FP (non-VEB called VEB), TN and FN, with precision = TP/(TP+FP), recall/sensitivity = TP/(TP+FN), specificity = TN/(TN+FP), F1 = 2TP/(2TP+FP+FN), balanced accuracy = (sensitivity+specificity)/2 and accuracy = (TP+TN)/n. ROC-AUC uses the score across all thresholds; PR-AUC is average precision over the precision–recall curve. Uncertainty is quantified by a <strong>record-level cluster bootstrap</strong> (1,000 resamples, seed 42): whole DS2 records are sampled with replacement, their confusion matrices summed, and the 2.5–97.5th percentiles reported. This is deliberately more conservative than a beat-level interval, because beats inside a patient are correlated. Ranking-metric CIs are not reported.</p>''')}
"""
    # ---------------------------------------------------------------- chapter 5
    cov = DET_BY_CLASS.set_index('class')
    detection_rows = [
        ['<strong>All MIT-BIH records</strong>', '48', f"{DET['all_48']['n_reference']:,}", f"{DET['all_48']['tp']:,}", f"{DET['all_48']['fn']}", f"{DET['all_48']['fp']}",
         f"<strong>{pct(DET['all_48']['sensitivity'], 3)}</strong>", f"<strong>{pct(DET['all_48']['ppv'], 3)}</strong>", f"{DET['all_48']['f1']:.4f}"],
        ['Classification subset', '44', f"{DET['classification_44']['n_reference']:,}", f"{DET['classification_44']['tp']:,}", f"{DET['classification_44']['fn']}", f"{DET['classification_44']['fp']}",
         f"{pct(DET['classification_44']['sensitivity'], 3)}", f"{pct(DET['classification_44']['ppv'], 3)}", f"{DET['classification_44']['f1']:.4f}"],
    ]
    cv_display = {
        'rf_compact': 'rf_compact (selected)', 'rf_morphology': 'rf_morphology', 'hgb_compact': 'hgb_compact',
        'hgb_morphology': 'hgb_morphology', 'rf_full_template': 'rf_full_template', 'hgb_rr': 'hgb_rr',
        'rf_rr': 'rf_rr', 'logreg_compact': 'logreg_compact',
    }
    cv_rows = []
    for i, row in CV.iterrows():
        cv_rows.append([
            f"<code>{cv_display.get(row['candidate'], row['candidate'])}</code>", str(int(row['n_features'])), f"<strong>{row['f1']:.4f}</strong>" if row['candidate']=='rf_compact' else f"{row['f1']:.4f}",
            f"{row['sensitivity_recall']:.4f}", f"{row['precision_ppv']:.4f}", f"{row['pr_auc']:.4f}", f"{row['roc_auc']:.4f}", f"{row['accuracy']:.4f}",
        ])
    test_rows = get_test_metrics_rows()
    byclass_rows = [[f"<strong>{r.aami_class}</strong>", f"{int(r.n):,}", f"{int(r.called_veb):,}", f"{r.called_veb_percent:.3f}%"] for r in BYCLASS.itertuples()]
    imp_groups = IMPORTANCE.groupby('group')['importance'].sum()
    conf_rows = [
        [
            "<strong>non-VEB</strong>",
            f"<strong>{TEST['tn']:,}</strong> (TN, {TEST['specificity']*100:.2f}%)",
            f"{TEST['fp']:,} (FP, {(1-TEST['specificity'])*100:.2f}%)",
            f"{TEST['negative']:,}",
        ],
        [
            "<strong>VEB</strong>",
            f"{TEST['fn']:,} (FN, {(1-TEST['sensitivity_recall'])*100:.2f}%)",
            f"<strong>{TEST['tp']:,}</strong> (TP, {TEST['sensitivity_recall']*100:.2f}%)",
            f"{TEST['positive']:,}",
        ],
    ]
    sec51 = _sub('5.1', 'Dataset integrity and QRS detection', 'res-det', f'''<p>All 144 downloaded core files matched their expected SHA-256 values. The Pan–Tompkins front end was evaluated on every heartbeat annotation in all 48 records, including the four paced records that are later excluded from classification. Table 5 summarises event-level matching at 150 ms. Across 109,494 reference heartbeats the detector made 109,159 TP, 335 FN and 393 FP: sensitivity <strong>{pct(DET['all_48']['sensitivity'], 3)}</strong>, PPV <strong>{pct(DET['all_48']['ppv'], 3)}</strong>, F1 {pct(DET['all_48']['f1'], 3)}.</p>
<p>Per-record sensitivity is above 99% for 45 of 48 records (median 99.95%). The worst is record 203, with 100 missed beats out of 2,980 (96.64%). Record 207 has the lowest PPV, {pct(DET['all_48']['min_record_ppv'], 2)}: 251 of its 255 false detections fall inside annotated ventricular-flutter episodes that are not beat-level annotations; outside those episodes PPV is about 99.78%. Coverage in the 44 classification records is N {pct(cov.loc['N','coverage'])}; S {pct(cov.loc['S','coverage'])}; V {pct(cov.loc['V','coverage'])}; F {pct(cov.loc['F','coverage'])}. Thus 98.00% of all annotated VEBs and 98.63% of supraventricular ectopic beats are matched. Detector mistakes are small relative to downstream classification errors, but they are real and are included in the end-to-end recall reported later.</p>''')
    c5_parts = [sec51]
    c5_parts.append(_table('5', 'Event-level QRS detection against MIT-BIH heartbeat reference annotations (150 ms one-to-one matching). “All 48” includes the four paced records; the classification subset is the 44 non-paced DS1+DS2 records.', ['Population', 'Records', 'Reference beats', 'TP', 'FN', 'FP', 'Sensitivity', 'PPV', 'F1'], detection_rows, cls='small-table'))
    c5_parts.append(_figure('5', 'fig11_detection_per_record.png', 'Pan–Tompkins sensitivity (filled circles) and positive predictive value (open squares) for every record, coloured by role. The dashed line is pooled detector F1. Most records are at or near 100%; the visible dips correspond to record 203 (sensitivity) and record 207 (flutter-related false positives), as discussed in the text.', cls='full'))

    rf_cv = CV.loc[CV['candidate'] == 'rf_compact'].iloc[0]
    sec52 = _sub('5.2', 'Grouped cross-validation on the development set', 'res-cv', f'''<p>Table 6 and Figure 6 compare all eight pre-specified candidates on the same three record-disjoint folds. The random forest on compact features achieved the highest pooled out-of-fold F1, <strong>{rf_cv['f1']:.4f}</strong>, with recall {rf_cv['sensitivity_recall']:.4f}, precision {rf_cv['precision_ppv']:.4f}, PR-AUC {rf_cv['pr_auc']:.4f} and ROC-AUC {rf_cv['roc_auc']:.4f}. Its per-fold F1 values were 0.801, 0.767 and 0.835 (mean {rf_cv['fold_f1_mean']:.3f}, sample SD {rf_cv['fold_f1_std']:.3f}), illustrating that even record-disjoint folds differ substantially in difficulty.</p>
<div class="callout"><div class="label">Why accuracy alone is misleading here</div>DS1 has 50,760 modelled beats, of which 3,710 (7.31%) are VEB. An always-negative rule gets accuracy 90.07% but F1 = 0. It would detect no ectopic beats. Every candidate in Table 6 improves F1 substantially at the cost of a small amount of specificity relative to that trivial baseline.</div>
<p>Three findings are worth separating. <strong>(i) Morphology is essential.</strong> The RR-only candidates reach F1 0.595 (HGB) and 0.586 (random forest), with PR-AUC near 0.60. Adding morphology raises the random forest to F1 0.775 with PR-AUC 0.841, and the compact combination to 0.821 / 0.901. <strong>(ii) Compact descriptors generalise better than the raw template.</strong> The random forest with all 153 features (compact plus 127 normalized samples) reaches F1 only 0.726 with PR-AUC 0.842, below the 18-descriptor morphology-only model (0.775) and far below compact (0.821). This is consistent with high-dimensional raw shapes memorising patient identity. <strong>(iii) Random forest is the strongest family for this representation.</strong> The best HGB (compact, F1 0.758) trails the tuned RF by 0.06; the weighted logistic baseline is heavily recall-biased (0.856 recall but 0.382 precision, F1 0.528), so its ranking ability (ROC-AUC 0.962) does not translate into a good default-threshold operating point.</p>''')
    c5_parts.append(sec52)
    c5_parts.append(_figure('6', 'fig06_cv_model_comparison.png', 'Pooled out-of-fold F1 at threshold 0.5 for the eight pre-specified candidates on DS1 (n = 50,760; 3 record-disjoint folds). Bars are coloured by model family and the selected candidate has a dark outline. Numerical values, PR-AUC and other metrics are in Table 6 and cv_results.csv; PR-AUC is omitted from the bars to avoid overplotting.', cls='full'))
    c5_parts.append(_table('6', 'Development-set grouped cross-validation results (pooled out-of-fold, threshold 0.5). Sorted by F1. The selected row is highlighted. Positive prevalence is 7.31% (3,710 / 50,760).', ['Candidate', 'p', 'F1', 'Recall', 'Precision', 'PR-AUC', 'ROC-AUC', 'Accuracy'], cv_rows, selected_row=0, cls='small-table', note='Note. p = number of features. Full definitions and fold counts are in results/cv_results.csv. The selected candidate was chosen solely by F1 in this table; DS2 was not consulted.'))

    always_neg_acc = TEST['test_metrics_by_task']['always_non_veb']['accuracy']
    sec53 = _sub('5.3', 'Locked held-out DS2 classification', 'res-test', f'''<p>The selected random forest was refitted on all 50,760 DS1 rows (final fit on this machine: about four seconds) and applied once to the 49,552 DS2 rows from 22 unseen records. Table 7 gives the locked result and record-level bootstrap interval. The model reaches accuracy <strong>{TEST['accuracy']:.4f}</strong>, balanced accuracy <strong>{TEST['balanced_accuracy']:.4f}</strong>, VEB F1 <strong>{TEST['f1']:.4f}</strong>, recall <strong>{TEST['sensitivity_recall']:.4f}</strong>, precision <strong>{TEST['precision_ppv']:.4f}</strong>, specificity <strong>{TEST['specificity']:.4f}</strong>, ROC-AUC <strong>{TEST['roc_auc']:.4f}</strong> and PR-AUC <strong>{TEST['pr_auc']:.4f}</strong>. The always-negative rule has accuracy {always_neg_acc:.4f} but F1 0; the random forest improves F1 by approximately {TEST['f1']:.3f} absolute while correctly flagging {TEST['tp']:,} of {TEST['positive']:,} VEBs.</p>''')
    c5_parts.append(sec53)
    c5_parts.append(_table('7', 'Locked held-out DS2 performance of the selected rf_compact model (n = 49,552 beats from 22 unseen records; threshold P(VEB) ≥ 0.5). Intervals are 95% record-level cluster-bootstrap percentiles (1,000 resamples).', ['Metric', 'Held-out estimate', '95% cluster-bootstrap interval'], test_rows, cls='small-table'))
    c5_parts.append('<div class="keep">' + _table('8', 'Held-out confusion matrix. Rows are reference labels; columns are model predictions. Percentages are row-normalised.', ['Reference vs predicted', 'non-VEB', 'VEB', 'Row total'], conf_rows, numeric=False, cls='center small-table') + '</div>')
    c5_parts.append(_figure('7', 'fig07_test_confusion_matrix.png', 'Held-out DS2 confusion matrix (n = 49,552). Each cell shows the count and the percentage of the reference row. False alarms are rare overall (0.59% of non-VEB beats), but they are not uniformly distributed across patients (Section 5.5).', cls='medium'))
    c5_parts.append(_figure('8', 'fig08_roc_pr_curves.png', 'Held-out DS2 ROC curve (A) and precision–recall curve (B) for the locked random forest. The red dot marks the pre-specified 0.5 operating point: sensitivity 92.7%, specificity 99.41%, precision 91.4%. The chance line in the PR panel is the VEB prevalence (6.37%).', cls='full'))
    c5_parts.append(_table('9', 'How the binary VEB detector treated each original AAMI label on DS2. Rows count modelled rows, so counts are slightly lower than raw reference annotations. N includes bundle-branch-block beats; F beats are an intermediate fusion group counted as negative in the binary F1.', ['Reference AAMI label', 'Modelled rows', 'Called VEB', 'Share called VEB'], byclass_rows, cls='small-table'))
    c5_parts.append('''<p>The interval for F1 is wide (Table 7) even though the point estimate is high, because only 22 records are held out and patient difficulty varies sharply. The precision interval is especially wide. This is not a defect of the bootstrap; it is the honest consequence of patient-level generalisation. By contrast, a beat-level binomial interval would be far too narrow because beats within one record share QRS morphology, rate and noise environment.</p>''')
    coverage_pct = pct(TEST['matched_veb_coverage'], 2)
    conditional_pct = pct(TEST['sensitivity_recall'], 2)
    e2e_pct = pct(TEST['end_to_end_veb_recall_vs_all_ds2_annotations'], 2)
    c5_parts.append(f'''<div class="callout warm"><div class="label">What exactly does the F1 refer to?</div>The classification rows require a detected beat matched to a reference annotation. DS2 has <strong>{RAW_VEB_DS2:,} annotated VEBs</strong>, of which <strong>{TEST['matched_ds2_veb_rows']:,} ({coverage_pct})</strong> enter the model evaluation. Of those, {TEST['tp']:,} are correctly called VEB. Thus the conditioned sensitivity is {conditional_pct} while sensitivity against <em>all</em> annotated DS2 VEBs — counting detector/matching misses as errors — is <strong>{e2e_pct}</strong> ({TEST['tp']:,} / {RAW_VEB_DS2:,}). Both numbers are reported; neither replaces the other.</div>''')
    c5 = "\n".join(c5_parts)
    # ---------------------------------------------------------------- chapter 6
    sec61 = _sub('6.1', 'Meaning of the main result', 'disc-main', f'''<p>The locked model answers the research question affirmatively within the MIT-BIH inter-patient benchmark. Using only a single surface lead and 26 interpretable features, it detects roughly nine of every ten ventricular ectopic beats at about 91% precision on unseen records. For a screening or review-triage problem this trade-off is practically meaningful: flagged beats could be prioritised for expert review, while the false-alarm rate (about 0.6% of non-VEB beats, or 275 false flags among 46,395 negative beats) is low in aggregate. Accuracy alone ({TEST['accuracy']*100:.2f}%) is high, but the F1 and PR-AUC ({TEST['pr_auc']:.3f}) convey the result more faithfully under class imbalance.</p>''')
    c6_parts = [sec61]
    c6_parts.append('''<p>The result should not be compared naively with papers reporting other protocols. Some studies evaluate intra-patient random splits; others classify all five AAMI classes, use reference R peaks rather than a detector, choose different Q-class exclusions, or optimize thresholds on the test fold. Our contribution is an internally controlled comparison: all candidates used the same features, folds and threshold rule; DS2 was locked; the end-to-end coverage is stated; and all mistakes are preserved in the published predictions. The strong result relative to our own raw-template and RR-only baselines is therefore attributable to the representation and evaluation discipline, not to a favourable metric definition.</p>''')
    template_share = imp_groups.get('Template-relative morphology', 0) * 100
    sec62 = _sub('6.2', 'Why compact, template-relative features transfer', 'disc-why', f'''<p>The feature-importance profile in Figure 9 is consistent with electrophysiology. The six template-relative descriptors jointly account for {template_share:.1f}% of forest impurity importance. They ask whether the current beat is an outlier relative to that patient's recent background, a question whose answer does not depend on the absolute QRS amplitude or axis. A patient with large-voltage normal beats and a patient with small-voltage normal beats can both produce a large distance when a broad ventricular ectopic beat appears. The QRS-descriptor groups (width, energy, slope, spectral balance) supply complementary shape information; RR features alone are more ambiguous because premature supraventricular beats share timing abnormalities with VEBs.</p>
<p>Adding the 127 raw template samples lowered F1 and PR-AUC in the random forest. A plausible explanation is that raw coordinates allow a deep collection of trees to encode patient identity (axis, electrode position, baseline morphology). That is valuable for intra-patient folds and harmful for inter-patient generalisation. This interpretation is supported, not proven, by the ablation: it is not a claim that raw waveforms are never useful. With much larger training cohorts or domain-invariant pretraining, a waveform or deep model could outperform these descriptors. Here the compact model is also smaller, faster, and easier to audit.</p>''')
    c6_parts.append(sec62)
    c6_parts.append(_figure('9', 'fig09_feature_importance.png', 'Top 15 features of the locked random forest by Gini impurity importance, expressed as a percentage of total importance over the 26 compact features. Blue = rhythm; teal = morphology descriptor; orange = template-relative morphology. Importance is descriptive and can favour correlated continuous variables; causal claims require separate permutation or intervention analysis.', cls='medium'))
    c6_parts.append(_figure('10', 'fig05_class_templates.png', 'Class-conditional normalized beat morphology on DS1: median (line) and interquartile interval (shading) for N, S, V and F. S beats look close to N; V beats are broad and often discordant; F beats are intermediate. The red median for V is relatively small because VEB polarity varies across patients; plotting an unsigned or all-patient median hides that heterogeneity.', cls='medium'))
    c6_parts.append(_sub('6.3', 'Errors, heterogeneity and the LBBB confounder', 'disc-errors', '''<p>Aggregate performance hides two important failure modes. The locked model makes most of its errors on two DS2 records. Record 111 contributes 113 false positives, yet contains 2,123 LBBB beats and only one annotated VEB. LBBB is a supraventricular conduction pattern with a wide QRS complex; in the AAMI convention it is N, not V. A class-weighted forest that sees wide morphology as evidence for VEB reasonably — but wrongly here — over-calls this patient's background rhythm. Record 105 contributes 101 false positives and 34 false negatives, with recall only 17.1% for its 41 VEBs. Together these two records account for 77.8% of all held-out false positives. Excluding them would make aggregate precision look excellent; keeping them is what makes the evaluation honest.</p>
<p>Conversely, performance on high-burden records is reassuring. Nine DS2 records contain at least 20 VEBs and together contribute 3,129 positives. Their aggregate sensitivity is 92.8% and precision 95.2%; the three largest-burden records (233, 200, 221) each achieve F1 above 0.96. The model is therefore not merely riding on easy records; rather, some unusual patients are outside the training distribution. This is a classic domain-shift problem and argues for patient-adaptive normalisation, LBBB-aware training, calibration, or explicit abstention when a record looks unlike the training cohort.</p>'''))
    c6_parts.append(_figure('11', 'fig10_patient_heterogeneity.png', 'Patient-level VEB sensitivity (red) and precision (teal) for held-out records with at least 20 annotated VEBs; n below each record is its VEB count. Dashed lines show pooled DS2 sensitivity (92.7%) and precision (91.4%). Record 105 is a clear outlier; nine high-burden records carry most positives.', cls='full'))
    c6_parts.append(_sub('6.4', 'Limitations and threats to validity', 'disc-limits', '''<ul>
<li><strong>Retrospective features.</strong> The rhythm set uses the next RR interval and the surrounding-template features use future beats. The current results are for offline ECG review; a streaming or causal setting needs a different feature set and validation.</li>
<li><strong>Single database and single lead.</strong> MIT-BIH contains 47 subjects from one historical cohort. Only one surface lead is used; no external centre, different acquisition hardware or multi-lead validation was performed. The result is a benchmark result, not evidence of clinical transportability.</li>
<li><strong>Nearly subject-disjoint split.</strong> DS1/DS2 are record-disjoint and follow the standard split, but records 201 and 202 belong to the same subject and lie on opposite sides. This slightly weakens the “unseen patient” interpretation for that pair.</li>
<li><strong>Coverage and end-to-end errors.</strong> Classification metrics exclude beats not detected/matched and boundary rows. End-to-end VEB recall is 90.87%, lower than the conditional 92.71%. The detector also produces flutter-related false positives in record 207; those are reported in its PPV rather than discarded.</li>
<li><strong>Narrow label scope and class weighting.</strong> This is a binary VEB versus other-heartbeat task. S and F are counted as negatives; fusion beats called VEB are counted as errors even if clinically arguable. Balanced class weights improve F1 but distort probabilities; the 0.5 threshold is not a calibrated decision threshold.</li>
<li><strong>Patient heterogeneity.</strong> A record-level bootstrap gives F1 interval 0.785–0.965. Records with LBBB or unusual morphology can fail badly. A pooled F1 should not be mistaken for a guarantee on every patient.</li>
<li><strong>Remaining statistical limitations.</strong> Three grouped folds on DS1 are a coarser selection signal than nested repeated CV; the same fold structure is shared by all candidates. Hyper-parameters were fixed after small DS1-only exploratory comparisons, not tuned by nested CV. No correction for multiple comparisons is needed for the final locked evaluation, but the CV winner's F1 can be slightly optimistic.</li>
<li><strong>No clinical validation or regulatory approval.</strong> The project is an academic course assignment. It must not be used to diagnose, triage or treat patients.</li>
</ul>'''))
    c6_parts.append(_sub('6.5', 'Reproducibility as a scientific contribution', 'disc-repro', '''<p>The pipeline is intentionally small enough to audit. Every number in this report traces to a versioned artifact in <code>results/</code>; figures are regenerated from those artifacts; the report and this documentation are built from the same repository. The deterministic seed, exact package versions, checksum manifest and split record identifiers are all recorded. A reader with the downloaded dataset can rerun the complete analysis with one command, and the test suite verifies that the published summary remains internally consistent.</p>
<p>Reproducibility does not guarantee correctness, but it changes the conversation: errors such as a leaked split, an inflated accuracy caused by imbalance, or a mismatched figure become checkable rather than hidden. For a course project, the ability to inspect the whole chain from a raw WFDB sample to a final PDF is as important as the headline F1.</p>'''))
    c6 = "\n".join(c6_parts)
    # ---------------------------------------------------------------- chapter 7
    c7 = f"""
<p>This project built and evaluated a complete, reproducible ventricular ectopic beat detector on the MIT-BIH Arrhythmia Database. A custom offline Pan–Tompkins front end detected {pct(DET['all_48']['sensitivity'],2)} of 109,494 reference heartbeats with {pct(DET['all_48']['ppv'],2)} positive predictive value across all 48 records. Zero-phase 0.5–40 Hz conditioning and −250…+450 ms beat windows produced a compact 26-dimensional representation of RR timing and QRS/T morphology, augmented by label-free, patient-adaptive distances from the surrounding local template. Using three-fold record-disjoint cross-validation on DS1, a class-balanced random forest was selected from eight pre-specified candidates. The locked model reached VEB F1 = {TEST['f1']:.4f} (95% record-bootstrap interval {BOOT.loc['f1','ci_low']:.4f}–{BOOT.loc['f1','ci_high']:.4f}), recall = {TEST['sensitivity_recall']:.4f}, precision = {TEST['precision_ppv']:.4f}, specificity = {TEST['specificity']:.4f} and PR-AUC = {TEST['pr_auc']:.4f} on 49,552 beats from 22 unseen records.</p>
<p>The answer to the research question is therefore affirmative for this benchmark, with qualifications that are part of the result: performance is conditional on QRS detection (end-to-end VEB recall {pct(TEST['end_to_end_veb_recall_vs_all_ds2_annotations'],2)}), the confidence interval is wide when patients are resampled, and two records — including a predominantly LBBB record — account for most false alarms. The comparisons also carry a practical signal-processing lesson: compact, patient-relative morphology descriptors transferred better than both RR intervals alone and the raw waveform template, at a fraction of the dimensionality.</p>
<p>Future work should proceed on four fronts. First, make the features causal or bound the look-ahead and evaluate prospective latency. Second, test multiclass hierarchical classification (normal versus ectopic, then S versus V versus fusion) and explicitly model bundle-branch-block morphology with additional leads or domain-adversarial training. Third, evaluate on independent cohorts with different devices, populations and prevalence, and report patient-level calibration and confidence intervals rather than one aggregate score. Fourth, explore cost-sensitive thresholds tied to clinical review capacity and provide trustworthy uncertainty estimates or abstention for out-of-distribution records. Until such evidence exists, this project remains a transparent benchmark and a reusable teaching example — not a clinical tool.</p>
"""
    # ---------------------------------------------------------------- refs
    refs = [
        'Association for the Advancement of Medical Instrumentation. (2012). <em>Testing and reporting performance results of cardiac rhythm and ST segment measurement algorithms</em> (ANSI/AAMI EC57:2012). AAMI.',
        'Breiman, L. (2001). Random forests. <em>Machine Learning, 45</em>(1), 5–32. https://doi.org/10.1023/A:1010933404324',
        'de Chazal, P., O’Dwyer, M., &amp; Reilly, R. B. (2004). Automatic classification of heartbeats using ECG morphology and heartbeat interval features. <em>IEEE Transactions on Biomedical Engineering, 51</em>(7), 1196–1206. https://doi.org/10.1109/TBME.2004.827359',
        'Goldberger, A. L., Amaral, L. A. N., Glass, L., Hausdorff, J. M., Ivanov, P. Ch., Mark, R. G., Mietus, J. E., Moody, G. B., Peng, C.-K., &amp; Stanley, H. E. (2000). PhysioBank, PhysioToolkit, and PhysioNet: Components of a new research resource for complex physiologic signals. <em>Circulation, 101</em>(23), e215–e220. https://doi.org/10.1161/01.CIR.101.23.e215',
        'Harris, C. R., Millman, K. J., van der Walt, S. J., Gommers, R., Virtanen, P., Cournapeau, D., Wieser, E., Taylor, J., Berg, S., Smith, N. J., Kern, R., Picus, M., Hoyer, S., van Kerkwijk, M. H., Brett, M., Haldane, A., del Río, J. F., Wiebe, M., Peterson, P., … Oliphant, T. E. (2020). Array programming with NumPy. <em>Nature, 585</em>, 357–362. https://doi.org/10.1038/s41586-020-2649-2',
        'Moody, G. B., &amp; Mark, R. G. (2001). The impact of the MIT-BIH Arrhythmia Database. <em>IEEE Engineering in Medicine and Biology Magazine, 20</em>(3), 45–50. https://doi.org/10.1109/51.932724',
        'Moody, G. B., &amp; Mark, R. G. (2005). <em>MIT-BIH Arrhythmia Database</em> (version 1.0.0) [Data set]. PhysioNet. https://doi.org/10.13026/C2F305',
        'Pan, J., &amp; Tompkins, W. J. (1985). A real-time QRS detection algorithm. <em>IEEE Transactions on Biomedical Engineering, 32</em>(3), 230–236. https://doi.org/10.1109/TBME.1985.325532',
        'Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., &amp; Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. <em>Journal of Machine Learning Research, 12</em>, 2825–2830.',
        'Virtanen, P., Gommers, R., Oliphant, T. E., Haberland, M., Reddy, T., Cournapeau, D., Burovski, E., Peterson, P., Weckesser, W., Bright, J., van der Walt, S. J., Brett, M., Wilson, J., Millman, K. J., Mayorov, N., Nelson, A. R. J., Jones, E., Kern, R., Larson, E., … Vázquez-Baeza, Y. (2020). SciPy 1.0: Fundamental algorithms for scientific computing in Python. <em>Nature Methods, 17</em>, 261–272. https://doi.org/10.1038/s41592-019-0686-2',
    ]
    refs_html = '<h1 id="references">References</h1><ol class="ref-list">' + "".join(f"<li>{r}</li>" for r in refs) + "</ol>"
    TOC_ENTRIES.append((1, "References", "references"))
    # ---------------------------------------------------------------- appendix A
    per_rows = []
    for i, r in PERREC.sort_values(['n_veb', 'record_id'], ascending=[False, True]).iterrows():
        has_v = r['n_veb'] > 0
        sens = f"{r['sensitivity']*100:.1f}%" if has_v and pd.notna(r['sensitivity']) else '—'
        f1 = f"{r['f1']:.3f}" if has_v else '—'
        prec = f"{r['precision']*100:.1f}%" if (r['tp'] + r['fp']) > 0 else '—'
        per_rows.append([
            f"<code>{r['record_id']}</code>", f"{int(r['n_veb']):,}", f"{int(r['tp']):,}", f"{int(r['fp']):,}", f"{int(r['fn']):,}", sens, f"{r['specificity']*100:.2f}%", prec, f1,
        ])
    appendix_a = (
        '<h1 id="appendix-a">Appendix A. Per-record held-out performance</h1>'
        + _table('A1', 'All 22 held-out DS2 records for the locked rf_compact model, sorted by the number of modelled VEB rows. Rows with no modelled VEB have undefined sensitivity and F1 (shown as —) and are not meaningful F1 estimates; precision is undefined when there are no positive calls and no true positives.', ['Record', 'VEB rows', 'TP', 'FP', 'FN', 'Sensitivity', 'Specificity', 'Precision', 'F1'], per_rows, cls='appendix-table allow-break', numeric=True, note='Source: results/test_per_record_metrics.csv. The 6 records with zero modelled VEB rows contribute 0 TP and some FP but have undefined sensitivity; pooled metrics in Table 7 are computed from summed counts, not by averaging these rows.')
        + '<p class="small">Pooled DS2 metrics are micro-averaged over all 49,552 rows and therefore weight each VEB equally. Per-record F1 values vary widely because of small supports; they are diagnostic, not a formal test of equal performance across patients.</p>'
    )
    TOC_ENTRIES.append((1, "Appendix A. Per-record held-out performance", "appendix-a"))
    appendix_b = (
        '<h1 id="appendix-b">Appendix B. Reproducibility, commands and artifact map</h1>'
        + '''
<p>The complete analysis can be reproduced from a clean checkout with the pinned runtime in <code>requirements.txt</code>. The only external data are the 144 checksum-verified files of MIT-BIH v1.0.0. The table below maps the major steps to commands and outputs.</p>'''
        + _table('B1', 'Commands and primary artifacts used for this report.', ['Step', 'Command / file', 'Primary output'], [
            ['Acquire data', '<code>python -m ecg_arrhythmia download</code>', '144 files in <code>data/mitdb/</code>, all SHA-256 valid'],
            ['Verify integrity', '<code>python -m ecg_arrhythmia verify</code>', '<code>144/144</code> valid, exit code 0'],
            ['Full experiment', '<code>python -m ecg_arrhythmia run</code>', '<code>results/summary.json</code>, <code>cv_results.csv</code>, <code>test_metrics.json</code>, <code>figures/</code>'],
            ['Unit / integration tests', '<code>python -m pytest -q</code>', '16 passed (synthetic signals + dataset/results consistency)'],
            ['Rebuild PDFs', '<code>python tools/build_reports.py</code>', 'the two PDFs in <code>reports/</code>'],
            ['Raw held-out predictions', '<code>results/predictions_test.csv.gz</code>', 'record, peak sample, AAMI label, true/pred class, P(VEB) for 49,552 rows'],
            ['CV OOF predictions', '<code>results/cv_oof_predictions.csv.gz</code>', 'all candidates × DS1 rows'],
            ['Full provenance', '<code>results/config_used.json</code>, <code>results/summary.json</code>', 'config, package versions, detection/feature settings, bootstrap and feature importance'],
        ], numeric=False, cls='small-table')
        + f'''
{_figure('B1', 'fig01_pipeline.png', 'The complete generated pipeline again for reference. The public repository contains the exact code and pinned dependencies used to produce every table and figure.', cls='full')}
<h2 id="appendix-b-decl">Individual work and data-use statement</h2>
<p>This is an individual course project prepared for Biomedical Signal Processing (Fall 2026), Huaqiao University. All external data, software and scientific publications are credited in the text and in <code>NOTICE.md</code>. The code, generated predictions and report source are public at <a href="{META['github_url']}">{META['github_url']}</a>. The author declares that the submitted computational work was conducted individually and that the report is not a substitute for clinical judgement.</p>
'''
    )
    TOC_ENTRIES.append((1, "Appendix B. Reproducibility, commands and artifact map", "appendix-b"))

    # Assemble chapters; entries were registered when helpers were called above.
    chapters = [
        ('1', 'Introduction', 'introduction', c1),
        ('2', 'Background and related work', 'background', c2),
        ('3', 'Dataset, labels and experimental design', 'dataset', c3),
        ('4', 'Methodology', 'methods', c4),
        ('5', 'Results', 'results', c5),
        ('6', 'Discussion', 'discussion', c6),
        ('7', 'Conclusion and future work', 'conclusion', c7),
    ]
    body_parts = []
    # Subsection helpers registered level-2 entries in order; append the
    # level-1 chapter headings around them so the contents reads naturally.
    sub_entries = [e for e in TOC_ENTRIES if e[0] == 2]
    tail_entries = [e for e in TOC_ENTRIES if e[0] == 1]
    toc_order = [(1, "Abstract", "abstract")]
    for chapter_num, chapter_title, chapter_sid, _ in chapters:
        toc_order.append((1, f"{chapter_num}. {chapter_title}", chapter_sid))
        toc_order.extend(e for e in sub_entries if e[1].startswith(chapter_num + "."))
    toc_order.extend(tail_entries)
    # Remove duplicate references if any and build the contents page now.
    toc_rows = []
    for level, title, sid in toc_order:
        num = "" if page_map is None else str(page_map.get(sid, "99"))
        toc_rows.append(
            f'<div class="toc-row l{level}"><span>{html.escape(title)}</span><span class="toc-dots"></span><span class="toc-page-num">{num}</span></div>'
        )
    contents = (
        '<section id="contents"><div class="toc-title">Contents</div>'
        + "".join(toc_rows)
        + '<div class="toc-note">Page numbers refer to the printed footer of this document. The cover is unnumbered. Main sections begin on a new page. Source files, commands and complete metric definitions are in the public repository and the companion Code Documentation / README PDF.</div></section>'
    )
    body_parts.append(abstract)
    body_parts.append(contents)
    body_parts.append('<div class="page-break"></div>')
    for num, title, sid, content in chapters:
        body_parts.append(f'<section class="chapter" id="{sid}"><h1 id="{sid}">{num}. {esc(title)}</h1>{content}</section>')
    body_parts.append(f'<section class="chapter" id="references-section">{refs_html}</section>')
    body_parts.append(f'<section class="chapter newpage" id="appendix-a-section">{appendix_a}</section>')
    body_parts.append(f'<section class="chapter newpage" id="appendix-b-section">{appendix_b}</section>')

    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{esc(META['report_title'])} — Course Design Report</title><style>{REPORT_CSS}</style></head>
<body>{''.join(body_parts)}</body></html>""", toc_order


def build_report_pdf() -> tuple[Path, dict[str, int]]:
    # Pass 1: assemble (this registers TOC entries), render draft.
    html_draft, entries = build_report_html(page_map=None)
    draft_pdf = render_pdf(html_draft, "report_body_draft", kind="report", numbered=True)
    page_map = find_heading_pages(draft_pdf, entries)
    missing = [sid for _, _, sid in entries if sid not in page_map]
    if missing:
        raise RuntimeError(f"Could not resolve table-of-contents pages for: {missing}")
    # Pass 2: rebuild with page numbers; re-render final body.
    html_final, entries2 = build_report_html(page_map=page_map)
    # The chapter helpers register a deterministic list each time.
    body_pdf = render_pdf(html_final, "report_body_final", kind="report", numbered=True)
    cover_pdf = render_pdf(cover_html("report"), "report_cover", kind="report", numbered=False)
    REPORTS.mkdir(exist_ok=True)
    out = REPORTS / "Course_Project_Report.pdf"
    writer = PdfWriter()
    writer.append(str(cover_pdf))
    writer.append(str(body_pdf))
    writer.add_metadata(
        {
            "/Title": f"{META['report_title']}: {META['report_subtitle']}",
            "/Author": META["student_name"],
            "/Subject": "Biomedical Signal Processing — Course Design Report, Fall 2026, Huaqiao University",
            "/Keywords": "MIT-BIH; ECG; ventricular ectopic beats; Pan–Tompkins; random forest; inter-patient; reproducibility",
            "/Creator": "tools/build_reports.py (Playwright/Chrome + pypdf)",
        }
    )
    # Add simple PDF outline for every level-1 entry; merged index = body page + 1.
    for level, title, sid in entries:
        if level == 1 and sid in page_map:
            writer.add_outline_item(title, page_map[sid])  # page index: cover is page 0, body page 1 has index 1
    with open(out, "wb") as f:
        writer.write(f)
    return out, page_map


def validate_pdfs(report_path: Path, readme_path: Path, page_map: dict[str, int]) -> None:
    for path in (report_path, readme_path):
        reader = PdfReader(str(path))
        assert len(reader.pages) >= 8, f"{path.name}: unexpectedly few pages ({len(reader.pages)})"
        text = "\n".join((page.extract_text() or "") for page in reader.pages)
        assert len(text) > 15000, f"{path.name}: too little extractable text"
        for marker in ("{{TOC_PLACEHOLDER}}", "{{PAGE"):
            assert marker not in text, f"{path.name}: unreplaced token {marker}"
        print(f"  {path.name}: {len(reader.pages)} pages, {path.stat().st_size/1e6:.2f} MB, {len(text):,} extracted characters")
    r = PdfReader(str(report_path))
    alltext = "\n".join((page.extract_text() or "") for page in r.pages)
    for must in ("Abstract", "1. Introduction", "4. Methodology", "5. Results", "7. Conclusion", "References", "Appendix A"):
        assert must in alltext, f"report missing section marker: {must}"
    if META["student_id"]:
        print("  note: cover Student ID is the configured placeholder/text:", META["student_id"])
    print("  validation checks passed")


def main() -> int:
    global TOC_ENTRIES
    BUILD.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    try:
        print("Building code documentation / README PDF ...", flush=True)
        readme_path = build_readme_pdf()
        print("Building course design report PDF ...", flush=True)
        report_path, page_map = build_report_pdf()
        (BUILD / "report_toc_pages.json").write_text(json.dumps(page_map, indent=2), encoding="utf-8")
        print("Validating PDFs ...", flush=True)
        validate_pdfs(report_path, readme_path, page_map)
        print("Done.")
        print(" ", report_path)
        print(" ", readme_path)
        return 0
    finally:
        _stop_browser()


if __name__ == "__main__":
    raise SystemExit(main())

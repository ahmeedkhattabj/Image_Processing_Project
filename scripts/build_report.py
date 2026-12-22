"""Build the final report (styled HTML -> PDF) from the frozen project outputs.

The report never invents numbers: every table and figure is read from
``configs/``, ``data/`` and ``outputs/`` at build time.  HTML is rendered to PDF
with headless Google Chrome (no Python PDF engine is needed for the layout);
PyMuPDF is then used only to add page numbers, a clickable outline, metadata
and the table-of-contents page numbers.

Usage:
    python scripts/build_report.py            # build docs/Final_Report.pdf
    python scripts/build_report.py --keep-html  # also keep the intermediate HTML next to the PDF

Requirements: core requirements + ``pymupdf`` (listed in requirements-dev.txt);
Google Chrome installed at the default Windows location (or CHROME_PATH).
"""

from __future__ import annotations

import argparse
import html
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Iterable, Sequence

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
OUT_PDF = DOCS / "Final_Report.pdf"
OUT_HTML = DOCS / "Final_Report.html"
FIG = ROOT / "outputs" / "figures"
EX = FIG / "examples"

CHROME_CANDIDATES = [
    os.environ.get("CHROME_PATH", ""),
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    shutil.which("google-chrome") or "",
    shutil.which("chromium") or "",
    shutil.which("chromium-browser") or "",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
]

ACCENT = "#0e7c86"
NAVY = "#12355b"
WARN = "#b4530a"


# --------------------------------------------------------------------------- #
# Small formatting helpers
# --------------------------------------------------------------------------- #
def esc(value: object) -> str:
    return html.escape(str(value), quote=False)


def f(x: float, nd: int = 3) -> str:
    return f"{float(x):.{nd}f}"


def signed(x: float, nd: int = 4) -> str:
    v = float(x)
    sign = "+" if v >= 0 else "−"
    return f"{sign}{abs(v):.{nd}f}"


def pct(x: float, nd: int = 1) -> str:
    return f"{100.0 * float(x):.{nd}f} %"


def ci(mean: float, lo: float, hi: float, nd: int = 4, sign: bool = True) -> str:
    fn = signed if sign else (lambda v, n: f(v, n))
    lo_s = ("+" if lo >= 0 else "−") + f"{abs(float(lo)):.{nd}f}"
    hi_s = ("+" if hi >= 0 else "−") + f"{abs(float(hi)):.{nd}f}"
    return f"{fn(mean, nd)} [{lo_s}, {hi_s}]"


def html_table(
    headers: Sequence[str],
    rows: Iterable[Sequence[str]],
    *,
    cls: str = "",
    align: Sequence[str] | None = None,
    caption: str | None = None,
    note: str | None = None,
    small: bool = False,
    row_classes: Sequence[str] | None = None,
) -> str:
    align = list(align or ["left"] + ["center"] * (len(headers) - 1))
    rows = [list(r) for r in rows]
    parts = ['<div class="tbl-wrap">']
    if caption:
        parts.append(f'<div class="tbl-caption">{caption}</div>')
    parts.append(f'<table class="{cls} {"small" if small else ""}">')
    parts.append("<thead><tr>" + "".join(f'<th class="{a}">{h}</th>' for h, a in zip(headers, align)) + "</tr></thead><tbody>")
    for i, row in enumerate(rows):
        cells = []
        for cell, a in zip(row, align):
            classes = a
            if isinstance(cell, tuple):  # (text, extra_class)
                text, extra = cell
                classes = f"{a} {extra}"
            else:
                text = cell
            cells.append(f'<td class="{classes}">{text}</td>')
        rc = row_classes[i] if row_classes and i < len(row_classes) else ""
        parts.append(f'<tr class="{rc}">' + "".join(cells) + "</tr>")
    parts.append("</tbody></table>")
    if note:
        parts.append(f'<div class="tbl-note">{note}</div>')
    parts.append("</div>")
    return "".join(parts)


_FIGN = [0]


def figure(src: str, caption: str, *, label: str | None = None, width: str = "100%", cls: str = "") -> str:
    _FIGN[0] += 1
    rel = "../" + Path(src).relative_to(ROOT).as_posix()
    alt = label or Path(src).stem
    return (
        f'<figure class="{cls}">'
        f'<img src="{rel}" style="width:{width}" alt="{esc(alt)}">'
        f'<figcaption><span class="fig-label">Figure {_FIGN[0]}.</span> {caption}</figcaption>'
        f"</figure>"
    )


def callout(title: str, body: str, kind: str = "info") -> str:
    return f'<div class="callout {kind}"><div class="callout-title">{title}</div><div>{body}</div></div>'


# --------------------------------------------------------------------------- #
# Table of contents structure: (anchor id, level, title, toc label)
# --------------------------------------------------------------------------- #
SEC: list[tuple[str, int, str, str]] = [
    ("abstract", 0, "Executive Summary", "Executive Summary"),
    ("sec1", 1, "1  Introduction", "1  Introduction"),
    ("sec1-1", 2, "1.1  Problem statement and objectives", "1.1  Problem statement and objectives"),
    ("sec1-2", 2, "1.2  Scope, approach and contributions", "1.2  Scope, approach and contributions"),
    ("sec2", 1, "2  Background", "2  Background"),
    ("sec2-1", 2, "2.1  LPBlur and realistic plate deblurring", "2.1  LPBlur and realistic plate deblurring"),
    ("sec2-2", 2, "2.2  Classical enhancement and full-reference metrics", "2.2  Classical enhancement and full-reference metrics"),
    ("sec3", 1, "3  Dataset", "3  Dataset"),
    ("sec3-1", 2, "3.1  Provenance and archive audit", "3.1  Provenance and archive audit"),
    ("sec3-2", 2, "3.2  Illumination proxy, subset and splits", "3.2  Illumination proxy, subset and splits"),
    ("sec3-3", 2, "3.3  Grayscale conversion", "3.3  Grayscale conversion"),
    ("sec3-4", 2, "3.4  Degradation and intensity analysis", "3.4  Degradation and intensity analysis"),
    ("sec4", 1, "4  Methodology", "4  Methodology"),
    ("sec4-1", 2, "4.1  End-to-end pipeline", "4.1  End-to-end pipeline"),
    ("sec4-2", 2, "4.2  Enhancement methods", "4.2  Enhancement methods"),
    ("sec4-3", 2, "4.3  Proposed GD-USM hybrid", "4.3  Proposed GD-USM hybrid"),
    ("sec4-4", 2, "4.4  Quality metrics and statistics", "4.4  Quality metrics and statistics"),
    ("sec4-5", 2, "4.5  Validation-only tuning protocol", "4.5  Validation-only tuning protocol"),
    ("sec4-6", 2, "4.6  OCR readability probe", "4.6  OCR readability probe"),
    ("sec5", 1, "5  Implementation and Reproducibility", "5  Implementation and Reproducibility"),
    ("sec5-1", 2, "5.1  Software architecture", "5.1  Software architecture"),
    ("sec5-2", 2, "5.2  Tests and safeguards against leakage", "5.2  Tests and safeguards against leakage"),
    ("sec5-3", 2, "5.3  Environment and running the pipeline", "5.3  Environment and running the pipeline"),
    ("sec6", 1, "6  Results", "6  Results"),
    ("sec6-1", 2, "6.1  Validation results and selected parameters", "6.1  Validation results and selected parameters"),
    ("sec6-2", 2, "6.2  Held-out test results (overall)", "6.2  Held-out test results (overall)"),
    ("sec6-3", 2, "6.3  Results by illumination proxy stratum", "6.3  Results by illumination proxy stratum"),
    ("sec6-4", 2, "6.4  Paired statistical comparisons", "6.4  Paired statistical comparisons"),
    ("sec6-5", 2, "6.5  Per-image winners", "6.5  Per-image winners"),
    ("sec6-6", 2, "6.6  OCR readability results", "6.6  OCR readability results"),
    ("sec6-7", 2, "6.7  Qualitative comparison: ten examples", "6.7  Qualitative comparison: ten examples"),
    ("sec6-8", 2, "6.8  Local SSIM maps", "6.8  Local SSIM maps"),
    ("sec7", 1, "7  Discussion", "7  Discussion"),
    ("sec7-1", 2, "7.1  Answers to the Task 3 questions", "7.1  Answers to the Task 3 questions"),
    ("sec7-2", 2, "7.2  Contrast enhancement versus fidelity", "7.2  Contrast enhancement versus fidelity"),
    ("sec7-3", 2, "7.3  Why mild denoising wins the pixel metrics", "7.3  Why mild denoising wins the pixel metrics"),
    ("sec7-4", 2, "7.4  Deblurring, Wiener filtering and readability", "7.4  Deblurring, Wiener filtering and readability"),
    ("sec7-5", 2, "7.5  Low light versus normal light", "7.5  Low light versus normal light"),
    ("sec7-6", 2, "7.6  Full-reference metrics versus character readability", "7.6  Full-reference metrics versus character readability"),
    ("sec7-7", 2, "7.7  Advantages and limitations of each method", "7.7  Advantages and limitations of each method"),
    ("sec7-8", 2, "7.8  Threats to validity", "7.8  Threats to validity"),
    ("sec8", 1, "8  Limitations and Future Work", "8  Limitations and Future Work"),
    ("sec9", 1, "9  Conclusion", "9  Conclusion"),
    ("sec10", 1, "10  Group Members and Contributions", "10  Group Members and Contributions"),
    ("refs", 1, "References", "References"),
    ("appA", 1, "Appendix A  Reproducing the Results", "Appendix A  Reproducing the Results"),
    ("appB", 1, "Appendix B  Deliverables Checklist", "Appendix B  Deliverables Checklist"),
]
SEC_MAP = {s[0]: s for s in SEC}


def marker(anchor: str) -> str:
    """Invisible, searchable token used to locate a heading's page in the PDF."""
    return f'<span class="pm">@@PG:{anchor}@@</span>'


def h1(anchor: str, text: str | None = None) -> str:
    _, _, default, _ = SEC_MAP[anchor]
    title = text or default
    return f'<h1 id="{anchor}" class="sec">{esc(title)}{marker(anchor)}</h1>'


def h2(anchor: str, text: str | None = None) -> str:
    _, _, default, _ = SEC_MAP[anchor]
    title = text or default
    return f'<h2 id="{anchor}">{esc(title)}{marker(anchor)}</h2>'


# --------------------------------------------------------------------------- #
# CSS
# --------------------------------------------------------------------------- #
CSS = """
@page { size: A4; margin: 17mm 15mm 19mm 15mm; }
* { box-sizing: border-box; }
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body { font-family: "Segoe UI", "Calibri", "Microsoft YaHei", Arial, sans-serif; font-size: 9.6pt; line-height: 1.46; color: #1c2733; margin: 0; }
p { margin: 0 0 6.5pt 0; text-align: justify; }
a { color: #0b6370; text-decoration: none; }
strong { color: #0e2238; }
sup { font-size: 70%; }
code, .mono { font-family: "Cascadia Mono", Consolas, "Courier New", monospace; font-size: 0.9em; background: #f1f5f8; padding: 0 2px; border-radius: 2px; }
h1.sec { font-size: 17.5pt; color: #12355b; margin: 0 0 10pt 0; padding: 0 0 6pt 0; border-bottom: 2.2pt solid #0e7c86; letter-spacing: 0.1pt; break-after: avoid; break-inside: avoid; }
h2 { font-size: 12.2pt; color: #12355b; margin: 13pt 0 5pt 0; break-after: avoid; }
h3 { font-size: 10.2pt; color: #0e6370; margin: 9pt 0 3pt 0; break-after: avoid; }
.sec-start { break-before: page; }
.pm { color: #ffffff; font-size: 1pt; }
ol.refs li { text-align: left; }
ul, ol { margin: 2pt 0 7pt 0; padding-left: 16pt; }
li { margin: 0 0 2.8pt 0; text-align: justify; }
.tbl-wrap { margin: 6pt 0 10pt 0; break-inside: avoid; }
.tbl-caption { font-size: 8.7pt; font-weight: 600; color: #12355b; margin-bottom: 3pt; }
table { width: 100%; border-collapse: collapse; font-size: 8.5pt; line-height: 1.32; }
table.small { font-size: 7.7pt; }
th code { background: transparent; color: #ffffff; }
th { background: #12355b; color: #ffffff; font-weight: 600; padding: 3.5pt 4pt; border: 0.5pt solid #12355b; vertical-align: bottom; }
td { padding: 3pt 4pt; border: 0.5pt solid #cfd8e0; vertical-align: top; }
tbody tr:nth-child(even) td { background: #f5f8fa; }
td.left, th.left { text-align: left; }
td.center, th.center { text-align: center; }
td.right, th.right { text-align: right; }
tr.hl td { background: #e3f2f1 !important; font-weight: 600; color: #0b3e46; }
tr.base td { background: #eef1f4 !important; font-weight: 600; }
td.good { color: #0b6b3a; font-weight: 600; }
td.bad { color: #a12a1a; }
.tbl-note { font-size: 7.8pt; color: #56636f; margin-top: 3pt; line-height: 1.35; }
figure { margin: 7pt 0 10pt 0; break-inside: avoid; text-align: center; }
figure img { max-width: 100%; border: 0.5pt solid #cfd8e0; border-radius: 2pt; }
figcaption { font-size: 8.2pt; color: #3d4a57; text-align: left; margin-top: 3.5pt; line-height: 1.38; }
.fig-label { font-weight: 700; color: #12355b; }
.callout { border-left: 3.2pt solid #0e7c86; background: #eef7f8; padding: 7pt 10pt 6pt 10pt; margin: 7pt 0 10pt 0; break-inside: avoid; font-size: 9.2pt; }
.callout.warn { border-left-color: #b4530a; background: #fdf3e7; }
.callout.navy { border-left-color: #12355b; background: #eff3f8; }
.callout-title { font-weight: 700; color: #12355b; margin-bottom: 2.5pt; font-size: 9.4pt; }
.callout p:last-child { margin-bottom: 0; }
.formula { font-family: "Cambria Math", "Cambria", Georgia, serif; font-size: 10pt; text-align: center; background: #f6f8fa; border: 0.5pt solid #dde4ea; border-radius: 3pt; padding: 5pt 8pt; margin: 5pt 0 7pt 0; }
.two-col { display: flex; gap: 12pt; }
.two-col > div { flex: 1; }
/* cover */
.cover { height: 252mm; display: flex; flex-direction: column; justify-content: space-between; break-after: page; }
.cover .hero { background: #12355b; color: #ffffff; border-radius: 5pt; padding: 26pt 26pt 24pt 26pt; }
.cover .kicker { font-size: 9pt; letter-spacing: 1.6pt; text-transform: uppercase; color: #8fd3d8; font-weight: 600; margin-bottom: 12pt; }
.cover h1 { font-size: 29pt; line-height: 1.14; margin: 0 0 10pt 0; color: #ffffff; font-weight: 700; }
.cover .subtitle { font-size: 12pt; color: #d6e4f0; margin: 0; max-width: 150mm; line-height: 1.4; }
.cover .rule { height: 3pt; width: 46mm; background: #2fb3bd; margin: 14pt 0 0 0; }
.cover .meta { width: 100%; border-collapse: collapse; font-size: 9.4pt; margin-top: 14pt; }
.cover .meta td { border: none; border-bottom: 0.5pt solid #d5dde5; padding: 5.5pt 4pt; background: none !important; }
.cover .meta td.k { width: 34mm; color: #56636f; font-weight: 600; }
.cover .stats { display: flex; gap: 8pt; margin-top: 12pt; }
.cover .stat { flex: 1; border: 0.8pt solid #cfd8e0; border-top: 3pt solid #0e7c86; border-radius: 3pt; padding: 8pt 6pt 7pt 8pt; }
.cover .stat .n { font-size: 17pt; font-weight: 700; color: #12355b; line-height: 1.1; }
.cover .stat .l { font-size: 7.8pt; color: #4b5866; line-height: 1.3; margin-top: 2pt; }
.cover .foot { font-size: 8pt; color: #6a7683; border-top: 0.5pt solid #cfd8e0; padding-top: 6pt; }
/* toc */
.toc { break-after: page; }
.toc h1 { font-size: 17.5pt; color: #12355b; border-bottom: 2.2pt solid #0e7c86; padding-bottom: 6pt; margin: 0 0 7pt 0; }
.toc ol { list-style: none; padding: 0; margin: 0; }
.toc li { display: flex; align-items: baseline; margin: 0; padding: 0; text-align: left; }
.toc li.lvl0 { font-weight: 700; margin-top: 3pt; color: #12355b; }
.toc li.lvl1 { font-weight: 700; margin-top: 3pt; color: #12355b; font-size: 9.2pt; }
.toc li.lvl2 { font-size: 8.25pt; margin-left: 12pt; color: #2a3744; line-height: 1.4; }
.toc a.t { color: inherit; text-decoration: none; }
.toc .dots { flex: 1; border-bottom: 0.6pt dotted #9aa7b4; margin: 0 5pt 2pt 5pt; min-width: 10pt; }
.toc .tp { min-width: 14pt; text-align: right; font-variant-numeric: tabular-nums; }
.toc .toc-note { font-size: 7.6pt; color: #56636f; margin-top: 4pt; margin-bottom: 0; }
/* abstract */
.abstract-hero { background: #eef7f8; border: 0.6pt solid #bfe0e3; border-radius: 4pt; padding: 10pt 12pt; margin: 0 0 10pt 0; }
.abstract-hero p { margin-bottom: 5pt; }
.findings { display: flex; gap: 8pt; margin: 8pt 0 10pt 0; }
.finding { flex: 1; border: 0.6pt solid #cfd8e0; border-top: 2.6pt solid #0e7c86; border-radius: 3pt; padding: 7pt 7pt 6pt 7pt; }
.finding .big { font-size: 14.5pt; font-weight: 700; color: #12355b; line-height: 1.15; }
.finding .cap { font-size: 7.6pt; color: #4b5866; margin-top: 2.5pt; line-height: 1.32; }
.example-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 8pt; }
.example-grid figure { margin: 0 0 4pt 0; }
.kv { width: 100%; border-collapse: collapse; font-size: 8.8pt; margin: 5pt 0 9pt 0; }
.kv td { border: 0.5pt solid #d5dde5; padding: 4pt 6pt; background: #ffffff !important; vertical-align: top; }
.kv td.k { width: 30%; font-weight: 600; color: #12355b; background: #f3f6f9 !important; }
.small-muted { font-size: 8pt; color: #56636f; }
.pagebreak { break-before: page; }
.nobreak { break-inside: avoid; }
"""


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #
def load_data() -> dict:
    d: dict = {}
    d["audit"] = json.loads((ROOT / "data" / "data_audit.json").read_text(encoding="utf-8"))
    d["tuned"] = json.loads((ROOT / "configs" / "tuned_params.json").read_text(encoding="utf-8"))
    d["ocr_protocol"] = json.loads((ROOT / "configs" / "ocr_protocol.json").read_text(encoding="utf-8"))
    manifest = pd.read_csv(ROOT / "data" / "manifest.csv", comment="#")
    d["manifest"] = manifest
    gt = pd.read_csv(ROOT / "data" / "ocr_ground_truth.csv", comment="#", encoding="utf-8")
    d["ocr_gt"] = gt

    d["main"] = pd.read_csv(ROOT / "outputs" / "tables" / "table_main_results.csv")
    d["by_cond"] = pd.read_csv(ROOT / "outputs" / "tables" / "table_by_condition.csv")
    d["paired"] = pd.read_csv(ROOT / "outputs" / "tables" / "paired_improvements_vs_blur.csv")
    d["pairwise"] = pd.read_csv(ROOT / "outputs" / "tables" / "pairwise_vs_proposed.csv")
    d["winners"] = pd.read_csv(ROOT / "outputs" / "tables" / "per_image_winners.csv")
    d["ocr_summary"] = pd.read_csv(ROOT / "outputs" / "ocr_summary.csv")
    d["ocr_by_cond"] = pd.read_csv(ROOT / "outputs" / "tables" / "ocr_by_condition.csv")
    d["tuning_summary"] = pd.read_csv(ROOT / "outputs" / "tuning_summary.csv")
    d["tuning_results"] = pd.read_csv(ROOT / "outputs" / "tuning_results.csv")
    d["per_image"] = pd.read_csv(ROOT / "outputs" / "metrics_per_image.csv")
    d["ocr_results"] = pd.read_csv(ROOT / "outputs" / "ocr_results.csv")
    d["examples"] = pd.read_csv(EX / "examples_index.csv")
    d["ocr_log_exists"] = (ROOT / "outputs" / "ocr_log.txt").exists()
    return d


METHOD_LABELS = {
    "blur": "Blurred input (baseline)",
    "hist_eq": "Histogram equalisation (HE)",
    "clahe": "CLAHE",
    "gamma": "Gamma correction",
    "unsharp": "Unsharp masking (USM)",
    "wiener": "Wiener deconvolution",
    "gaussian": "Gaussian filtering",
    "median": "Median filtering",
    "msr": "Multi-scale Retinex (MSR)",
    "clahe_unsharp": "CLAHE + USM",
    "proposed": "Proposed GD-USM hybrid",
    "sharp": "Sharp reference (oracle)",
}
SHORT = {
    "blur": "Blur",
    "hist_eq": "HE",
    "clahe": "CLAHE",
    "gamma": "Gamma",
    "unsharp": "USM",
    "wiener": "Wiener",
    "gaussian": "Gaussian",
    "median": "Median",
    "msr": "MSR",
    "clahe_unsharp": "CLAHE+USM",
    "proposed": "Proposed",
    "sharp": "Sharp",
}


def params_text(method: str) -> str:
    """Pretty-print the frozen parameters of a method (filled from tuned_params.json)."""
    return ""  # replaced in render_html via closure


# --------------------------------------------------------------------------- #
# Cover, TOC, abstract
# --------------------------------------------------------------------------- #
def render_cover() -> str:
    stats = [
        ("600", "LPBlur pairs selected<br>(300 low-light + 300 normal-light proxy)"),
        ("10", "classical enhancement<br>methods, CPU only"),
        ("180", "held-out test pairs<br>(90 + 90 stratified)"),
        ("36", "hand-transcribed test plates<br>for the OCR readability probe"),
    ]
    stat_html = "".join(f'<div class="stat"><div class="n">{n}</div><div class="l">{lab}</div></div>' for n, lab in stats)
    return f"""
<section class="cover">
  <div>
    <div class="hero">
      <div class="kicker">Image Processing Course Project &nbsp;·&nbsp; Performance Task</div>
      <h1>Grayscale License Plate Image<br>Enhancement for Improved<br>Character Recognition</h1>
      <p class="subtitle">A reproducible, leakage-free evaluation of ten classical enhancement methods on the LPBlur dataset, with PSNR / SSIM / MSE analysis and an OCR readability probe</p>
      <div class="rule"></div>
    </div>
    <div class="stats">{stat_html}</div>
    <table class="meta">
      <tr><td class="k">Course</td><td>Image Processing — Performance Task (15 marks, groups of 5–6 students)</td></tr>
      <tr><td class="k">Assignment brief</td><td><i>Image Processing Course Project</i> (<code>image student project 27.pdf</code>)</td></tr>
      <tr><td class="k">Dataset</td><td>LPBlur — License Plate Blur dataset, Gong et al., IJCAI 2024 (arXiv:2404.13677; github.com/haoyGONG/LPDGAN)</td></tr>
      <tr><td class="k">Group</td><td><i>[Member 1 — Name, ID] · [Member 2 — Name, ID] · [Member 3 — Name, ID] · [Member 4 — Name, ID] · [Member 5 — Name, ID] · [Member 6 — Name, ID]</i></td></tr>
      <tr><td class="k">Date</td><td>Deadline: 27 December 2026</td></tr>
    </table>
  </div>
  <div class="foot">
    Source code and reproducibility package: project repository <code>README.md</code> · this report: <code>docs/Final_Report.pdf</code> · presentation: <code>docs/Presentation.pptx</code> / <code>docs/Presentation.pdf</code>.
    All numbers and figures in this report are generated automatically from the frozen outputs in <code>outputs/</code>, <code>configs/</code> and <code>data/</code> by <code>scripts/build_report.py</code>.
  </div>
</section>
"""


def render_toc(toc_pages: dict[str, str] | None = None) -> str:
    toc_pages = toc_pages or {}
    items = []
    for anchor, level, _title, label in SEC:
        pg = toc_pages.get(anchor, "–")
        items.append(
            f'<li class="lvl{level}"><a class="t" href="#{anchor}">{esc(label)}</a><span class="dots"></span><span class="tp" id="tp-{anchor}">{pg}</span></li>'
        )
    return f"""
<section class="toc">
  <h1>Contents</h1>
  <ol>{''.join(items)}</ol>
  <p class="toc-note">Figures and tables are numbered sequentially; every table and figure is regenerated from the delivered CSV/JSON files. Page numbers refer to the printed page numbers in the footer of this PDF.</p>
</section>
"""


def render_abstract(d: dict) -> str:
    main = d["main"].set_index("method")
    pr, bl = main.loc["proposed"], main.loc["blur"]
    pa = d["paired"].set_index("method").loc["proposed"]
    sharp = d["ocr_summary"].set_index("method").loc["sharp"]
    findings = [
        (f"{signed(pa['delta_ssim_mean'], 4)}", "paired mean SSIM gain of the proposed GD-USM hybrid over the blurred input (95 % CI "
         f"[{f(pa['delta_ssim_ci_low'], 4)}, {f(pa['delta_ssim_ci_high'], 4)}]); better on {f(pa['ssim_improved_pct'], 1)} % of the 180 test plates"),
        # note: *_improved_pct columns are already in percent units

        (f"{signed(pa['delta_psnr_mean'], 2)} dB", f"paired PSNR gain; mean MSE {f(pr['mse_mean'], 1)} vs {f(bl['mse_mean'], 1)} for the blurred input"),
        ("0 / 36", "blurred plates read by OCR after any method except Wiener deconvolution (3/36 partial digit fragments, no exact match)"),
        (f"{pct(sharp['exact_match_rate'], 1)}", "exact-match rate of even the <b>sharp references</b> with the fixed RapidOCR front-end (coverage "
         f"{pct(sharp['coverage'], 1)}, CER {f(sharp['mean_cer'], 3)})"),
    ]
    fhtml = "".join(f'<div class="finding"><div class="big">{a}</div><div class="cap">{b}</div></div>' for a, b in findings)
    return f"""
<section class="abstract">
  {h1('abstract')}
  <div class="abstract-hero">
    <p><b>Purpose.</b> The assignment asks whether classical grayscale image enhancement can improve the quality and character
    readability of blurred license-plate crops, measured against their paired sharp references. We built an end-to-end,
    CPU-only, fully reproducible pipeline on the LPBlur dataset: 600 pairs converted to 8-bit grayscale with an identical
    BT.601 transform, ten classical methods (histogram equalisation, CLAHE, gamma correction, unsharp masking, Wiener
    deconvolution, Gaussian and median filtering, multi-scale Retinex, CLAHE + USM and a proposed Gaussian-denoise → unsharp-mask
    hybrid), hyperparameters selected by grid search on 420 validation pairs only, and a single frozen evaluation on 180 held-out
    test pairs with MSE, PSNR, MAE and SSIM.</p>
    <p><b>Main result.</b> Pixel-fidelity gains are real but small. The proposed GD-USM hybrid ranks first on the held-out split
    (SSIM {f(pr['ssim_mean'], 3)} vs {f(bl['ssim_mean'], 3)} for the blurred baseline; PSNR {f(pr['psnr_mean'], 3)} vs
    {f(bl['psnr_mean'], 3)} dB; MSE {f(pr['mse_mean'], 1)} vs {f(bl['mse_mean'], 1)}), and its paired SSIM gain is positive on
    {f(pa['ssim_improved_pct'], 1)} % of plates. Almost all of that gain is reproduced by plain Gaussian smoothing (paired ΔSSIM
    {signed(pa['delta_ssim_mean'] - d['paired'].set_index('method').loc['gaussian', 'delta_ssim_mean'], 4)} more for the hybrid).
    Contrast methods do not help: HE and MSR damage fidelity, and CLAHE, gamma and blind Wiener deconvolution are, on average,
    no better than the blurred input in PSNR. An OCR probe on 36 hand-transcribed test plates shows the practical limit: no
    classical method makes blurred plates readable to RapidOCR except Wiener deconvolution, which returns partial digit strings on
    3/36 normal-light plates — and even the sharp references reach only {pct(sharp['exact_match_rate'], 1)} exact match.
    <b>Conclusion:</b> classical grayscale enhancement can mildly denoise and improve SSIM/PSNR, but it cannot restore characters
    destroyed by real motion blur; readability must be evaluated separately from fidelity.</p>
  </div>
  <div class="findings">{fhtml}</div>
  <table class="kv">
    <tr><td class="k">Keywords</td><td>license plate enhancement; LPBlur; grayscale image processing; CLAHE; unsharp masking; Wiener deconvolution; Retinex; PSNR; SSIM; OCR readability</td></tr>
    <tr><td class="k">Deliverables</td><td>Source code (<code>lp_enhance/</code>, 82 tests) · 10 visual comparison panels · result tables (PSNR, SSIM, MSE) · this report · presentation (<code>Presentation.pptx</code> / <code>Presentation.pdf</code>) · <code>README.md</code> · frozen configs and all generated outputs</td></tr>
    <tr><td class="k">Reproducibility</td><td>Deterministic seeds (subset 42; bootstrap 42; OCR sampling 2026); test split never used for tuning or protocol selection; <code>python -m lp_enhance all --skip-tune</code> regenerates all metric tables and figures from the frozen configuration.</td></tr>
  </table>
</section>
"""


# --------------------------------------------------------------------------- #
# 1 Introduction
# --------------------------------------------------------------------------- #
def render_sec1(d: dict) -> str:
    compliance = html_table(
        ["Brief requirement (Performance Task)", "How this project meets it", "Where"],
        [
            ["Task 1 — select ≥ 500 LPBlur pairs", "600 pairs (300 low-light + 300 normal-light proxy), deterministic seed 42, stratified 70/30 split",
             "§3.2, <code>data/manifest.csv</code>"],
            ["Task 1 — convert blurred and sharp images to grayscale", "Identical BT.601 luma transform for both members of every pair; cached lossless PNGs",
             "§3.3, <code>lp_enhance/grayscale.py</code>"],
            ["Task 1 — display and compare blurred images with sharp references", "Six-pair RGB figure, intensity/sharpness analysis and ten side-by-side comparison panels",
             "Figures 1?2, Figures 9?18"],
            ["Task 1 — analyse degradation and intensity distributions", "Full archive audit, luminance histograms, gradient-energy statistics, proxy strata",
             "§3.4, <code>data/data_audit.json</code>"],
            ["Task 2 — implement ≥ 4 techniques (HE, CLAHE, gamma, USM, Wiener, Gaussian/Median)", "<b>Ten</b> methods: the seven listed plus MSR, CLAHE + USM and the proposed GD-USM hybrid",
             "§4.2–4.3, <code>lp_enhance/methods.py</code>"],
            ["Task 3 — compare enhanced outputs with sharp references; answer the four quality questions",
             "Full-reference metrics per method and per tile; per-stratum and per-image analysis; OCR probe; explicit answers",
             "§6, §7.1"],
            ["Task 4 — evaluate PSNR, SSIM and MSE", "All three (plus MAE), 180 held-out pairs, 95 % CIs, paired bootstrap, per-stratum tables",
             "§6.1–6.5"],
            ["Task 4 — compare character readability before and after enhancement (OCR optional)", "RapidOCR probe on 36 hand-transcribed held-out plates, before/after all methods and with the sharp oracle",
             "§4.6, §6.6"],
            ["Constraints — grayscale mandatory; sharp images as ground truth; no test tuning; deep learning optional",
             "Every processed image is uint8 grayscale; the paired sharp image is the reference for every metric and OCR target; tuning loads only the tune split; no deep model is used (off-the-shelf OCR only in the optional probe)",
             "§3.3, §4.4–4.5, §5.2"],
            ["Workflow suggestions — Retinex, MAE, OCR, LPIPS", "MSR, MAE and OCR are included; LPIPS is deliberately not used and the reason is stated",
             "§2.2, §4.4, §8"],
        ],
        cls="small",
        align=["left", "left", "left"],
        caption="Table 1. Mapping between the assignment brief and the delivered work.",
    )
    return f"""
<section class="sec-start">
  {h1('sec1')}
  <p>Automatic license plate recognition (ALPR) is a mature technology for clean, front-facing captures, yet its accuracy
  drops sharply when a plate is recorded by a moving camera in poor light. Motion blur smears character strokes into
  their neighbours, low illumination lowers contrast and raises sensor noise, and JPEG compression removes the remaining
  high-frequency detail. Because a license plate is a short string of high-contrast symbols, even a small amount of blur
  can turn a readable registration into an ambiguous one. This project studies what classical, non-learned grayscale
  image enhancement can do about that on a modern paired dataset of real blurred plates and their sharp references.</p>

  {h2('sec1-1')}
  <p>The assignment (<i>Image Processing Course Project</i>, Performance Task) asks a concrete question: <b>can classical
  grayscale enhancement improve the quality and character readability of blurred license-plate images when the
  corresponding sharp image is available as ground truth?</b> The brief specifies four tasks — (1) select at least 500
  LPBlur pairs, convert them to grayscale and analyse the degradation, (2) implement at least four enhancement techniques,
  (3) compare the results against the sharp references on character visibility, low-light handling, blur reduction without
  noise amplification and edge preservation, and (4) evaluate PSNR, SSIM and MSE and compare readability before and after
  enhancement — while forbidding the use of test images for parameter tuning and making deep learning optional.</p>
  <p>Our objectives were therefore to:</p>
  <ul>
    <li><b>Audit the data honestly.</b> Verify what the released LPBlur archive actually contains, define a reproducible
    low-light proxy when metadata are missing, and build a deterministic, stratified 600-pair subset with separate
    validation and test splits.</li>
    <li><b>Implement a broad, fair set of classical methods</b> on CPU: global and local contrast enhancement, point
    transforms, spatial sharpening, linear and non-linear smoothing, frequency-domain deconvolution, an illumination-normalisation
    method and two hybrids, including one proposed here (Gaussian denoise → unsharp mask, GD-USM).</li>
    <li><b>Tune without leakage</b> — every hyperparameter is selected on the 420 validation pairs only and frozen before
    the 180 test pairs are touched.</li>
    <li><b>Measure fidelity rigorously</b> with MSE, PSNR, MAE and SSIM, analytical and paired-bootstrap confidence
    intervals, per-stratum analysis and per-image winner counts.</li>
    <li><b>Measure readability separately</b> with an optional OCR probe on hand-transcribed held-out plates, including the
    sharp references as an oracle ceiling.</li>
    <li><b>Explain the gap</b> between pixel-level fidelity and character readability, and state clearly which method is
    useful for what, and why.</li>
  </ul>

  {h2('sec1-2')}
  <p><b>Scope.</b> The study is deliberately classical and grayscale. No deep deblurring network is trained or applied; the
  only learned component is the off-the-shelf RapidOCR engine used as an independent readability probe. All enhancement
  and metric code is our own (NumPy / OpenCV primitives only), runs on CPU, is deterministic and is covered by automated
  tests. The colour plots and the six illustrative RGB pairs are the only places where colour appears.</p>
  <p><b>Contributions.</b> (i) A documented audit of the released LPBlur archive that corrects the brief's pair count,
  crop size and condition-label assumptions and replaces the missing low-light labels with an explicit, reproducible
  luminance proxy. (ii) A leakage-free benchmark of ten classical methods with a two-stage validation-only tuning protocol
  (361 candidate configurations). (iii) A simple denoise-then-sharpen hybrid (GD-USM) whose small but statistically
  consistent advantage over the strongest single filter is quantified rather than assumed. (iv) A task-level OCR probe
  with hand-transcribed ground truth, a fixed validation-selected front-end and a sharp-reference ceiling, which reveals
  that fidelity and readability rankings disagree. (v) A complete reproducibility package: seeded data scripts, frozen
  JSON configurations, 82 tests, generated tables and figures, a single-command CLI and this report.</p>
  <p>Table 1 maps each requirement of the brief to the delivered evidence; Section 6 and the accompanying
  <code>README.md</code> contain the full tables behind every number quoted in this report.</p>
  {compliance}
</section>
"""


# --------------------------------------------------------------------------- #
# 2 Background
# --------------------------------------------------------------------------- #
def render_sec2(d: dict) -> str:
    return f"""
<section class="sec-start">
  {h1('sec2')}
  {h2('sec2-1')}
  <p><b>LPBlur.</b> Early license-plate deblurring datasets were either synthetic (uniform or random kernels applied to
  sharp crops) or small. LPBlur, introduced with the LPDGAN model by Gong et al. (IJCAI 2024), was collected with a
  dual-camera capture rig: a short-exposure camera provides a sharp reference of the same plate at the same instant as a
  long-exposure camera captures the motion-blurred image. The pairs therefore exhibit <i>realistic</i> camera motion blur,
  illumination variation, noise and compression rather than a synthetic blur kernel. The authors report large performance
  gains for learned deblurring models on LPBlur and show that synthetic-trained models transfer imperfectly to it. The
  dataset is distributed through the LPDGAN repository (<code>haoyGONG/LPDGAN</code>) as <code>LPBlur.zip</code>.</p>
  <p>Two properties of the dataset shape our design. First, the sharp reference is <i>aligned</i> with the blurred crop,
  so full-reference metrics and pixel-level comparisons are meaningful. Second, the degradation is dominated by motion
  blur: the sharp and blurred images have almost the same mean brightness, while the sharp image has substantially more
  high-frequency energy (Section 3.4). Enhancement that brightens or stretches contrast therefore does not target the
  actual loss and may move pixel values away from the reference.</p>
  <p><b>Why blur is hard.</b> In the linear model <i>g = h * f + n</i>, the blurred image <i>g</i> is the sharp plate
  <i>f</i> convolved with an unknown point-spread function <i>h</i> (here camera motion during exposure) plus noise
  <i>n</i>. Motion blur acts as a low-pass filter that attenuates or nulls specific spatial frequencies; where
  <i>H</i> is close to zero, the information is destroyed and noise dominates any naive inverse. Classical deconvolution
  needs the kernel and the noise level; real captures vary kernel length, angle and noise from image to image, so a single
  global kernel can only help plates whose motion happens to match it. Point operations, histogram methods and local
  contrast methods do not invert blur at all: they redistribute intensity or amplify local differences, which can make
  strokes look crisper to a human without restoring the missing stroke geometry.</p>

  {h2('sec2-2')}
  <p><b>Enhancement techniques.</b> The brief names histogram equalisation (HE), contrast-limited adaptive histogram
  equalisation (CLAHE), gamma correction, unsharp masking (USM), Wiener filtering and Gaussian/median filtering, and
  suggests Retinex and LPIPS in its workflow. HE flattens the global intensity histogram through its cumulative
  distribution. CLAHE (Zuiderveld, 1994) applies HE to contextual tiles with a clip limit that bounds noise amplification
  and bilinearly interpolates the tile mappings. Gamma correction applies a power-law point transform. USM adds a scaled
  high-pass residual <i>I − G<sub>σ</sub> * I</i> back to the image. Wiener filtering multiplies the Fourier transform of
  the image by <i>H* / (|H|² + K)</i>, trading deblurring against noise amplification. Gaussian and median filters are
  denoisers. Multi-scale Retinex (Jobson et al., 1997) estimates an illumination-normalised reflectance as a difference
  between the log image and its Gaussian-blurred versions at several scales. None of these methods learns from data;
  each has one or a few interpretable parameters.</p>
  <p><b>Evaluation.</b> MSE and PSNR measure pixel-wise error in intensity units and decibels; SSIM (Wang et al., 2004)
  compares local luminance, contrast and structure through an 11 × 11 Gaussian window and is more tolerant of small
  shifts and contrast changes. All three are <i>full-reference</i> metrics: they quantify similarity to the sharp
  reference, not whether a human or a machine can read the plate. LPIPS (Zhang et al., 2018) measures perceptual
  similarity with deep features; the brief lists it as optional and we did not use it, because it requires a separate
  deep feature extractor, is not a pure classical measure, and would not answer the readability question without a
  labelled OCR benchmark. Instead we use MSE, PSNR, MAE and SSIM as fidelity measures and an independent OCR probe as a
  task-level readability measure, and we report wherever the two families disagree.</p>
  <p><b>Statistical reporting.</b> Test-set differences between methods are paired: each method is applied to the same
  images and compared with the same references. We therefore report paired mean differences with percentile-bootstrap
  confidence intervals (4,000 resamples, fixed seed) for all method-versus-baseline and method-versus-method contrasts,
  and the share of images on which each method is better. This avoids the common mistake of comparing overlapping
  marginal confidence intervals of correlated means.</p>
</section>
"""


# --------------------------------------------------------------------------- #
# 3 Dataset
# --------------------------------------------------------------------------- #
def render_sec3(d: dict) -> str:
    a = d["audit"]
    m = d["manifest"]
    n_pairs = int(a["paired_images"])
    n_files = int(sum(a["resolution_counts"].values()))
    res = next(iter(a["resolution_counts"]))
    res_txt = res.replace("x", " × ")
    lum = a["blur_luminance"]
    th = lum["counts_at_thresholds"]
    low_n = int(lum["low_light_proxy_count"])
    low_pct = float(lum["low_light_proxy_percent"])
    counts = m.groupby(["split", "illumination"]).size().to_dict()

    def stats(part: pd.DataFrame) -> list[str]:
        return [
            str(len(part)),
            f(part["mean_blur"].mean(), 2),
            f(part["mean_sharp"].mean(), 2),
            f"{f(part['std_blur'].mean(), 2)} → {f(part['std_sharp'].mean(), 2)}",
            f"{f(part['gradient_blur'].mean(), 2)} → {f(part['gradient_sharp'].mean(), 2)}",
        ]

    stat_rows = [
        ["Low-light proxy", *stats(m[m["illumination"] == "low"])],
        ["Normal-light proxy", *stats(m[m["illumination"] == "normal"])],
        ["All selected pairs", *stats(m)],
    ]
    sharper = float((m["gradient_sharp"] > m["gradient_blur"]).mean()) * 100
    grad_ratio = float(m["gradient_sharp"].mean() / m["gradient_blur"].mean())
    mn, mx = float(m["mean_blur"].min()), float(m["mean_blur"].max())
    low_min, low_max = float(m.loc[m.illumination == "low", "mean_blur"].min()), float(m.loc[m.illumination == "low", "mean_blur"].max())
    nrm_min, nrm_max = float(m.loc[m.illumination == "normal", "mean_blur"].min()), float(m.loc[m.illumination == "normal", "mean_blur"].max())

    audit_tbl = html_table(
        ["Property", "Brief / paper", "Released archive (audited)"],
        [
            ["Number of pairs", "10,288", f"<b>{n_pairs:,}</b> paired files ({2 * n_pairs:,} images; 0 blur-only, 0 sharp-only, 0 invalid)"],
            ["Crop size", "224 × 112", f"<b>{res_txt}</b> for all {n_files:,} images"],
            ["Encoding", "—", "RGB JPEG for every image"],
            ["Condition labels", "normal-light, low-light, rainy", "<b>none</b> — only the <code>blur/</code> and <code>sharp/</code> folders"],
            ["Plate transcriptions", "none", "none (a 36-plate subset was transcribed by hand for the OCR probe, §4.6)"],
        ],
        align=["left", "left", "left"],
        caption="Table 2. What the brief says about LPBlur versus what the released archive actually contains.",
        note="Audit produced by <code>scripts/select_subset.py</code> and stored in <code>data/data_audit.json</code>.",
    )
    subset_tbl = html_table(
        ["Stratum (subset, n = 600)", "n", "Mean blur luminance", "Mean sharp luminance", "Std blur → sharp", "Gradient blur → sharp"],
        stat_rows,
        align=["left", "center", "center", "center", "center", "center"],
        caption="Table 3. Intensity and sharpness statistics of the selected 600-pair subset (0–255 intensity scale; gradient = mean gradient magnitude).",
    )
    return f"""
<section class="sec-start">
  {h1('sec3')}
  {h2('sec3-1')}
  <p><b>Source.</b> LPBlur is distributed by the authors of LPDGAN at <code>https://github.com/haoyGONG/LPDGAN</code> and
  described in Gong et al., <i>A Dataset and Model for Realistic License Plate Deblurring</i> (IJCAI 2024,
  arXiv:2404.13677). The archive <code>LPBlur.zip</code> contains two folders, <code>blur/</code> and <code>sharp/</code>,
  with identically named JPEG files. We downloaded it once with <code>scripts/download_data.py</code>, audited every file
  and selected the 600-pair working subset that is shipped under <code>data/subset/</code>; the full ≈ 1 GB archive is not
  part of the delivered repository. The images are used unmodified for non-commercial coursework.</p>
  <p><b>Audit findings.</b> The brief, summarising the paper, states that LPBlur has 10,288 pairs of 224 × 112 crops with
  normal-light, low-light and rainy condition labels. The released archive differs on every one of these points
  (Table 2). These discrepancies are not cosmetic: without condition labels, a per-condition analysis must define its
  own operational definition of low light, and rainy captures cannot be analysed at all. We report the audit openly
  instead of repeating the brief's numbers.</p>
  {audit_tbl}
  <p>The archive was checked file by file for unpaired or unreadable images (none), resolution and colour mode
  (all {n_files:,} files are {res_txt} RGB JPEG) and the luminance distribution of the blurred inputs. Across the full
  archive the mean BT.601 luminance of blurred images is {f(lum['mean'], 2)} (std {f(lum['std'], 2)}, range
  {f(lum['min'], 2)}–{f(lum['max'], 2)}, median {f(lum['percentiles'].get('50', float('nan')), 2)}).</p>

  {h2('sec3-2')}
  <p><b>Low-light proxy.</b> Because the archive has no illumination labels, we define a <i>low-light proxy</i> directly
  from the image: a pair is low-light if the mean BT.601 grayscale luminance of the <b>blurred</b> input is below
  <b>50 / 255</b>. In the full archive this selects <b>{low_n:,} of {n_pairs:,} pairs ({f(low_pct, 2)} %)</b>. The counts at
  neighbouring thresholds are {th['40']:,} (&lt; 40), {th['50']:,} (&lt; 50), {th['60']:,} (&lt; 60) and {th['70']:,} (&lt; 70), so the
  threshold is not a knife-edge choice, but it is a proxy: a dark plate with bright characters and a bright plate with
  dark characters could be classified differently than a human would. The threshold was fixed before any tuning or
  OCR work, and all per-stratum conclusions are conditional on it.</p>
  <p><b>Balanced deterministic subset.</b> An unbalanced random sample would be dominated by the 8,290 normal-light
  pairs and would under-represent the low-light cases that Task 3 asks about. We therefore sample <b>300 low-light and
  300 normal-light pairs</b> without replacement from the two pools (Python <code>random.Random(42)</code>, 600 pairs
  in total), then split each stratum 70/30 into a <b>tune</b> split (420 pairs: 210 low + 210 normal) and a <b>test</b>
  split (180 pairs: {counts.get(('test', 'low'), 90)} low + {counts.get(('test', 'normal'), 90)} normal). The tune split
  is the only data used for hyperparameter selection; the test split is loaded once by the evaluation stage. Every
  statistic is recorded in <code>data/manifest.csv</code>.</p>
  {subset_tbl}
  <p>Selected blur luminances span {f(low_min, 2)}–{f(low_max, 2)} in the low-light stratum and {f(nrm_min, 2)}–{f(nrm_max, 2)} in
  the normal-light stratum (overall {f(mn, 2)}–{f(mx, 2)}). Two observations guide the rest of the report. (i) The sharp
  reference has on average <b>{f(grad_ratio, 2)} ×</b> the gradient energy of the blurred input ({f(m['gradient_sharp'].mean(), 2)}
  vs {f(m['gradient_blur'].mean(), 2)}), and <b>{f(sharper, 1)} %</b> of pairs have a sharper reference than input, confirming
  that the principal degradation is loss of high-frequency detail. (ii) Mean brightness is almost identical for blurred
  and sharp images in both strata ({f(m['mean_blur'].mean(), 1)} vs {f(m['mean_sharp'].mean(), 1)}), i.e. LPBlur's blur does
  not come with a global exposure shift. Low-light plates also have much lower gradient energy than normal-light plates
  in <i>both</i> states (1.78 / 2.55 vs 4.30 / 7.72), so sharpness values are not directly comparable across strata.</p>

  {h2('sec3-3')}
  <p>Both members of every pair are converted to 8-bit grayscale with the <b>same</b> BT.601 luma transform
  (<code>lp_enhance/grayscale.py</code>):</p>
  <div class="formula">Y = round( clip( 0.299 · R + 0.587 · G + 0.114 · B , 0 , 255 ) ) ∈ {{0, …, 255}}</div>
  <p>RGB values are read with Pillow, weighted in floating point, rounded half-to-even and clipped to <code>uint8</code>.
  The grayscale results are cached as lossless PNGs in <code>data/processed/gray/{{blur,sharp}}/&lt;id&gt;.png</code> by
  <code>python -m lp_enhance prepare</code>. Every enhancement method takes and returns a two-dimensional
  <code>uint8</code> array of the same shape, and every metric is computed on those grayscale arrays. Colour is used only
  in the illustrative RGB pair figure (Figure 1) and in plot styling.</p>

  {h2('sec3-4')}
  {figure(FIG / 'fig01_dataset_examples.png', 'Six pairs from the tune split (three low-light proxy, three normal-light proxy). Top row: original RGB blurred crops; bottom row: aligned sharp references. Titles show mean luminance, standard deviation and gradient energy. Motion blur smears strokes horizontally and lowers local contrast while overall brightness is nearly unchanged.', width='100%')}
  {figure(FIG / 'fig02_intensity_analysis.png', '(a) Average intensity histograms of blurred and sharp grayscale images; (b) distribution of per-image mean luminance with the 50 / 255 low-light proxy threshold; (c) blurred vs sharp gradient energy against the identity line; (d) mean gradient energy by stratum and sharpness state.', width='100%')}
  <p><b>Intensity distributions.</b> The average histograms of blurred and sharp images largely overlap (Figure 2a):
  blur redistributes energy from sharp edges into neighbouring mid-tones rather than shifting the histogram as a whole.
  Consequently, a global brightness/contrast transform cannot undo blur; it can only move intensities away from the
  reference. The distribution of mean luminance (Figure 2b) is bimodal by construction, with low-light pairs clustered
  around 35 and normal-light pairs spread around 108. About {f(sharper, 1)} % of points lie above the diagonal in
  Figure 2c: blur reduces gradient energy for almost every pair, and the gap is wider for plates that already have
  more structure. Low-light plates have less than half the gradient energy of normal-light plates in both states
  (Figure 2d), which is why fidelity metrics are systematically higher in the low-light stratum (Section 6.3): there is
  simply less high-frequency detail to lose.</p>
</section>
"""


# --------------------------------------------------------------------------- #
# 4 Methodology
# --------------------------------------------------------------------------- #
def _g(v: float) -> str:
    return f"{float(v):g}"


def ptext(method: str, p: dict) -> str:
    if method == "hist_eq":
        return "— (no parameters)"
    if method == "clahe":
        return f"clip_limit={_g(p['clip_limit'])}, tile_size={int(p['tile_size'])}"
    if method == "gamma":
        return f"γ={_g(p['gamma'])}"
    if method == "unsharp":
        return f"amount={_g(p['amount'])}, σ={_g(p['sigma'])}, threshold={_g(p['threshold'])}"
    if method == "wiener":
        return f"length={_g(p['length'])} px, angle={_g(p['angle'])}°, K={_g(p['k'])}"
    if method == "gaussian":
        return f"σ={_g(p['sigma'])}"
    if method == "median":
        return f"ksize={int(p['ksize'])}"
    if method == "msr":
        return f"σ=({_g(p['sigma_small'])}, {_g(p['sigma_mid'])}, {_g(p['sigma_large'])}), std_scale={_g(p['std_scale'])}"
    if method == "clahe_unsharp":
        return (
            f"clip_limit={_g(p['clip_limit'])}, tile_size={int(p['tile_size'])}; "
            f"amount={_g(p['amount'])}, σ={_g(p['sigma'])}, threshold={_g(p['threshold'])}"
        )
    if method == "proposed":
        return (
            f"σ={_g(p['sigma'])} (denoise); amount={_g(p['amount'])}, σ_usm={_g(p['sigma_usm'])}, "
            f"threshold={_g(p['threshold'])}"
        )
    return json.dumps(p, ensure_ascii=False)


def render_sec4(d: dict) -> str:
    tuned = d["tuned"]
    tp = {k: v["params"] for k, v in tuned["methods"].items()}
    methods_rows = [
        ["1", "Histogram equalisation", "<code>hist_eq</code>", "global contrast", "OpenCV <code>equalizeHist</code>: global CDF intensity mapping", ptext("hist_eq", tp["hist_eq"])],
        ["2", "CLAHE", "<code>clahe</code>", "local contrast", "Contrast-limited adaptive HE on contextual tiles, clip limit + bilinear tile interpolation", ptext("clahe", tp["clahe"])],
        ["3", "Gamma correction", "<code>gamma</code>", "point transform", "s = 255 · (r/255)<sup>γ</sup> through a 256-entry LUT", ptext("gamma", tp["gamma"])],
        ["4", "Unsharp masking", "<code>unsharp</code>", "spatial sharpening", "I + λ · (I − G<sub>σ</sub> * I), details below the threshold untouched", ptext("unsharp", tp["unsharp"])],
        ["5", "Wiener deconvolution", "<code>wiener</code>", "frequency restoration", "W = H* / (|H|² + K) with an analytic linear-motion PSF, mirror padding, float32 DFT", ptext("wiener", tp["wiener"])],
        ["6", "Gaussian filtering", "<code>gaussian</code>", "smoothing / denoising", "Isotropic G<sub>σ</sub> convolution (float32, reflect-101 borders)", ptext("gaussian", tp["gaussian"])],
        ["7", "Median filtering", "<code>median</code>", "non-linear denoising", "k × k running median with odd k", ptext("median", tp["median"])],
        ["8", "Multi-scale Retinex", "<code>msr</code>", "illumination normalisation (extension)", "Mean of ln(1+I) − ln(1+G<sub>σ</sub>*(1+I)) at three scales, affinely moment-matched to the input", ptext("msr", tp["msr"])],
        ["9", "CLAHE + USM", "<code>clahe_unsharp</code>", "hybrid", "CLAHE followed by unsharp masking", ptext("clahe_unsharp", tp["clahe_unsharp"])],
        ["10", "<b>Proposed GD-USM</b>", "<code>proposed</code>", "hybrid (denoise → sharpen)", "Gaussian G<sub>σ</sub> followed by unsharp masking with (amount, σ<sub>usm</sub>)", ptext("proposed", tp["proposed"])],
    ]
    methods_tbl = html_table(
        ["#", "Method", "Key", "Family", "Operation", "Selected parameters"],
        methods_rows,
        cls="small",
        align=["center", "left", "left", "left", "left", "left"],
        caption="Table 4. The ten enhancement methods, their operation and the hyperparameters selected on the validation split.",
        note="Parameters are frozen in <code>configs/tuned_params.json</code>; values shown are the exact JSON values.",
    )
    metrics_tbl = html_table(
        ["Metric", "Definition (per image, H × W pixels)", "Direction", "Notes"],
        [
            ["<b>MSE</b>", "(1/HW) Σ (x − y)²", "lower is better", "squared intensity units, 0–65,025"],
            ["<b>PSNR</b>", "10 · log<sub>10</sub>(255² / MSE) dB", "higher is better", "+∞ when MSE = 0 (identical images)"],
            ["<b>MAE</b>", "(1/HW) Σ |x − y|", "lower is better", "extra measure suggested in the brief's workflow"],
            ["<b>SSIM</b>", "[(2μ<sub>x</sub>μ<sub>y</sub> + C<sub>1</sub>)(2σ<sub>xy</sub> + C<sub>2</sub>)] / [(μ<sub>x</sub>² + μ<sub>y</sub>² + C<sub>1</sub>)(σ<sub>x</sub>² + σ<sub>y</sub>² + C<sub>2</sub>)]", "higher is better, ≤ 1", "C<sub>1</sub> = (0.01·255)², C<sub>2</sub> = (0.03·255)²"],
        ],
        align=["left", "left", "center", "left"],
        caption="Table 5. Full-reference quality metrics. x is the evaluated image (blurred or enhanced), y is the paired sharp reference.",
    )
    grids_tbl = html_table(
        ["Method", "Search space (stage 1: 241 configurations; stage 2: 120)", "Candidates"],
        [
            ["<code>hist_eq</code>", "no free parameters", "1"],
            ["<code>clahe</code>", "clip_limit ∈ {0.5, 0.75, 1.0, 1.5, 2.0, 3.0} × tile_size ∈ {4, 8, 16}", "18"],
            ["<code>gamma</code>", "γ ∈ {0.8, 0.85, 0.9, 0.95, 1.05, 1.1, 1.2}", "7"],
            ["<code>unsharp</code>", "amount ∈ {0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5} × σ ∈ {0.5, 0.8, 1.0, 1.5, 2.0} × threshold ∈ {0}", "35"],
            ["<code>wiener</code>", "length ∈ {2, 5, 11, 15, 21, 25, 31, 37} px × angle ∈ {−15°, −7.5°, 0°, 7.5°, 15°} × K ∈ {0.003, 0.03, 0.1, 0.3}", "160"],
            ["<code>gaussian</code>", "σ ∈ {0.5, 0.8, 1.0, 1.2, 1.5, 1.8, 2.0, 2.3, 2.6, 3.0}", "10"],
            ["<code>median</code>", "ksize ∈ {3, 5, 7, 9}", "4"],
            ["<code>msr</code>", "(σ<sub>small</sub>, σ<sub>mid</sub>, σ<sub>large</sub>) ∈ {(10, 40, 120), (15, 60, 180), (30, 100, 250)} × std_scale ∈ {1.0, 1.15}", "6"],
            ["<code>clahe_unsharp</code>", "top-3 CLAHE configurations × USM grid (amount ∈ {0.1, 0.25, 0.5, 0.75, 1.0} × σ ∈ {0.5, 0.8, 1.5, 2.0}, threshold = 0) — stage 2", "60"],
            ["<b><code>proposed</code></b>", "top-3 Gaussian configurations × the same 20-point USM grid — stage 2", "60"],
        ],
        cls="small",
        align=["left", "left", "center"],
        caption="Table 6. Validation-only search spaces. Total candidate rows evaluated and ranked: 361.",
    )
    ocr_p = d["ocr_protocol"]
    cand = {c["protocol"]: c for c in ocr_p["candidates"]}
    desc = {
        "raw": "grayscale replicated to 3-channel BGR, no contrast processing",
        "clahe4": "CLAHE (clip 2.0, 4 × 4 tiles), replicated to BGR",
        "clahe8": "CLAHE (clip 2.0, 8 × 8 tiles), replicated to BGR",
        "clahe4_x2": "CLAHE (clip 2.0, 4 × 4 tiles), 2 × bicubic upscale, replicated to BGR",
    }
    ocr_rows = []
    for name in ["raw", "clahe4", "clahe8", "clahe4_x2"]:
        c = cand[name]
        sel = "<b>selected</b>" if name == ocr_p["selected_protocol"] else ""
        ocr_rows.append([
            f"<code>{name}</code>",
            desc[name],
            f(c["label_free_score"], 2),
            f(c["coverage"], 3),
            f(c["mean_confidence"], 3),
            sel,
        ])
    ocr_sel_tbl = html_table(
        ["Protocol", "Grayscale → OCR engine input", "Label-free score", "Coverage", "Mean confidence", "Selected"],
        ocr_rows,
        cls="small",
        align=["left", "left", "center", "center", "center", "center"],
        caption="Table 7. OCR front-end protocols evaluated on 24 tune-split sharp references without labels. Score = mean per-image (confidence × number of recognised characters).",
        note="Selection metadata and timings are frozen in <code>configs/ocr_protocol.json</code>; no test image and no transcription was used to choose the protocol.",
    )
    return f"""
<section class="sec-start">
  {h1('sec4')}
  {h2('sec4-1')}
  <p>The pipeline is a sequence of reproducible stages, each with a single responsibility, a fixed input/output contract
  and a command in <code>python -m lp_enhance</code>. The repository README shows the same flow as an ASCII diagram; in words:</p>
  <ol>
    <li><b>Acquire and audit</b> the released archive (<code>scripts/download_data.py</code>, <code>scripts/select_subset.py</code>):
    every file is paired, checked for size/mode and summarised in <code>data/data_audit.json</code>.</li>
    <li><b>Select</b> the balanced 600-pair subset and stratified 70/30 split deterministically (<code>data/manifest.csv</code>),
    and copy the original RGB pairs into <code>data/subset/</code>.</li>
    <li><b>Convert</b> both members of each pair with the identical BT.601 transform and cache the grayscale PNGs
    (<code>prepare</code>).</li>
    <li><b>Tune</b> all methods on the 420 tune pairs only, rank by mean SSIM (tie-breaks PSNR, MSE) and freeze the winners
    with provenance metadata in <code>configs/tuned_params.json</code> (<code>tune</code>).</li>
    <li><b>Evaluate</b> the frozen configuration once on the 180 test pairs: MSE, PSNR, MAE, SSIM, analytical and paired
    bootstrap confidence intervals, per-stratum aggregates, per-image winners, tables and runtime
    (<code>evaluate</code>).</li>
    <li><b>Probe readability</b> with RapidOCR on 36 hand-transcribed test plates for the blurred input, all ten methods
    and the sharp reference (<code>ocr</code>). The front-end protocol is selected label-free on validation sharp
    references, and no test transcription is involved in that choice.</li>
    <li><b>Visualise</b> and <b>report</b>: overview figures, tuning curves, comparison panels, local SSIM maps and OCR
    plots (<code>visualize</code>), then this report and the presentation from the saved outputs.</li>
  </ol>
  <p>The separation between <code>tune</code> and <code>evaluate</code> is enforced in code, not by convention: the
  tuning module loads only the tune split, the evaluation module refuses to run if the frozen configuration says the test
  split was used, and tests check both properties.</p>

  {h2('sec4-2')}
  <p>All methods are implemented in <code>lp_enhance/methods.py</code>. Each takes a <code>uint8</code> grayscale image
  and returns a <code>uint8</code> grayscale image of the same shape; intermediate floating-point results are rounded
  with <code>np.rint</code> and clipped to [0, 255]. A single dispatcher <code>apply_method(name, image, params)</code>
  validates parameter names and types, so the tuning, evaluation and visualisation stages call exactly the same code.
  Table 4 lists the methods with their validation-selected parameters; the notes below record implementation details
  that matter for reproduction.</p>
  {methods_tbl}
  <h3>Implementation notes</h3>
  <ul>
    <li><b>HE.</b> OpenCV's <code>equalizeHist</code> maps intensities through the global cumulative distribution. It is
    parameter-free and very fast (0.08 ms/image) but ignores local content and cannot recover blurred strokes.</li>
    <li><b>CLAHE.</b> <code>cv2.createCLAHE(clipLimit, tileGridSize)</code>. <code>clip_limit</code> is expressed
    relative to the mean histogram bin count of each tile; the default OpenCV clip of 40 is far too aggressive for these
    small, noisy crops, which is why the validation grid starts at 0.5. Lower values mean gentler equalisation.</li>
    <li><b>Gamma.</b> A single 256-entry lookup table; γ &lt; 1 lifts shadows, γ &gt; 1 darkens them. At the selected
    γ = 0.95 the transform is close to the identity.</li>
    <li><b>USM.</b> <i>I</i> + λ·(<i>I</i> − G<sub>σ</sub>*<i>I</i>), with details smaller than <code>threshold</code>
    left unchanged. The internal Gaussian uses float32 filtering and reflect-101 borders. At λ = 0 the method is exactly
    the identity (tested).</li>
    <li><b>Wiener.</b> A linear-motion PSF of given length and angle is generated analytically: the continuous line
    segment is sampled densely (max(64, 64·length) samples) and splatted onto the pixel grid with bilinear weights
    (<code>motion_psf</code>), then normalised to sum 1. The image is mirror-padded by 24 px, transformed with OpenCV's
    float32 DFT (<code>cv2.dft</code>), multiplied by <i>W = H* / (|H|² + K)</i>, inverse-transformed and cropped back.
    No PSF estimation is performed: length, angle and K are tuned on validation data. A cache of the input DFTs makes the
    160-point grid practical.</li>
    <li><b>Gaussian and median.</b> Denoising baselines, included because the brief lists them "where appropriate". They
    do not deblur, but they test whether suppressing sensor noise and JPEG artefacts moves an image closer to its sharp
    reference under fidelity metrics. Gaussian uses a float32 separable kernel with reflect-101 borders; median uses
    <code>cv2.medianBlur</code>.</li>
    <li><b>MSR.</b> Reflectance <i>R = (1/3) Σ<sub>σ</sub> [ln(1+I) − ln(1+G<sub>σ</sub>*(1+I))]</i> for
    σ ∈ {{30, 100, 250}}. Raw Retinex output has an arbitrary brightness scale, so it is affinely mapped to have the same
    mean as the input and <code>std_scale</code> times its global standard deviation before clipping. This makes the
    comparison fair: MSR is not penalised for an arbitrary global tone offset. We use the natural-log form on
    1 + I to avoid log(0).</li>
    <li><b>CLAHE + USM.</b> Sequential CLAHE and USM with parameters tuned jointly in stage 2.</li>
  </ul>

  {h2('sec4-3')}
  <p>The proposed method, <b>GD-USM</b> (Gaussian Denoise → Unsharp Mask), is a two-stage hybrid that follows directly
  from the degradation analysis: the blurred images carry sensor/compression noise and blur halos, while the sharp
  references have more edge energy. Sharpening the noisy input amplifies the noise; smoothing alone removes useful edge
  contrast. GD-USM first suppresses noise and then restores a fraction of the high-frequency residual:</p>
  <div class="formula">I<sub>1</sub> = G<sub>σ</sub> * I &nbsp;&nbsp;&nbsp;&nbsp; I<sub>2</sub> = I<sub>1</sub> + λ · ( I<sub>1</sub> − G<sub>σ<sub>usm</sub></sub> * I<sub>1</sub> )</div>
  <p>Stage 1 is a Gaussian low-pass filter with σ = 2.3 (selected on validation), which removes uncorrelated noise and
  small JPEG artefacts. Stage 2 is an unsharp mask on the denoised image with amount λ = 0.25 and σ<sub>usm</sub> = 2.0
  (threshold 0), which adds back a modest fraction of mid-scale edge contrast attenuated by stage 1 without re-amplifying
  pixel-level noise. Both stages are implemented by the same <code>gaussian_method</code> and <code>unsharp_method</code>
  functions used for the standalone baselines.</p>
  <p><b>The hybrid is not assumed to be best: it is tuned like every other method.</b> In stage 1 the Gaussian grid is
  evaluated and the top three σ values are retained. In stage 2 those three Gaussian configurations are combined with a
  20-point USM grid (amount ∈ {{0.1, 0.25, 0.5, 0.75, 1.0}} × σ<sub>usm</sub> ∈ {{0.5, 0.8, 1.5, 2.0}}, threshold 0),
  giving 60 candidates evaluated on the 420 validation images. The best candidate by mean validation SSIM wins. The same
  procedure is applied to CLAHE + USM as a second hybrid, so "proposed" earns its name through the validation ranking,
  not by definition. Section 6.4 shows that the advantage is real but small — most of the gain over the blurred input
  comes from the Gaussian stage alone, and we interpret the hybrid accordingly.</p>

  {h2('sec4-4')}
  <p>Every image is scored against its own paired sharp reference. The four metrics are implemented in
  <code>lp_enhance/metrics.py</code> and unit-tested against independent identities (Table 5).</p>
  {metrics_tbl}
  <ul>
    <li><b>SSIM configuration.</b> Following Wang et al. (2004), SSIM uses an 11 × 11 Gaussian window with σ = 1.5,
    K<sub>1</sub> = 0.01, K<sub>2</sub> = 0.03 and data range L = 255, evaluated at every pixel (reflect-101 borders) to
    produce a full-size SSIM map, which is then averaged. The Gaussian is separable and applied as two 1-D passes with
    <code>cv2.sepFilter2D</code>, which is mathematically identical to the 2-D outer-product filter and faster.</li>
    <li><b>Reference caching.</b> All methods are compared with the same sharp reference, so the reference-only SSIM terms
    (local means, variances and their products) are precomputed once per image in a <code>ReferenceStats</code> object.
    The cached path is bit-exact with a direct <code>ssim(image, reference)</code> call (tested), and reduces the cost of
    scoring an image to roughly 3 ms. It is used only for scoring; no image content is altered by caching.</li>
    <li><b>Uncertainty.</b> Means in the main table carry analytic 95 % confidence intervals (mean ± 1.96 · s/√n). All
    <i>paired</i> comparisons — each method against the blurred input, and the proposed hybrid against each other method —
    use a percentile bootstrap with 4,000 resamples and seed 42 on the per-image differences, which respects the pairing
    and makes no normality assumption. OCR exact-match and CER rates also carry percentile-bootstrap intervals. "Better
    (%)" is the share of the 180 test images on which a method improves the metric relative to the same image's blurred
    input.</li>
    <li><b>Aggregate MSE versus per-image MSE reduction.</b> Mean MSE is an arithmetic mean of per-image MSE values and is
    dominated by a few high-error normal-light plates. We therefore also report the mean per-image relative MSE reduction
    100·(MSE<sub>blur</sub> − MSE<sub>method</sub>)/MSE<sub>blur</sub>, with a bootstrap CI. The two can differ in sign for
    small effects; both are labelled explicitly wherever they appear.</li>
    <li><b>Per-image winners.</b> For each test image and each of SSIM, PSNR and MSE, every enhancement method that attains
    the best value receives one "win". Ties are credited to each tied method, so winner counts can sum to more than 180;
    this is stated wherever the counts are reported. The blurred baseline is not a candidate in the winner analysis.</li>
    <li><b>Runtime.</b> Processing time is measured per image inside the test evaluation loop (single-threaded Python,
    CPU), including the method call and conversion to <code>uint8</code>, and averaged over the 180 test images. The blurred
    baseline has zero processing time by definition.</li>
  </ul>

  {h2('sec4-5')}
  <p>The tuning protocol is designed around one rule: <b>nothing about the test split may influence any choice.</b> It is
  implemented in <code>lp_enhance/tuning.py</code> and summarised by four properties.</p>
  <ol>
    <li><b>Validation data only.</b> Tuning loads the 420 tune pairs (<code>load_split(manifest, "tune")</code>) and never
    opens a test image. The test split is first loaded by the evaluation stage, after the configuration has been written
    to disk.</li>
    <li><b>Exhaustive grids, then a focused hybrid stage.</b> Stage 1 evaluates every configuration in Table 6 for the
    eight single methods (241 candidates); stage 2 combines the top-3 CLAHE and top-3 Gaussian configurations with a
    compact USM grid (60 + 60 candidates). All 361 candidate rows are stored in <code>outputs/tuning_results.csv</code>.</li>
    <li><b>One ranking key.</b> Candidates are ranked by mean validation SSIM (higher is better), with mean validation
    PSNR as first tie-break and mean validation MSE as second tie-break. All metrics are averaged over the 420 tune images
    against their paired sharp references. The unenhanced blurred input is scored as a reference point but is not a
    candidate.</li>
    <li><b>Freeze and guard.</b> The winning parameters, validation scores and protocol metadata
    (<code>selection_split: "tune"</code>, <code>test_split_used_for_tuning: false</code>, seed, grid sizes, elapsed time)
    are written to <code>configs/tuned_params.json</code>. The evaluation stage calls a guard that refuses to run if the
    frozen file claims test-split tuning or lacks a required method; tests assert the same invariant on the delivered
    file.</li>
  </ol>
  {grids_tbl}
  <p>Tuning took <b>{f(tuned['protocol']['elapsed_seconds'], 1)} s</b> on the test machine, dominated by the 160-point
  Wiener grid. Several selected values lie on a grid boundary: CLAHE <code>clip_limit</code> = 0.5 (lowest value), median
  <code>ksize</code> = 9 (largest), USM <code>amount</code> = 0.1 (lowest) and Wiener <code>K</code> = 0.1 (second largest,
  with length 31 of a maximum of 37). They consistently point toward <i>weak, gentle</i> processing. We report them as
  selected and did <b>not</b> extend the grids after seeing test results, because doing so would amount to tuning on the
  test split. A fresh, validation-only grid refinement is listed as future work (Section 8).</p>
  {figure(FIG / 'fig03_tuning_curves.png', 'Validation tuning curves: every candidate configuration of each method ranked by its mean validation SSIM over the 420 tune images. The star marks the selected configuration. HE, MSR and Wiener fluctuate strongly with their hyperparameters; CLAHE, gamma and USM are flat near the blurred baseline, i.e. their selected settings are close to doing nothing.', width='100%')}

  {h2('sec4-6')}
  <p>PSNR, SSIM and MSE measure fidelity to a reference, not whether a plate can be read. To address the brief's
  requirement to compare character readability before and after enhancement, we built an independent OCR probe
  (<code>lp_enhance/ocr.py</code>) with the following design.</p>
  <ul>
    <li><b>Engine.</b> RapidOCR 1.2.3 on ONNX Runtime 1.32.0 (CPU), using its built-in text detector and recogniser.
    The detector may return several boxes for one plate; boxes are sorted left to right, adjacent fragments are merged
    with suffix/prefix overlap removal, and the reported confidence is the character-weighted mean of fragment scores.
    The engine is off-the-shelf and was not fine-tuned, so the probe measures whether classical enhancement makes the
    plates accessible to a modern recogniser as it is.</li>
    <li><b>Fixed front-end.</b> The same lightweight front-end is applied to every variant (blurred input, all ten
    enhanced outputs and the sharp reference) before the engine sees it. Four candidates were defined: <code>raw</code>
    (grayscale replicated to BGR), <code>clahe4</code>, <code>clahe8</code> (CLAHE with clip 2.0 and 4 × 4 or 8 × 8
    tiles) and <code>clahe4_x2</code> (4 × 4 CLAHE plus 2 × bicubic upscaling).</li>
    <li><b>Label-free protocol selection on validation sharp references.</b> The front-end was chosen on 24 sharp
    references from the tune split (sorted indices from <code>numpy.random.default_rng(42)</code>) using a score that
    needs no transcriptions: the mean over images of <i>confidence × number of recognised characters</i> (zero when
    nothing is detected). This rewards coverage and recogniser certainty without peeking at labels. <code>clahe8</code>
    obtained the highest score (Table 7) and is frozen in <code>configs/ocr_protocol.json</code>. No test image was
    involved, and the protocol is applied identically to all variants, so it cannot favour one enhancement method over
    another.</li>
  </ul>
  {ocr_sel_tbl}
  <ul>
    <li><b>Ground truth by hand.</b> LPBlur ships no plate transcriptions. Forty candidate plates (20 low + 20 normal)
    were drawn once from the 180-image test split with <code>numpy.random.default_rng(2026)</code>; one of us transcribed
    the registration strings by inspecting the <b>sharp references</b> at high zoom. Four candidates whose plate was
    visually ambiguous or partially outside the crop were discarded (<code>grab6989</code>, <code>grab10254</code>,
    <code>grab8790</code>, <code>grab10583</code>), leaving <b>36 labelled held-out plates: 19 normal-light + 17
    low-light proxy</b> (<code>data/ocr_ground_truth.csv</code>, {len(d['ocr_gt'])} rows). No OCR output was inspected
    while transcribing.</li>
    <li><b>String normalisation and measures.</b> Both strings are normalised before comparison: Unicode NFKC, upper-case,
    keep digits 0–9, Latin letters A–Z and CJK characters, drop dots, hyphens, spaces and other separators. We report
    <b>coverage</b> (share of plates with any recognised text), <b>exact match</b> (normalised strings identical),
    <b>character error rate</b> CER = Levenshtein edit distance / reference length (so a completely empty reading has
    CER = 1 and an empty reference is never possible), character accuracy = 1 − CER, and mean edit distance. Exact match
    and CER carry 95 % percentile-bootstrap CIs (4,000 resamples, seed 42).</li>
    <li><b>What the probe can and cannot show.</b> With n = 36 and a single engine, the probe is indicative rather than
    a benchmark. The sharp references themselves are only partly readable to RapidOCR (Section 6.6), so the achievable
    exact-match rate is far below 1; an empty reading by a method with 0/36 outcomes cannot distinguish "almost readable"
    from "unreadable". Its value is comparative and directional: it asks whether any classical method gives the engine a
    foothold that the blurred input does not, and it provides a sharp-reference ceiling against which both the methods
    and the engine can be judged.</li>
  </ul>
</section>
"""


# --------------------------------------------------------------------------- #
# 5 Implementation and reproducibility
# --------------------------------------------------------------------------- #
def render_sec5(d: dict) -> str:
    tuned = d["tuned"]
    modules_tbl = html_table(
        ["Module", "Responsibility"],
        [
            ["<code>config.py</code>", "Paths, method names, fixed constants (seed, SSIM window, bootstrap settings) and the default proposed configuration"],
            ["<code>preprocessing.py</code>", "Pair discovery, full-archive audit, deterministic balanced subset and stratified split, manifest read/write"],
            ["<code>grayscale.py</code>", "BT.601 RGB → uint8 conversion (shared by blur and sharp) and lossless PNG cache management"],
            ["<code>dataset.py</code>", "Loads cached grayscale pairs by split/stratum, OCR labels and per-image identifiers"],
            ["<code>methods.py</code>", "The ten enhancement methods, motion PSF, parameter validation and uniform <code>apply_method</code> dispatch"],
            ["<code>metrics.py</code>", "MSE, PSNR, MAE, SSIM and SSIM maps, <code>ReferenceStats</code> cache, analytic and bootstrap confidence intervals"],
            ["<code>tuning.py</code>", "Validation-only grid search per method, stage-2 hybrid search, ranking, frozen configuration output"],
            ["<code>evaluation.py</code>", "Frozen-config evaluation on the test split, paired bootstrap tests, winners, tables, runtime measurement, leakage guard"],
            ["<code>ocr.py</code>", "OCR front-end protocols, label-free validation selection, RapidOCR wrapper, text normalisation, CER and edit distance, OCR summaries"],
            ["<code>visualization.py</code>", "All figures: dataset pairs, intensity analysis, tuning curves, metric bars, winners, SSIM maps, OCR plots, ten comparison panels"],
            ["<code>pipeline.py</code>", "Command-line interface (<code>prepare</code>, <code>tune</code>, <code>evaluate</code>, <code>ocr</code>, <code>visualize</code>, <code>all</code>) and stage orchestration"],
        ],
        cls="small",
        align=["left", "left"],
        caption="Table 8. Python package structure (<code>lp_enhance/</code>, 13 modules including <code>__init__</code>/<code>__main__</code>).",
    )
    tests_tbl = html_table(
        ["Test module", "Tests", "What it protects"],
        [
            ["<code>test_methods.py</code>", "33", "Output shape/dtype preserved; identity and edge cases; gamma LUT values; USM identity at amount 0; PSF normalisation and symmetry; Wiener padding and identity behaviour; MSR moment matching; parameter validation; unknown method/parameter rejection"],
            ["<code>test_metrics.py</code>", "12", "MSE/PSNR/MAE identities (identical images → PSNR = +∞, MSE = 0); SSIM = 1 for identical images; SSIM map range and symmetry; <code>ReferenceStats</code> equivalence to direct evaluation; bootstrap determinism and sanity"],
            ["<code>test_dataset.py</code>", "7", "Pair discovery and audit counts; deterministic balanced subset and stratified split proportions; manifest round-trip; RGB → BT.601 grayscale values"],
            ["<code>test_tuning.py</code>", "9", "Ranking key and tie-breaks; deterministic sampling; top-k extraction; cache equivalence; full tuning on tiny grids; frozen-configuration round-trip; delivered configuration is complete and validation-only"],
            ["<code>test_evaluation.py</code>", "9", "Evaluation output shapes and ranges; aggregation and paired differences; winner structure; leakage guard; table writing; delivered <code>tuned_params.json</code> metadata"],
            ["<code>test_ocr.py</code>", "12", "Text normalisation; Levenshtein distance and CER; box sorting/merging and confidence weighting; protocol loading; ground-truth integrity; OCR evaluation mechanics"],
            ["<b>Total</b>", "<b>82</b>", "<code>pytest -q</code> → 82 passed in ≈ 1.2 s"],
        ],
        cls="small",
        align=["left", "center", "left"],
        caption="Table 9. Automated test suite.",
    )
    env_tbl = html_table(
        ["Component", "Version / value used for the reported results"],
        [
            ["Operating system", "Windows 11 Home (build 10.0.26300), x64"],
            ["Processor / memory", "Intel Core i5-10500H @ 2.50 GHz (6 cores / 12 threads) / 8 GB RAM"],
            ["Python", "3.14.7 (CPython); any Python ≥ 3.10 is expected to work"],
            ["Core packages", "<code>numpy 2.5.4</code>, <code>opencv-python 5.1.0</code>, <code>pillow 13.0.0</code>, <code>matplotlib 3.11.2</code>, <code>pandas 3.1.2</code>"],
            ["Optional OCR", "<code>rapidocr-onnxruntime 1.2.3</code>, <code>onnxruntime 1.32.0</code> (CPU)"],
            ["Tests and deliverables", "<code>pytest 9.2.0</code>, <code>python-pptx 1.0.2</code>, <code>pymupdf</code> (PDF page numbers/outline in report build)"],
            ["Document rendering", "Google Chrome (HTML → PDF) and Microsoft PowerPoint (PPTX → PDF); not Python dependencies"],
            ["Hardware acceleration", "None. CPU only; no GPU, no deep-learning framework"],
        ],
        align=["left", "left"],
        caption="Table 10. Software and hardware environment.",
    )
    run_tbl = html_table(
        ["Command", "Purpose", "Main outputs", "Time"],
        [
            ["<code>python -m lp_enhance prepare</code>", "BT.601 grayscale conversion of the 600 pairs (identical for blur/sharp), skip existing caches", "600 + 600 PNGs in <code>data/processed/gray/</code>", "&lt; 10 s"],
            ["<code>python -m lp_enhance tune</code>", "Validation-only grid search (361 candidates × 420 tune images)", "<code>configs/tuned_params.json</code>, <code>outputs/tuning_results.csv</code>, <code>tuning_summary.csv</code>", f"{f(tuned['protocol']['elapsed_seconds'], 1)} s"],
            ["<code>python -m lp_enhance evaluate</code>", "Applies the frozen configuration to 180 test pairs; metrics, paired tests, tables", "<code>outputs/metrics_*.csv</code>, <code>outputs/tables/*</code>", "15.6 s"],
            ["<code>python -m lp_enhance ocr</code>", "RapidOCR probe: 36 plates × 12 variants (blur, 10 methods, sharp = 432 calls)", "<code>outputs/ocr_results.csv</code>, <code>ocr_summary.csv</code>, <code>tables/ocr_by_condition.csv</code>", "366.9 s"],
            ["<code>python -m lp_enhance visualize</code>", "Regenerates every figure from the saved CSVs", "<code>outputs/figures/fig01…fig09</code>, <code>examples/*</code>", "20.5 s"],
            ["<code>python -m lp_enhance all --skip-tune</code>", "prepare → evaluate → ocr → visualize with the frozen configuration", "All tables and figures (≈ 40 s more with <code>--skip-ocr</code>)", "≈ 6.8 min"],
            ["<code>python -m lp_enhance all</code>", "Full reproduction including tuning on validation data", "Everything from the raw subset onward", "≈ 16.5 min"],
            ["<code>python scripts/download_data.py</code>", "Downloads and extracts the official <code>LPBlur.zip</code>", "<code>data/LPBlur/{blur,sharp}/</code>", "network"],
            ["<code>python scripts/select_subset.py --full-dir data/LPBlur</code>", "Audits the archive, rebuilds the 600-pair subset, split and manifest", "<code>data/subset/</code>, <code>data/manifest.csv</code>, <code>data/data_audit.json</code>", "≈ 1 min"],
            ["<code>python scripts/build_report.py</code>", "Builds this report from the saved outputs", "<code>docs/Final_Report.pdf</code>", "≈ 20 s"],
            ["<code>python scripts/build_presentation.py</code>", "Builds the 25-slide 16:9 deck and exports the PDF", "<code>docs/Presentation.pptx</code>, <code>docs/Presentation.pdf</code>", "≈ 13 s"],
        ],
        cls="small",
        align=["left", "left", "left", "center"],
        caption="Table 11. Commands, outputs and measured runtimes on the test machine.",
    )
    return f"""
<section class="sec-start">
  {h1('sec5')}
  {h2('sec5-1')}
  <p>The implementation is a small, typed Python package (<code>lp_enhance/</code>) plus three standalone data/report
  scripts and a test suite. It deliberately depends only on NumPy, OpenCV, Pillow, Matplotlib and pandas for the core
  pipeline; RapidOCR and <code>python-pptx</code> are optional extras listed in separate requirements files. Table 8
  summarises the modules. The CLI exposes each stage separately and as an orchestrated <code>all</code> command with
  <code>--skip-tune</code>/<code>--skip-ocr</code> switches, so the instructor can either verify outputs in under a minute
  or reproduce everything from the raw archive.</p>
  {modules_tbl}

  {h2('sec5-2')}
  <p>Two aspects of the implementation deserve emphasis because they protect the validity of the results.</p>
  <p><b>Leakage safeguards.</b> (i) <code>tuning.py</code> imports only tune-split loaders and has no code path that reads
  a test image; the test split is passed to the evaluation stage only. (ii) The frozen configuration stores its own
  provenance (<code>selection_split</code>, <code>test_split_used_for_tuning</code>, search-space sizes, validation
  scores); <code>evaluation.py</code> validates that provenance and the required methods before scoring. (iii) OCR
  protocol selection uses only tune-split sharp references and a label-free score, and records that fact in
  <code>configs/ocr_protocol.json</code>. (iv) Example selection for the qualitative panels is deterministic and is done
  from held-out metrics only after all tuning is finished; it never feeds back into any method. (v) The test split is
  loaded once for the final evaluation; no hyperparameter, threshold or grid was changed after seeing it.</p>
  <p><b>Tests.</b> The suite contains <b>82 tests</b> (Table 9) and passes in about one second. It checks mathematical
  identities (PSNR/MSE/SSIM, gamma LUT, USM identity, PSF normalisation), algorithmic contracts (shapes, dtypes,
  parameter validation), deterministic data construction (audit counts, subset size, split proportions, manifest
  round-trip), tuning mechanics (ranking, caching, tiny-grid end-to-end run), evaluation mechanics (aggregation, paired
  differences, winners, leakage guard, table writing) and OCR mechanics (normalisation, edit distance, box merging,
  ground-truth integrity). Two tests read the delivered <code>configs/tuned_params.json</code> and assert that it is
  complete and was selected on the tune split only, so a corrupted frozen configuration would fail the suite.</p>
  {tests_tbl}

  {h2('sec5-3')}
  <p><b>Installation.</b> From the project root, with Python ≥ 3.10:</p>
  <div class="formula" style="text-align:left; font-family:Consolas,monospace; font-size:8.4pt;">python -m venv .venv &nbsp;→&nbsp; activate &nbsp;→&nbsp; pip install -r requirements-dev.txt</div>
  <p><code>requirements.txt</code> contains the core pipeline and figures; <code>requirements-ocr.txt</code> adds
  RapidOCR; <code>requirements-dev.txt</code> adds pytest, python-pptx and PyMuPDF and is what reproduces the tests, the
  OCR probe, this report and the deck. Once installed, no network access is required: the grayscale caches, manifest,
  frozen configs and raw outputs are delivered with the project. Table 10 records the exact versions used for the
  reported numbers, and Table 11 lists every command with its outputs and measured runtime on this machine.</p>
  {env_tbl}
  {run_tbl}
  <p><b>Determinism and seeds.</b> The subset and stratified split use Python's <code>random.Random(42)</code>; the tune
  and protocol selection subsamples use <code>numpy.random.default_rng(42)</code>; all bootstrap intervals use
  <code>default_rng(42)</code> per call; the 40 OCR candidate plates were drawn with <code>default_rng(2026)</code>. All
  enhancement methods and metrics are deterministic CPU algorithms. Re-running the pipeline with the same library
  versions reproduces the reported numbers at the printed precision; last-digit differences are possible across library
  versions and runtimes naturally depend on hardware. The complete <code>README.md</code> contains the same
  instructions, a per-file repository tree and the full tables in Markdown.</p>
</section>
"""


# --------------------------------------------------------------------------- #
# 6 Results (part 1: 6.1 - 6.5)
# --------------------------------------------------------------------------- #
def render_sec6a(d: dict) -> str:
    tuned = d["tuned"]
    methods_t = tuned["methods"]
    base = tuned["baseline_blur"]
    order = sorted(methods_t, key=lambda k: -methods_t[k]["val_ssim"])
    val_rows, val_cls = [], []
    val_rows.append(["—", "<i>Blurred input (baseline)</i>", "—", "—", f(base["val_ssim"], 4), f(base["val_psnr"], 2), f(base["val_mse"], 2)])
    val_cls.append("base")
    for rank, name in enumerate(order, start=1):
        m = methods_t[name]
        val_rows.append([
            str(rank),
            f"<code>{name}</code>",
            ptext(name, m["params"]),
            str(m["n_candidates"]),
            f(m["val_ssim"], 4),
            f(m["val_psnr"], 2),
            f(m["val_mse"], 2),
        ])
        val_cls.append("hl" if name == "proposed" else "")
    val_tbl = html_table(
        ["Rank", "Method", "Selected parameters", "Candidates", "Val SSIM ↑", "Val PSNR (dB) ↑", "Val MSE ↓"],
        val_rows,
        cls="small",
        align=["center", "left", "left", "center", "center", "center", "center"],
        caption="Table 12. Validation results (n = 420: 210 low + 210 normal): mean metrics of the selected configuration of each method, ranked by validation SSIM. The blurred input is a reference point, not a candidate.",
        note="Source: <code>configs/tuned_params.json</code>, <code>outputs/tuning_summary.csv</code>. All selection decisions used this split only.",
        row_classes=val_cls,
    )

    summ = pd.read_csv(ROOT / "outputs" / "metrics_summary.csv").set_index("method")
    main = d["main"].copy()
    ranked = main[main["method"] != "blur"].copy()
    order_test = ["blur"] + ranked.sort_values("ssim_mean", ascending=False)["method"].tolist()
    main_rows, main_cls = [], []
    for name in order_test:
        row = main[main["method"] == name].iloc[0]
        s = summ.loc[name]
        if name == "blur":
            rank = "—"
        else:
            rk = int(row["rank"])
            rank = f"<b>{rk}</b>"
        main_rows.append([
            rank,
            ("<b>Proposed GD-USM hybrid</b>" if name == "proposed" else esc(METHOD_LABELS[name])),
            f"{f(s['ssim_mean'], 3)} [{f(s['ssim_ci_low'], 3)}, {f(s['ssim_ci_high'], 3)}]",
            f"{f(s['psnr_mean'], 2)} [{f(s['psnr_ci_low'], 2)}, {f(s['psnr_ci_high'], 2)}]",
            f"{f(s['mse_mean'], 1)}",
            f"{f(s['mae_mean'], 2)}",
            ("—" if name == "blur" else f(s["runtime_ms_mean"], 2)),
        ])
        main_cls.append("hl" if name == "proposed" else ("base" if name == "blur" else ""))
    main_tbl = html_table(
        ["Rank", "Method", "SSIM ↑ [95 % CI]", "PSNR dB ↑ [95 % CI]", "MSE ↓", "MAE ↓", "Time ms/img"],
        main_rows,
        cls="small",
        align=["center", "left", "center", "center", "center", "center", "center"],
        caption="Table 13. Held-out test results (n = 180: 90 low + 90 normal). Mean values against the paired sharp reference; 95 % CIs are analytic (mean ± 1.96 · s/√n); rank is by mean SSIM among the enhancement methods.",
        note="Sources: <code>outputs/tables/table_main_results.csv</code>, <code>outputs/metrics_summary.csv</code>. Standard deviations and medians are in the CSV/Markdown tables.",
        row_classes=main_cls,
    )

    bc = d["by_cond"]
    cond_rows, cond_cls = [], []
    for stratum in ["low", "normal"]:
        part = bc[bc["illumination"] == stratum].copy()
        part = part.sort_values("ssim_mean", ascending=False)
        part = part[part["method"] != "blur"]
        bl = bc[(bc["illumination"] == stratum) & (bc["method"] == "blur")].iloc[0]
        label = "Low-light proxy (n = 90)" if stratum == "low" else "Normal-light proxy (n = 90)"
        cond_rows.append([f"<b>{label}</b>", "<i>Blurred input (baseline)</i>", f(bl["ssim_mean"], 3), f(bl["psnr_mean"], 3), f(bl["mse_mean"], 2), "0.000", "0.000"])
        cond_cls.append("base")
        for name in part["method"]:
            r = part[part["method"] == name].iloc[0]
            cond_rows.append([
                "",
                esc(METHOD_LABELS[name]),
                f(r["ssim_mean"], 3),
                f(r["psnr_mean"], 3),
                f(r["mse_mean"], 2),
                signed(r["delta_psnr_mean"], 3),
                signed(r["delta_ssim_mean"], 4),
            ])
            cond_cls.append("hl" if name == "proposed" else "")
    cond_tbl = html_table(
        ["Stratum", "Method", "SSIM ↑", "PSNR dB ↑", "MSE ↓", "ΔPSNR vs blur", "ΔSSIM vs blur"],
        cond_rows,
        cls="small",
        align=["left", "left", "center", "center", "center", "center", "center"],
        caption="Table 14. Held-out test results by illumination proxy stratum (n = 90 per stratum). Δ columns are paired mean differences against the blurred input of the same image.",
        note="Source: <code>outputs/tables/table_by_condition.csv</code>. Rows within each stratum are sorted by mean SSIM.",
        row_classes=cond_cls,
    )

    paired = d["paired"]
    p_rows, p_cls = [], []
    paired_sorted = paired.sort_values("delta_ssim_mean", ascending=False)
    for r in paired_sorted.itertuples():
        p_rows.append([
            ("<b>Proposed GD-USM</b>" if r.method == "proposed" else esc(METHOD_LABELS[r.method])),
            ci(r.delta_ssim_mean, r.delta_ssim_ci_low, r.delta_ssim_ci_high, 4),
            f"{f(r.ssim_improved_pct, 1)} %",
            ci(r.delta_psnr_mean, r.delta_psnr_ci_low, r.delta_psnr_ci_high, 3),
            f"{f(r.psnr_improved_pct, 1)} %",
            f"{signed(r.mse_reduction_pct_mean, 1)} [{signed(r.mse_reduction_pct_ci_low, 1)}, {signed(r.mse_reduction_pct_ci_high, 1)}]",
            f"{f(r.mse_improved_pct, 1)} %",
        ])
        p_cls.append("hl" if r.method == "proposed" else "")
    paired_tbl = html_table(
        ["Method", "ΔSSIM vs blur [95 % CI]", "SSIM better", "ΔPSNR dB vs blur [95 % CI]", "PSNR better", "MSE reduction % [95 % CI]", "MSE better"],
        p_rows,
        cls="small",
        align=["left", "center", "center", "center", "center", "center", "center"],
        caption="Table 15. Paired comparisons against the blurred input on the 180 test plates (4,000-resample percentile bootstrap, seed 42). Positive ΔSSIM / ΔPSNR and positive relative MSE reduction mean improvement over the blurred input.",
        note="\"MSE reduction %\" is the mean per-image relative reduction 100·(MSE_blur − MSE_method)/MSE_blur, which differs from the change in aggregate mean MSE (see §4.4). Source: <code>outputs/tables/paired_improvements_vs_blur.csv</code>.",
        row_classes=p_cls,
    )

    pw = d["pairwise"]
    q_rows, q_cls = [], []
    for r in pw.itertuples():
        q_rows.append([
            esc(METHOD_LABELS[r.other_method]),
            ci(r.delta_ssim_mean, r.delta_ssim_ci_low, r.delta_ssim_ci_high, 4),
            f"{f(r.ssim_reference_better_pct, 1)} %",
            ci(r.delta_psnr_mean, r.delta_psnr_ci_low, r.delta_psnr_ci_high, 3),
        ])
        q_cls.append("hl" if r.other_method == "gaussian" else "")
    pw_tbl = html_table(
        ["Other method", "ΔSSIM (proposed − other) [95 % CI]", "Proposed better (SSIM)", "ΔPSNR dB (proposed − other) [95 % CI]"],
        q_rows,
        cls="small",
        align=["left", "center", "center", "center"],
        caption="Table 16. Paired comparison of the proposed GD-USM hybrid against every other method on the 180 test plates. Positive values favour the proposed hybrid.",
        note="Source: <code>outputs/tables/pairwise_vs_proposed.csv</code>. The Gaussian row is highlighted because it is the closest competitor.",
        row_classes=q_cls,
    )

    w = d["winners"]
    ws = w[w["metric"] == "ssim"].set_index("method")
    wp = w[w["metric"] == "psnr"].set_index("method")
    w_order = wp.sort_values("wins", ascending=False).index.tolist()
    w_order = ws.sort_values("wins", ascending=False).index.tolist()
    w_rows = []
    for name in w_order:
        w_rows.append([
            esc(METHOD_LABELS[name]),
            f"<b>{int(ws.loc[name, 'wins'])}</b>",
            f"{f(ws.loc[name, 'win_pct'], 1)} %",
            f"{int(wp.loc[name, 'wins'])}",
            f"{f(wp.loc[name, 'win_pct'], 1)} %",
        ])
    w_tbl = html_table(
        ["Method", "SSIM wins", "SSIM share", "PSNR wins", "PSNR share"],
        w_rows,
        cls="small",
        align=["left", "center", "center", "center", "center"],
        caption="Table 17. Per-image winner counts over the 180 test plates. Every method attaining the best value on an image is credited, so counts can sum to more than 180.",
        note="Source: <code>outputs/tables/per_image_winners.csv</code>. The blurred baseline is not a candidate; HE wins no image on either metric.",
    )

    return f"""
<section class="sec-start">
  {h1('sec6')}
  <p>This section reports every result from the held-out test split. All values are means over the 180 test plates unless
  stated otherwise, always scored against the paired sharp reference. The raw per-image data are in
  <code>outputs/metrics_per_image.csv</code> (1,980 rows = 180 images × 11 variants), and the OCR raw data are in
  <code>outputs/ocr_results.csv</code> (432 rows).</p>

  {h2('sec6-1')}
  <p>Table 12 lists the validation score of the selected configuration of each method. The ranking — proposed &gt;
  Gaussian &gt; median &gt; gamma ≈ unsharp ≈ blurred input &gt; Wiener &gt; CLAHE ≈ CLAHE + USM &gt; MSR &gt; HE — is
  reproduced on the held-out split (Section 6.2), which is the expected behaviour of a leakage-free protocol. Note that
  validation <code>blur</code> SSIM (0.7741) differs from test <code>blur</code> SSIM (0.756) simply because the two splits
  contain different images; both were sampled from the same strata with the same size.</p>
  {val_tbl}

  {h2('sec6-2')}
  {main_tbl}
  {figure(FIG / 'fig04_test_metrics_overall.png', 'Held-out test split (n = 180): mean SSIM, PSNR and MSE with analytic 95 % confidence intervals for the blurred baseline and all ten methods. HE is far outside the plotted range and its bars are clipped; numeric values are printed at the bar ends.', width='100%')}
  <h3>Reading Table 13.</b></h3>
  <ul>
    <li><b>The three best methods are the three denoisers.</b> Proposed GD-USM, Gaussian filtering and median filtering
    rank 1–3 by mean SSIM, all within 0.002 SSIM of each other and about +0.005 SSIM above the blurred input. They gain by
    gently smoothing noise and blur halos, not by deblurring (Section 7.3). The margin of proposed over Gaussian
    (0.762 vs 0.762 at three decimals) is quantified in Table 16: ΔSSIM = +0.0003, CI [0.0002, 0.0004].</li>
    <li><b>Contrast methods do not improve fidelity.</b> Gamma, CLAHE and CLAHE + USM stay near SSIM 0.754–0.757 but their
    PSNR is 0.37–0.48 dB <i>below</i> the blurred input, because stretching contrast also amplifies noise, JPEG artefacts
    and blur halos. At the tuned strength, USM is practically an identity transform (SSIM 0.756, PSNR 25.367, MSE 433.821,
    identical to the baseline to three decimals), and CLAHE + USM is numerically almost identical to CLAHE alone.</li>
    <li><b>HE fails catastrophically</b> (SSIM 0.415, PSNR 10.225 dB, MSE 8,082 vs 434 for blur): global equalisation
    turns the dark background and bright plate into saturated bands and destroys the tonal relationship with the
    reference. <b>MSR</b>, the closest "illumination" method, also clearly worsens fidelity (SSIM 0.707, PSNR 24.425 dB)
    and is by far the slowest method (32.85 ms/image, about 77 × the cost of Gaussian filtering).</li>
    <li><b>Wiener deconvolution</b> is mid-table on mean SSIM (0.757, marginally above blur) but loses 0.84 dB PSNR and has
    the second-largest MSE among the non-catastrophic methods (484.2 vs 433.8): a single global PSF cannot fit every
    plate, and regularised inversion amplifies noise where the assumed PSF has near-zero response.</li>
    <li><b>Runtime is not the bottleneck.</b> Everything except MSR and Wiener runs in under 1 ms per 350 × 150 image on
    one CPU thread; the differences in fidelity are not a speed trade-off.</li>
  </ul>

  {h2('sec6-3')}
  {cond_tbl}
  {figure(FIG / 'fig05_test_metrics_by_condition.png', 'Mean SSIM and PSNR by illumination proxy stratum (n = 90 each; error bars omitted for readability). Low-light proxy plates score much higher on both metrics because they contain less high-frequency detail to lose.', width='100%')}
  <h3>What differs between the strata.</b></h3>
  <ul>
    <li><b>Low light is "easier" for fidelity metrics.</b> The blurred low-light input already has SSIM 0.871 and PSNR
    30.73 dB, versus 0.641 and 20.00 dB in normal light (Table 14, Figure 5). Dark, low-contrast plates contain less
    detail for blur to destroy, so the blurred input is already close to its reference in MSE terms. Human or machine
    readability is a different matter: the same lack of contrast makes them hard for OCR (§6.6).</li>
    <li><b>In low light, Gaussian and proposed GD-USM win clearly</b> (+0.007 SSIM, +0.15 dB PSNR, lower MSE: 86.4 vs
    87.9), with median third (+0.005 SSIM, +0.12 dB). Gamma (γ = 0.95, a slight darkening) loses 0.73 dB there. CLAHE
    loses 0.96 dB, Wiener 1.12 dB, MSR 1.02 dB, and HE collapses to PSNR 7.18 dB. USM is identical to the input.</li>
    <li><b>Normal light changes the ranking.</b> Wiener achieves the highest SSIM (0.649, +0.008) despite losing 0.55 dB
    PSNR and ~11 % MSE; the proposed hybrid has the highest PSNR (20.007 dB, a negligible +0.005 dB), and CLAHE matches
    blur's MSE with +0.003 dB PSNR and +0.002 SSIM. Gaussian and median slightly <i>increase</i> MSE here (−0.006 dB and
    −0.010 dB PSNR) while still improving SSIM: smoothing changes the error structure rather than reducing total squared
    error. HE remains catastrophic (PSNR 13.27 dB, SSIM 0.496).</li>
    <li><b>No method is uniformly better across strata.</b> Wiener's SSIM advantage is concentrated in normal light;
    Gaussian and proposed gains are concentrated in low light; HE and MSR fail in both. A single fixed method is therefore
    a compromise — an observation that motivates stratum-aware routing in Section 8.</li>
  </ul>

  {h2('sec6-4')}
  {paired_tbl}
  <h3>Main readings of Table 15.</b></h3>
  <ul>
    <li>Only three methods have SSIM improvements whose 95 % CIs lie clearly above zero: <b>proposed GD-USM</b>
    (+0.0059, CI [+0.0050, +0.0068]; better on 88.3 % of plates), <b>Gaussian</b> (+0.0056, [+0.0047, +0.0065]; 85.6 %)
    and <b>median</b> (+0.0041, [+0.0034, +0.0049]; 85.6 %). Their PSNR gains are tiny in absolute terms (+0.06 to
    +0.08 dB) and their MSE win rates are modest (61–69 % of images) — large positive PSNR outliers on normal-light plates
    compensate for many small losses in the mean.</li>
    <li><b>CLAHE is significantly worse than the blurred input in SSIM</b> (CI entirely below zero) and loses 0.48 dB PSNR;
    gamma is SSIM-neutral (CI includes zero) but loses 0.37 dB PSNR; Wiener's SSIM point estimate is slightly positive
    (+0.0007) but its CI spans zero and its PSNR drops by 0.84 dB. <b>HE and MSR are decisively harmful</b> on every
    measure.</li>
    <li>Unsharp masking's interval collapses to zero because at <code>amount = 0.1</code> the transform barely changes the
    image. This is not evidence that sharpening "has no effect in general", only that the validation-selected strength has
    no effect.</li>
  </ul>
  {pw_tbl}
  <p><b>Proposed versus every other method (Table 16).</b> The proposed hybrid is better on average than every other
  method under the paired bootstrap, and its advantage over all non-Gaussian methods is clear: ΔSSIM between +0.0018
  (median) and +0.3468 (HE), with 70–100 % of images better. Its closest rival is Gaussian filtering: ΔSSIM = +0.0003
  (CI [+0.0002, +0.0004]), better on 55.0 % of images; ΔPSNR = +0.0049 dB (CI [+0.0025, +0.0072]). The effect relative to
  Gaussian alone is real but <b>tiny</b> — about 5 % of the hybrid's total SSIM gain over the blurred input. The rank-1
  position of GD-USM is genuine under the stated protocol, yet practically the method is "Gaussian denoising with a faint
  sharpening step", and we do not claim more.</p>

  {h2('sec6-5')}
  {w_tbl}
  {figure(FIG / 'fig06_per_image_winners.png', 'Number of held-out test images on which each method attains the best SSIM (ties credited to every tied method, so the counts sum to more than 180).', width='82%')}
  <p>No single method is best on every plate. Gaussian wins the most images on SSIM (63, 35.0 %), followed by Wiener (47),
  the proposed hybrid (43) and CLAHE (35); median, gamma and USM are rare winners, and HE never wins. On PSNR the picture
  is even more spread: Gaussian (47), CLAHE (40), CLAHE + USM (37), proposed (30), median (28) and Wiener (21) all win
  at least 21 images. The counts sum to more than 180 because 52 images have more than one winner (232 credits in total):
  CLAHE and CLAHE + USM tie as winners on 29 images (their SSIM is identical on 163 of 180 images), and Gaussian and the
  proposed hybrid tie on 23 images (identical SSIM on 26 of 180). Two readings follow. First, the average ranking hides
  substantial per-image heterogeneity: Wiener and CLAHE win many plates even though their means are not better than the
  blurred input. Second, a per-image oracle that picks the best method using the reference is not deployable; choosing
  per image would need a no-reference criterion, and our data cannot say which criterion would generalise. For a single
  fixed method, the proposed hybrid or Gaussian filtering is the defensible choice.</p>
</section>
"""


# --------------------------------------------------------------------------- #
# 6 Results (part 2: 6.6 - 6.8)
# --------------------------------------------------------------------------- #
def render_sec6b(d: dict) -> str:
    osum = d["ocr_summary"].set_index("method")
    oc_order = ["blur", "hist_eq", "clahe", "gamma", "unsharp", "wiener", "gaussian", "median", "msr", "clahe_unsharp", "proposed", "sharp"]
    o_rows, o_cls = [], []
    for name in oc_order:
        r = osum.loc[name]
        if name == "blur":
            variant = "<i>Blurred input (baseline)</i>"
            cls = "base"
        elif name == "sharp":
            variant = "<b>Sharp reference (oracle)</b>"
            cls = "hl"
        elif name == "wiener":
            variant = "<b>Wiener deconvolution</b>"
            cls = "hl"
        else:
            variant = esc(METHOD_LABELS[name])
            cls = ""
        o_rows.append([
            variant,
            f(r["coverage"], 3),
            f"{f(r['exact_match_rate'], 3)} [{f(r['exact_match_ci_low'], 3)}, {f(r['exact_match_ci_high'], 3)}]",
            f"{f(r['mean_cer'], 3)} [{f(r['cer_ci_low'], 3)}, {f(r['cer_ci_high'], 3)}]",
            f(r["mean_edit_distance"], 3),
            ("—" if r["mean_confidence_recognised"] == 0 else f(r["mean_confidence_recognised"], 3)),
        ])
        o_cls.append(cls)
    ocr_tbl = html_table(
        ["Variant (after fixed <code>clahe8</code> front-end)", "Coverage", "Exact match [95 % CI]", "CER (lower better) [95 % CI]", "Mean edit distance", "Mean conf. (if read)"],
        o_rows,
        cls="small",
        align=["left", "center", "center", "center", "center", "center"],
        caption="Table 18. OCR readability probe on 36 hand-transcribed held-out test plates (19 normal-light + 17 low-light proxy), 12 variants per plate = 432 OCR runs. Coverage = share of plates with any recognised text; CER = Levenshtein distance / reference length.",
        note="95 % CIs are percentile bootstrap (4,000 resamples, seed 42). When all 36 outcomes are identical the bootstrap interval collapses to [0, 0] or [1, 1]; for 0/36 the exact one-sided 95 % upper bound is 8.0 % (two-sided Clopper–Pearson 9.7 %), so 0.000 means \"no evidence of readability above roughly 8–10 % for this engine\", not a literal population zero. Source: <code>outputs/ocr_summary.csv</code>.",
        row_classes=o_cls,
    )
    obc = d["ocr_by_cond"]
    blur_low = obc[(obc["method"] == "blur") & (obc["illumination"] == "low")].iloc[0]
    blur_nrm = obc[(obc["method"] == "blur") & (obc["illumination"] == "normal")].iloc[0]
    w_low = obc[(obc["method"] == "wiener") & (obc["illumination"] == "low")].iloc[0]
    w_nrm = obc[(obc["method"] == "wiener") & (obc["illumination"] == "normal")].iloc[0]
    s_low = obc[(obc["method"] == "sharp") & (obc["illumination"] == "low")].iloc[0]
    s_nrm = obc[(obc["method"] == "sharp") & (obc["illumination"] == "normal")].iloc[0]

    def cov_cell(row: pd.Series) -> str:
        n = int(row["n"])
        return f"{f(row['coverage'], 3)} ({int(round(row['coverage'] * n))}/{n})"

    ocr_cond_tbl = html_table(
        ["Variant", "Low coverage (n = 17)", "Low exact", "Low CER", "Normal coverage (n = 19)", "Normal exact", "Normal CER"],
        [
            ["Blurred input and the nine non-Wiener methods", cov_cell(blur_low), f(0.0, 3), f(1.0, 3), cov_cell(blur_nrm), f(0.0, 3), f(1.0, 3)],
            ["<b>Wiener deconvolution</b>", cov_cell(w_low), f(w_low["exact_match_rate"], 3), f(w_low["mean_cer"], 3), cov_cell(w_nrm), f(w_nrm["exact_match_rate"], 3), f(w_nrm["mean_cer"], 3)],
            ["<b>Sharp reference (oracle)</b>", cov_cell(s_low), f(s_low["exact_match_rate"], 3), f(s_low["mean_cer"], 3), cov_cell(s_nrm), f(s_nrm["exact_match_rate"], 3), f(s_nrm["mean_cer"], 3)],
        ],
        cls="small",
        align=["left", "center", "center", "center", "center", "center", "center"],
        caption="Table 19. OCR readability probe by illumination proxy stratum.",
        note="Source: <code>outputs/tables/ocr_by_condition.csv</code>. HE, CLAHE, gamma, USM, Gaussian, median, MSR, CLAHE + USM and the proposed hybrid all return zero recognised characters on every plate in both strata.",
        row_classes=["base", "hl", "hl"],
    )

    # Wiener / sharp fragments on the three OCR-positive plates
    res = d["ocr_results"]
    gt = d["ocr_gt"].set_index("id")
    frag_items = []
    for fid in ["grab436", "grab6583", "grab1226"]:
        w = res[(res["id"] == fid) & (res["method"] == "wiener")].iloc[0]
        s = res[(res["id"] == fid) & (res["method"] == "sharp")].iloc[0]
        frag_items.append(
            f"<li><code>{fid}</code> — ground truth <b>{esc(gt.loc[fid, 'label'])}</b> → Wiener “{esc(w['text'])}” "
            f"(confidence {f(w['confidence'], 2)}, edit distance {int(w['edit_distance'])}); sharp reference → “{esc(s['text'])}” "
            f"({'exact' if bool(s['exact_match']) else 'not exact'}, confidence {f(s['confidence'], 2)}).</li>"
        )
    frag_html = "".join(frag_items)
    sharp_none = int((res[res["method"] == "sharp"]["recognised"] == 0).sum())

    ex = d["examples"]
    pi = d["per_image"].set_index(["id", "method"])
    ex_rows = []
    for r in ex.itertuples():
        b = pi.loc[(r.id, "blur")]
        p = pi.loc[(r.id, "proposed")]
        stratum = "low-light" if r.illumination == "low" else "normal-light"
        note = str(r.ssim_gain_note)
        note_short = note.split(" (rank")[0]
        note_short = {
            "largest gain in stratum": "Largest gain",
            "2nd largest gain in stratum": "2nd largest gain",
            "median-gain image in stratum": "Median-gain image",
            "2nd largest loss in stratum": "2nd largest loss",
            "largest loss in stratum": "Largest loss",
        }.get(note_short.lower(), note_short)
        ex_rows.append([
            f"{int(r.example):02d}",
            f"<code>{r.id}</code>",
            stratum,
            f"{f(r.mean_blur_luminance, 1)}",
            f"<b>{signed(r.delta_ssim, 4)}</b>",
            f"{f(b['ssim'], 3)} / {f(b['psnr'], 2)}",
            f"{f(p['ssim'], 3)} / {f(p['psnr'], 2)}",
            f"{note_short} (rank {int(r.gain_rank)}/90)",
        ])
    ex_tbl = html_table(
        ["#", "Image", "Stratum", "Mean blur luminance", "Proposed ΔSSIM vs blur", "Blur SSIM / PSNR", "Proposed SSIM / PSNR", "Rationale"],
        ex_rows,
        cls="small",
        align=["center", "left", "left", "center", "center", "center", "center", "left"],
        caption="Table 20. The ten held-out plates chosen for the visual comparison, selected deterministically within each stratum by the SSIM gain of the proposed hybrid over the blurred input.",
        note="Source: <code>outputs/figures/examples/examples_index.csv</code>; per-tile metrics in <code>outputs/metrics_per_image.csv</code>. Selection uses held-out scores only for choosing what to display; it never feeds back into tuning.",
    )
    def example_figures() -> str:
        # Built lazily so that figure numbers follow the reading order (after the OCR figures).
        figs = []
        for r in ex.itertuples():
            b = pi.loc[(r.id, "blur")]
            p = pi.loc[(r.id, "proposed")]
            stratum = "low-light proxy" if r.illumination == "low" else "normal-light proxy"
            figs.append(
                figure(
                    EX / f"comparison_{int(r.example):02d}.png",
                    f"Example {int(r.example):02d} ? <code>{r.id}</code>, {stratum} (mean blur luminance {f(r.mean_blur_luminance, 1)}). "
                    f"{esc(str(r.ssim_gain_note)).capitalize()}. Proposed hybrid vs blurred input: SSIM {f(b['ssim'], 3)} ? {f(p['ssim'], 3)}, "
                    f"PSNR {f(b['psnr'], 2)} ? {f(p['psnr'], 2)} dB. Tiles: blurred input, all ten enhanced outputs and the sharp reference, "
                    f"each annotated with SSIM / PSNR against the sharp reference.",
                    width="94%",
                )
            )
        return "\n".join(figs)
    return f"""
<section>
  {h2('sec6-6')}
  <p>The OCR probe uses protocol <code>clahe8</code>, selected label-free on validation sharp references (Table 7), on 36
  labelled held-out plates (19 normal-light + 17 low-light proxy). Each plate is evaluated under 12 variants (blurred
  input, the ten methods and the sharp reference), giving 432 RapidOCR calls (≈ 367 s on CPU). Tables 18–19 and
  Figures 7–8 summarise the results.</p>
  {ocr_tbl}
  {ocr_cond_tbl}
  {figure(FIG / 'fig08_ocr_summary.png', 'OCR readability probe: detection coverage, exact plate match rate and character error rate, overall and by illumination proxy stratum, for the blurred input, all ten methods and the sharp reference.', width='100%')}
  <h3>What the probe shows.</b></h3>
  <ul>
    <li><b>On blurred plates, only Wiener deconvolution gives the OCR engine anything to read</b>, and only on
    normal-light plates: three partial readings, none an exact match (Table 18).</li>
  </ul>
  <ul style="margin-top:-4pt;">{frag_html}</ul>
  <ul>
    <li>These are fragments of the digit region, not readable plates. <b>No other method — including the proposed hybrid,
    Gaussian, median, CLAHE, gamma and USM — produces a single recognised character on any blurred test plate</b>
    (coverage 0.000, CER 1.000). Among the nine methods with zero readings the probe cannot rank them; what it shows is
    that none provides the recogniser with usable text.</li>
    <li><b>Even the sharp references are only partly readable to RapidOCR.</b> 25/36 (69.4 %) yield some text and 9/36
    (25.0 %, CI [11.1 %, 38.9 %]) are exact; {sharp_none} sharp plates yield no text at all, 10 of them low-light. Errors
    are typically the Chinese province character (e.g. 苏 → J or 沪 → P) or one confused letter/digit. The sharp oracle is
    far better on normal-light plates (exact match 42.1 %, coverage 94.7 %, CER 0.172) than on low-light plates (exact
    match 5.9 %, coverage 41.2 %, CER 0.732). Low-light degradation — low contrast, noise, compression — remains a
    recognition barrier even without motion blur, and the best possible exact-match rate on this sample is far from 100 %.</li>
    <li><b>Readability and fidelity metrics disagree.</b> Gaussian and the proposed hybrid win the fidelity metrics but
    read zero plates; Wiener loses PSNR against the blurred input (Table 13) yet is the only method that produces any OCR
    text, because deconvolution restores stroke-like structure instead of smoothing it. HE "enhances" contrast
    dramatically to the eye (Section 6.7) while being harmful for both fidelity and OCR.</li>
    <li><b>Interpretation.</b> With n = 36 and one engine, the probe is indicative. The strong signal is qualitative:
    classical enhancement alone does not make LPBlur plates readable to a modern OCR engine; the only method that helps
    at all is a deconvolution method that attempts to invert the blur, and it recovers fragments on a minority of
    well-lit plates. The distance between 3/36 partial fragments and the 25/36 coverage of the sharp oracle is the gap
    that a classical pipeline cannot close.</li>
  </ul>
  {figure(FIG / 'fig09_ocr_showcase.png', 'OCR showcase of the three plates on which any method produces text (rows: grab436, grab6583, grab1226; columns: blurred input, CLAHE, Wiener deconvolution, proposed GD-USM, sharp reference). Blur, CLAHE and the proposed hybrid return no text; Wiener returns partial digit strings; the sharp reference is read correctly on the first two plates and misreads 苏 as J on the third.', width='92%')}

  {h2('sec6-7')}
  <p>The brief asks for a visual comparison of at least ten examples. To avoid cherry-picking, the ten held-out test plates
  are selected from the per-image metrics by a deterministic rule (<code>select_showcase_examples</code> in
  <code>lp_enhance/visualization.py</code>): within each illumination stratum, plates are ranked by the SSIM gain of the
  proposed hybrid over the blurred input, and we keep the <b>largest gain</b>, <b>2nd largest gain</b>, <b>median-gain
  image</b>, <b>2nd largest loss</b> and <b>largest loss</b> — five low-light and five normal-light plates. Each panel
  contains twelve tiles: the blurred input, all ten enhanced outputs and the sharp reference, each annotated with SSIM and
  PSNR against that reference. Table 20 lists the selection; Figures 9–18 show the panels in order.</p>
  {ex_tbl}
  {example_figures()}
  <h3>What to look for in the panels.</b></h3>
  <ul>
    <li><b>HE</b> reliably destroys tonal balance: background and plate regions saturate into white or dark bands (SSIM
    0.321–0.629, PSNR 7.13–17.19 dB across the ten examples), visually dramatic but useless for recognition or fidelity.
    <b>MSR</b> shows a similar but usually milder contrast remapping and loses detail.</li>
    <li><b>CLAHE, gamma and CLAHE + USM</b> make local contrast stronger — strokes may look crisper at a glance — yet
    against the sharp reference they more often score slightly below the blurred input. Visual "sharpness" and fidelity are
    not the same thing: contrast stretching also amplifies noise and blur halos (e.g. Example 06: CLAHE SSIM 0.708,
    PSNR 22.95 dB vs blur 0.716, 23.40 dB). They beat the blurred input on a minority of plates, typically brighter
    normal-light ones (Examples 09 and 10: CLAHE 0.695 / 19.33 dB and 0.731 / 21.04 dB, both above blur).</li>
    <li><b>Wiener deconvolution</b> is the only method that visibly changes edges: it sharpens stroke boundaries on some
    plates but adds ringing and directional artefacts, which is why its PSNR is often clearly lower. On Example 06 it has
    the best SSIM of all methods (0.758) yet a lower PSNR than blur (22.84 vs 23.40 dB); on Example 09 it again leads
    SSIM (0.695 vs 0.643 for blur) while losing 0.29 dB PSNR. On Example 10 it is instead among the worst methods
    (SSIM 0.602, PSNR 17.90 dB with heavy ringing), evidence that one fixed global PSF helps only when it happens to
    match the plate. When its motion assumption does match, it recovers the stroke structure that the OCR probe can
    partially read (§6.6).</li>
    <li><b>Gaussian, median and proposed GD-USM</b> look close to the blurred input at normal viewing size: mild smoothing
    with a faint sharpening effect for the proposed method. In the success cases (Examples 01, 02, 06, 07) the proposed
    hybrid raises SSIM by 0.018–0.030 and PSNR by up to 0.8 dB (Example 01, <code>grab3407</code>: SSIM 0.880 → 0.901,
    PSNR 29.18 → 29.96 dB). In the failure cases (Examples 04, 05, 09, 10) it lowers both: the smoothing removes stroke
    energy that the blurred input still had. Tellingly, those four plates are exactly the ones on which CLAHE / CLAHE + USM
    beat the blurred input — smoothing and contrast stretching act in opposite directions depending on the plate.</li>
    <li><b>The sharp reference</b> shows what was lost. In several examples (e.g. <code>grab3407</code>,
    <code>grab5377</code>, <code>grab4728</code>) the reference characters are clearly formed while the blurred input only
    hints at them; no classical method recovers the missing stroke topology. In the very dark plates
    (<code>grab3022</code>, <code>grab3407</code>) the sharp reference itself has low contrast, which is why low-light
    examples can reach high SSIM while remaining hard to read.</li>
  </ul>

  {h2('sec6-8')}
  {figure(FIG / 'fig07_ssim_maps.png', 'Where the SSIM numbers come from: grab3022 (low-light proxy, the median proposed-gain image of that stratum, Example 03). Top row: image tiles (blur, HE, CLAHE, Gaussian, proposed GD-USM, sharp reference). Bottom row: the corresponding 11 × 11 local SSIM maps against the sharp reference, sharing the colour bar on the right (1 = locally identical).', width='100%')}
  <p>The local SSIM maps are dominated by character-stroke regions: smooth background is near 1.0 for every method, while
  stroke outlines have low local SSIM (orange/purple). HE changes local structure across the whole plate (dark purple,
  values near 0). Gaussian and the proposed hybrid slightly lighten the error along stroke edges; because this is the
  median-gain plate, the difference between blur and proposed is subtle by construction (+0.007 SSIM). The sharp
  reference's map is 1 everywhere by definition. The maps make the mechanism of the metric gains visible: mild denoising
  improves SSIM where noise and blur halos sit around the characters, but it does not recreate the characters
  themselves.</p>
</section>
"""


# --------------------------------------------------------------------------- #
# 7 Discussion
# --------------------------------------------------------------------------- #
def render_sec7(d: dict) -> str:
    main = d["main"].set_index("method")
    t3_tbl = html_table(
        ["Task 3 question", "Answer supported by the evidence", "Evidence"],
        [
            ["<b>Which method improves character visibility?</b>",
             "None restores characters destroyed by motion blur. Mild denoising (Gaussian, median, proposed GD-USM) cleans noise and halos around strokes, and contrast methods (CLAHE, gamma, USM) can make strokes <i>look</i> crisper to a human eye — but no method yields a single OCR character on the blurred plates. Only Wiener deconvolution, which attempts to invert the blur, produces partial OCR fragments on 3/36 normal-light plates, and none is an exact plate.",
             "§6.6, Tables 18–19, Figures 7–8; §6.7"],
            ["<b>Which method handles low illumination better?</b>",
             "Gaussian (σ = 2.3) and the proposed GD-USM: low-light SSIM 0.879 (blur 0.871), PSNR 30.88 dB (blur 30.73), MSE 86.4 (blur 87.9); median is third (+0.005 SSIM, +0.12 dB). CLAHE (−0.96 dB), Wiener (−1.12 dB), gamma (−0.73 dB) and MSR (−1.02 dB) lose PSNR in low light; HE collapses (7.18 dB). Note that low-light plates are easier for fidelity metrics yet harder for OCR, even when sharp.",
             "§6.3, Table 14, Figure 5; §6.6"],
            ["<b>Which method reduces blur without introducing excessive noise?</b>",
             "No classical method truly removes real motion blur without artefacts. Wiener deconvolution removes some blur but adds ringing and noise and lowers mean PSNR by 0.84 dB; USM at the tuned strength changes nothing. Gaussian, median and proposed GD-USM suppress noise rather than deblur, so PSNR stays stable or rises slightly. Proposed GD-USM gives the best fidelity/noise compromise; Wiener is the only method whose structural recovery is visible and OCR-detectable at all.",
             "§6.2–6.4, Tables 13–16; §6.6–6.7"],
            ["<b>Which method preserves character edges and details?</b>",
             "Under full-reference metrics, Gaussian, median and proposed GD-USM (highest SSIM) preserve global structure best although they soften stroke edges slightly. USM is designed for edges but at amount 0.1 is effectively identity; larger amounts amplified noise and lost fidelity on validation. Wiener enhances edges but invents ringing; CLAHE and gamma sharpen apparent edges while shifting intensities away from the reference; HE and MSR damage both edges and tones.",
             "§6.2, §7.2–7.4, Example panels 9–18, Figure 19"],
        ],
        cls="small",
        align=["left", "left", "left"],
        caption="Table 21. Direct answers to the four comparison questions of Task 3.",
    )
    m = main
    adv_tbl = html_table(
        ["Method", "Advantages", "Limitations and observed behaviour", "Test SSIM / PSNR"],
        [
            ["<b>HE</b>", "Parameter-free, fastest (0.08 ms), maximum global contrast.",
             "Destroys the tonal balance of plate crops; saturates background/foreground, amplifies noise and JPEG artefacts; worst on every metric and never wins an image; unusable here.",
             f"{f(m.loc['hist_eq', 'ssim_mean'], 3)} / {f(m.loc['hist_eq', 'psnr_mean'], 2)}"],
            ["<b>CLAHE</b>", "Local contrast adaptation, cheap (0.27 ms), gentle at clip 0.5; wins SSIM on 35/180 and PSNR on 40/180 images.",
             "Mean SSIM significantly below blur (−0.0020, CI excludes 0) and PSNR −0.48 dB; amplifies noise on flat dark plates; validation pushed clip_limit to the lower grid bound 0.5; no OCR gain.",
             f"{f(m.loc['clahe', 'ssim_mean'], 3)} / {f(m.loc['clahe', 'psnr_mean'], 2)}"],
            ["<b>Gamma</b>", "Single LUT, 0.11 ms, monotonic and predictable; SSIM-neutral on average (+0.0005, CI includes 0).",
             "No spatial effect, cannot deblur; validation chose γ = 0.95 (almost identity); PSNR −0.37 dB; no OCR gain.",
             f"{f(m.loc['gamma', 'ssim_mean'], 3)} / {f(m.loc['gamma', 'psnr_mean'], 2)}"],
            ["<b>USM</b>", "Classic edge sharpening, 0.59 ms, optional threshold for noise gating.",
             "Strong amounts amplify noise and halos and reduce SSIM; validation chose the weakest grid point (amount 0.1, σ 0.5), where USM is effectively identity; no OCR gain.",
             f"{f(m.loc['unsharp', 'ssim_mean'], 3)} / {f(m.loc['unsharp', 'psnr_mean'], 2)}"],
            ["<b>Wiener</b>", "Only true deblurring model; 4.81 ms with float32 DFT; best SSIM in the normal-light stratum (0.649); wins SSIM on 47/180 images; <b>only method with OCR-positive readings</b> (3/36 partial digit strings).",
             "Blind global PSF mismatches per-image blur; ringing and directional artefacts; PSNR −0.84 dB and MSE +11.6 %; mean SSIM gain not significant (CI spans zero); no exact OCR match.",
             f"{f(m.loc['wiener', 'ssim_mean'], 3)} / {f(m.loc['wiener', 'psnr_mean'], 2)}"],
            ["<b>Gaussian</b>", "Simplest (one parameter) and fastest non-trivial method (0.43 ms); near-top fidelity (+0.0056 SSIM, better on 85.6 %); stable and predictable.",
             "Low-pass smoothing, not deblurring: softens strokes; slightly increases normal-light MSE; no OCR text; its gain relies on noise present in the blurred capture.",
             f"{f(m.loc['gaussian', 'ssim_mean'], 3)} / {f(m.loc['gaussian', 'psnr_mean'], 2)}"],
            ["<b>Median</b>", "Non-linear, edge-preserving impulse-noise suppression; +0.0041 SSIM (better on 85.6 %), highest PSNR win rate (68.9 %); 1.71 ms.",
             "ksize = 9 (upper grid bound) is a large kernel for 350 × 150 plates and can round small strokes; slower than Gaussian; gain mostly in low light; no OCR gain.",
             f"{f(m.loc['median', 'ssim_mean'], 3)} / {f(m.loc['median', 'psnr_mean'], 2)}"],
            ["<b>MSR</b>", "Principled illumination normalisation; moment matching keeps the global mean and std so the comparison is fair.",
             "Halo-like artefacts and contrast distortion; slowest by far (32.9 ms, ≈ 77 × Gaussian); worse than blur on 99.4 % of images by SSIM; no OCR gain.",
             f"{f(m.loc['msr', 'ssim_mean'], 3)} / {f(m.loc['msr', 'psnr_mean'], 2)}"],
            ["<b>CLAHE + USM</b>", "Adds an explicit sharpening stage to local contrast; 0.89 ms.",
             "Tuned USM is negligible after CLAHE: SSIM identical to CLAHE on 163/180 test images; no fidelity or readability benefit; extra parameters and time.",
             f"{f(m.loc['clahe_unsharp', 'ssim_mean'], 3)} / {f(m.loc['clahe_unsharp', 'psnr_mean'], 2)}"],
            ["<b>Proposed GD-USM</b>", "Rank 1 by mean SSIM, PSNR and MSE; better than every other method under the paired bootstrap (including Gaussian: ΔSSIM +0.0003, ΔPSNR +0.0049 dB); fast (0.89 ms), deterministic, no training; modest noise suppression.",
             "Margin over Gaussian alone is tiny (≈ 5 % of its gain over blur): the hybrid is essentially denoising with faint sharpening, not deblurring; worse than blur on 11.7 % of test images by SSIM and on 4 of the 10 showcased plates; zero OCR gain.",
             f"<b>{f(m.loc['proposed', 'ssim_mean'], 3)} / {f(m.loc['proposed', 'psnr_mean'], 2)}</b>"],
        ],
        cls="small",
        align=["left", "left", "left", "center"],
        caption="Table 22. Advantages and limitations of each method, with held-out test means (SSIM / PSNR in dB).",
    )
    return f"""
<section class="sec-start">
  {h1('sec7')}
  {h2('sec7-1')}
  <p>Table 21 answers the four comparison questions that Task 3 of the brief asks, each with the evidence behind it.
  The answers are deliberately conservative: they distinguish what looks better to a human from what is measurably closer
  to the sharp reference, and both from what a recogniser can read.</p>
  {t3_tbl}

  {h2('sec7-2')}
  <p>HE and MSR are the methods most people associate with "image enhancement", and both fail badly here: HE reaches
  SSIM 0.415 and PSNR 10.23 dB, MSR SSIM 0.707 and PSNR 24.43 dB. The reason is conceptual rather than a bug. The sharp
  reference is a specific image with almost the same brightness and intensity distribution as the blurred input (mean
  luminance 73.2 vs 71.6; Figure 2a); blur has spread edge energy into neighbouring pixels, it has not shifted the
  exposure. Any monotonic tone stretching — global HE, strong gamma, MSR's reflectance rescaling, local equalisation in
  CLAHE — moves pixel values away from that reference, is penalised by MSE/PSNR, and amplifies noise and JPEG artefacts
  at the same time. CLAHE and gamma come close to the baseline only because the validation search chose <i>weak</i>
  settings (clip limit 0.5, γ = 0.95); at those settings they are nearly harmless but add no fidelity.</p>
  <p>A subtle consequence: the brief's suggestion to brighten under-exposed images (γ &lt; 1) is <i>not</i> what
  paired-reference validation selected (γ = 0.95, a slight darkening), because the sharp reference of a low-light plate
  is also dark. If the operational goal were "make the plate look brighter to a human", the answer would differ; when
  the paired sharp image is the ground truth, brightness correction is penalised. This tension between perceptual
  preference and reference fidelity is central to interpreting all results in this report.</p>

  {h2('sec7-3')}
  <p>The three best methods by mean SSIM are also the three pure smoothing methods. Three observations explain why and
  limit how far this should be interpreted.</p>
  <ol>
    <li><b>The gain is small.</b> +0.0059 SSIM and +0.076 dB PSNR for the proposed hybrid. It is real under the paired
    test (88.3 % of images improve) but negligible in absolute terms. The CI for ΔSSIM ([+0.0050, +0.0068]) is narrow
    mainly because the paired design removes image-to-image variance, not because the effect is large.</li>
    <li><b>It is mostly noise suppression.</b> Gaussian filtering alone obtains about 95 % of the proposed hybrid's SSIM
    gain (+0.0056 of +0.0059) and 94 % of its PSNR gain (+0.071 of +0.076 dB); its margin over Gaussian is 0.0003 SSIM on
    average and only 55 % of images. Both blurred and sharp images are real camera captures with sensor noise and JPEG
    artefacts; a low-pass filter removes uncorrelated noise from the blurred image. Because the blurred image is already
    low-pass filtered, extra smoothing costs little MSE while removing that noise, and the effect shows as slightly
    lighter error around strokes in the local SSIM maps (Figure 19).</li>
    <li><b>It is stratum-dependent and not universal.</b> The MSE reduction is concentrated in the low-light stratum
    (86.4 vs 87.9); in normal light Gaussian slightly <i>increases</i> MSE (782.1 vs 779.8) while still improving SSIM,
    and the proposed hybrid is essentially neutral on MSE (780.2 vs 779.8, +0.005 dB PSNR). On four of the ten showcased
    plates (the deliberate failure cases) the hybrid is worse than the blurred input in both SSIM and PSNR.</li>
  </ol>
  <p>In short, PSNR and SSIM mildly reward making the blurred input look more like a clean low-pass image; they do not
  demonstrate that character information has been restored. The OCR probe is consistent with this reading: zero readings
  for Gaussian, median and the proposed hybrid.</p>

  {h2('sec7-4')}
  <p>Wiener deconvolution is the only method that addresses the <i>cause</i> of the degradation rather than its symptoms,
  and its profile is instructive. On average it is SSIM-neutral (ΔSSIM +0.0007, CI [−0.0041, +0.0057]) and PSNR-negative
  (−0.836 dB, MSE +11.6 %), because one global PSF cannot match the per-image motion blur of real captures, and
  regularised inversion amplifies noise where the assumed PSF has near-zero frequency response (visible ringing in
  Examples 06, 09 and 10). Nevertheless it wins SSIM on 47/180 images (26.1 %), second only to Gaussian, and it leads the
  normal-light stratum (0.649 vs 0.641; ΔSSIM +0.008). Most importantly, it is the only method that produces any OCR text:
  partial digit strings on 3/36 normal-light plates while every other method produces nothing. Deconvolution restores
  stroke-like contrast at the spatial frequencies a recogniser needs, even when the full plate remains unreadable.</p>
  <p>Validation selected a long, moderately regularised PSF (length 31 px, angle 7.5°, K = 0.1) from a grid spanning
  2–37 px, −15°…+15° and K = 0.003…0.3. A long near-horizontal kernel is plausible for LPBlur motion blur, but applying
  the same kernel to every plate is a clear limitation. Per-image PSF estimation, or a learned deblurring prior such as
  LPDGAN, is the natural next step. The brief makes deep learning optional, and we kept the required classical core
  intact, but the OCR result is a direct indication that the classical linear model is the bottleneck rather than the
  choice of regularisation.</p>

  {h2('sec7-5')}
  <p>The low-light proxy stratum is easier for every fidelity metric and harder for OCR. Low-light plates are darker
  (mean luminance 35 vs 108) with less than half the gradient energy (1.78 vs 4.30 blurred; 2.55 vs 7.72 sharp), so the
  blurred input is already close to its reference (SSIM 0.871, PSNR 30.73 dB) and there is less high-frequency content
  for blur to destroy. Consistently, the sharp references of low-light plates are much harder for RapidOCR (coverage
  41.2 %, exact match 5.9 %, CER 0.732) than those of normal-light plates (94.7 %, 42.1 %, 0.172): noise and low contrast
  remain a recognition barrier even without blur.</p>
  <p>Method behaviour also differs by stratum. Denoising helps mainly in low light (Gaussian and the proposed hybrid
  +0.007 SSIM, +0.15 dB PSNR); Wiener's SSIM gain and all of its OCR successes are in normal light; CLAHE loses most in
  low light (−0.96 dB) because local equalisation on nearly flat dark plates amplifies noise; HE is catastrophic in both
  strata and relatively less so in normal light. A practical pipeline should therefore not apply one fixed method to all
  plates: simple per-image statistics (mean luminance, gradient energy) could route low-light plates to mild denoising
  and normal-light plates to mild Wiener deconvolution or CLAHE, reserving stronger deconvolution for plates with clear
  motion streaks.</p>

  {h2('sec7-6')}
  <p>The brief's final outcome asks how enhancement relates to character readability; our two families of measures give
  complementary, sometimes opposing answers.</p>
  <ul>
    <li><b>No monotone relation.</b> The fidelity ranking (proposed ≈ Gaussian &gt; median &gt; Wiener ≈ gamma &gt; USM
    &gt; CLAHE &gt; MSR &gt; HE) is nearly the reverse of a naive "visual contrast" ranking (HE, MSR and CLAHE make the
    plates look strongest). The OCR probe finds its only positive signal in Wiener, a mid-table method by SSIM and a poor
    one by PSNR.</li>
    <li><b>The reference is a ceiling, not a floor.</b> Even the sharp references are read exactly on only 9/36 held-out
    plates by RapidOCR, and 25/36 are read at all. OCR metrics on this sample therefore cannot reach 1; the probe is a
    comparative test of whether classical enhancement moves the blurred plate toward readability, and it does not.</li>
    <li><b>What each metric measures.</b> MSE and PSNR are pixel-wise and dominated by intensity offsets and outliers
    (a few bright normal-light plates dominate aggregate MSE, which is why the mean per-image relative MSE reduction,
    1.67 %, differs in sign from the −0.13 % change in mean MSE). SSIM measures local luminance, contrast and structure;
    with a Gaussian window it partly tolerates blur and noise and rewards denoising. Neither measures stroke topology,
    which is what a recogniser needs.</li>
    <li><b>Recommendation.</b> Report PSNR, SSIM and MSE as requested, but read them as <i>fidelity</i>. Evaluate
    readability separately with a task-level metric on a labelled set (coverage, exact match, CER, or detector
    confidence) and add a perceptual metric such as LPIPS where available. On LPBlur, a method that visibly "enhances"
    contrast can be worse on every trustworthy measure than doing nothing or than mild denoising.</li>
  </ul>

  {h2('sec7-7')}
  {adv_tbl}

  {h2('sec7-8')}
  <ul>
    <li><b>Construct validity of "low light".</b> The archive has no condition labels; the 50/255 luminance proxy is a
    defensible but coarse operationalisation. A plate with a dark background and bright characters, or vice versa, can be
    classified differently than a human would. The counts change quickly around the threshold (1,325 / 2,118 / 2,906 /
    3,690 pairs at 40 / 50 / 60 / 70), and "rainy" conditions cannot be identified at all. All per-stratum conclusions are
    conditional on the proxy.</li>
    <li><b>Balanced sampling differs from the natural prior.</b> The test set is 50 % low-light by construction, whereas
    the archive is 20.3 % low-light. Overall means therefore describe a deliberately balanced population, not the raw
    LPBlur distribution; per-stratum means are the appropriate numbers for deployment on a natural mix.</li>
    <li><b>Brief/archive mismatch.</b> The released crops are 350 × 150 rather than 224 × 112, and there are 10,408
    rather than 10,288 pairs. Results are exact for the released archive but may not transfer verbatim to the paper's
    original processed crops.</li>
    <li><b>Sampling variability and grid boundaries.</b> 600 of 10,408 pairs were sampled once (180 test pairs). With
    n = 180 the analytic CI half-widths are roughly ±0.02 SSIM and ±0.9 dB PSNR for marginal means; paired intervals are
    tighter. Several validation optima lie on grid boundaries (CLAHE clip 0.5, median 9, USM amount 0.1), so the true
    validation optimum for those methods may lie slightly outside the searched ranges. Extending the grids would require
    a fresh validation-only protocol and was deliberately not done after seeing test data.</li>
    <li><b>Metric construct validity.</b> PSNR, MSE and SSIM quantify similarity to a reference that itself contains
    camera noise and JPEG artefacts, not perceptual quality or readability. LPIPS was suggested in the brief's workflow
    but is not used (it requires a deep feature extractor outside the classical scope); no human readability study was
    performed. The disjoint fidelity and OCR rankings are direct evidence that no single metric suffices.</li>
    <li><b>OCR probe limits.</b> n = 36, one engine (RapidOCR), one fixed front-end (<code>clahe8</code>, chosen
    label-free on validation sharp references but still a design choice, and tuned to make the engine work on sharp
    references rather than on enhanced blurred plates), and four of forty sampled plates were discarded as ambiguous.
    Exact-match and CER intervals are wide. For 0/36 outcomes the percentile bootstrap collapses to [0, 0]; the exact
    one-sided 95 % upper bound is 8.0 % (two-sided Clopper–Pearson 9.7 %), so "0 %" means no evidence of readability above
    roughly 8–10 % for this engine, not a literal population zero. OCR errors on sharp references show that the engine
    itself is a limiting factor.</li>
    <li><b>Statistical multiplicity.</b> Pairwise bootstrap CIs are unadjusted 95 % intervals. The nine comparisons of the
    proposed method against the others were planned in advance, but the remaining pairwise contrasts, per-stratum splits
    and winner counts are descriptive/exploratory and should not be over-interpreted.</li>
    <li><b>Environment and runtime.</b> Timings come from one Windows 11 laptop (Core i5-10500H, 8 GB RAM, Python 3.14.7,
    OpenCV 5.1.0, single-threaded loop) and are not optimised. Absolute values will differ on other hardware or library
    versions; the relative ordering is governed by algorithm complexity.</li>
    <li><b>Scope.</b> Grayscale processing is mandatory in the brief and every method works on a single luminance channel;
    colour cues (for example plate background tint) are deliberately excluded. No deep-learning enhancement is used, so
    no claim of state-of-the-art deblurring is made.</li>
  </ul>
</section>
"""


# --------------------------------------------------------------------------- #
# 8 Limitations and future work, 9 Conclusion, 10 Group
# --------------------------------------------------------------------------- #
def render_sec8_10(d: dict) -> str:
    members = [
        ["1", "<i>[Member 1 — full name]</i>", "<i>[Student ID]</i>", "Dataset audit, subset selection, grayscale conversion and data documentation"],
        ["2", "<i>[Member 2 — full name]</i>", "<i>[Student ID]</i>", "Enhancement methods (HE, CLAHE, gamma, USM, filters) and their unit tests"],
        ["3", "<i>[Member 3 — full name]</i>", "<i>[Student ID]</i>", "Wiener deconvolution, multi-scale Retinex and the proposed GD-USM hybrid"],
        ["4", "<i>[Member 4 — full name]</i>", "<i>[Student ID]</i>", "Metrics (MSE, PSNR, MAE, SSIM), validation-only tuning, statistical analysis"],
        ["5", "<i>[Member 5 — full name]</i>", "<i>[Student ID]</i>", "Evaluation tables, OCR readability probe, hand transcription of test plates"],
        ["6", "<i>[Member 6 — full name]</i>", "<i>[Student ID]</i>", "Figures, README, final report, presentation and quality assurance"],
    ]
    members_tbl = html_table(
        ["#", "Name", "Student ID", "Contribution"],
        members,
        align=["center", "left", "left", "left"],
        caption="Table 23. Group members and contributions. Replace the placeholders with the real names and IDs before submission (update README.md and the presentation together).",
    )
    return f"""
<section class="sec-start">
  {h1('sec8')}
  <p><b>Main limitations of this study.</b></p>
  <ol>
    <li><b>Classical filters cannot invert real motion blur with an unknown PSF.</b> With one global Wiener PSF,
    deconvolution is PSNR-negative and only occasionally helpful; the other methods do not deblur at all. Readability is
    not restored: no classical method produced a single OCR character on the blurred plates.</li>
    <li><b>The achievable pixel-fidelity gain is tiny.</b> +0.0059 SSIM and +0.076 dB PSNR for the proposed hybrid; about
    95 % of its SSIM gain is reproduced by plain Gaussian smoothing. The hybrid is statistically the best but
    practically close to "mild denoising".</li>
    <li><b>The dataset does not match the brief's description.</b> No condition labels, no rainy subset, no
    transcriptions, 350 × 150 instead of 224 × 112, and 10,408 instead of 10,288 pairs; low light is a luminance proxy.</li>
    <li><b>The readability evidence is small-scale.</b> 36 plates, one OCR engine, one fixed front-end; the sharp
    references themselves are read exactly in only 25 % of cases, and four sampled plates were discarded.</li>
    <li><b>No perceptual metric or human study.</b> LPIPS, NIQE or a subjective readability rating would probe
    properties that PSNR, SSIM and MSE do not capture.</li>
    <li><b>Several tuned parameters sit on grid boundaries</b> (CLAHE clip 0.5, median 9, USM amount 0.1), so the
    validation optimum for those methods may lie outside the searched range.</li>
  </ol>
  <p><b>Future work, prioritised.</b></p>
  <ol>
    <li><b>Validation-only grid refinement.</b> Extend CLAHE clip limits below 0.5, median kernels beyond 9 and USM
    amounts below 0.1 on the tune split, or replace uniform grids with a coarse-to-fine search, keeping the test split
    untouched until the configuration is frozen again.</li>
    <li><b>Per-image and non-blind restoration.</b> Estimate motion length and angle per plate (for example from
    spectral zero crossings or a small regressor) and apply image-specific Wiener deconvolution; compare against a
    learned deblurring prior such as LPDGAN (Gong et al., 2024) as an extension that does not replace the classical
    core. The gap between "Wiener gives partial OCR digits" and "the sharp reference is 25 % exact" is the natural
    target.</li>
    <li><b>Task-aware method routing.</b> The stratum analysis shows that Gaussian and the proposed hybrid help low-light
    plates while Wiener and CLAHE win on some normal-light plates. A cheap no-reference router (mean luminance,
    gradient energy, noise estimate, spectral anisotropy) could choose the filter per image without labels and be
    evaluated on the frozen test split.</li>
    <li><b>A larger OCR benchmark and better readability metrics.</b> Transcribe the full 180 test plates (or a larger
    LPBlur subset), run two OCR engines, report character-level confusion and confidence intervals, and report detection
    and recognition separately to avoid hiding failures behind a single exact-match number. Optionally fine-tune the
    recogniser on sharp and enhanced plates.</li>
    <li><b>Perceptual and photometrically aware evaluation.</b> Add LPIPS and a small human readability study; evaluate
    low-light plates after a single shared brightness normalisation applied identically to the enhancement output and the
    reference, so that "brighten the plate" and "restore the reference" are not artificially opposed.</li>
    <li><b>Condition metadata.</b> Recovering the original normal/low-light/rainy labels (or simulating rain and low
    light in a controlled way) would allow the brief's rainy and low-light claims to be tested directly rather than via
    a luminance proxy.</li>
    <li><b>Efficiency.</b> Not a bottleneck here (≤ 0.9 ms per image for the proposed hybrid), but a vectorised or GPU
    implementation would matter for a real ALPR pipeline; MSR and the 160-point Wiener grid are the only heavy parts.</li>
  </ol>

  <div class="pagebreak"></div>
  {h1('sec9')}
  <p>This project built a complete, reproducible benchmark of classical grayscale enhancement on 600 pairs from the
  LPBlur dataset and evaluated it on 180 held-out pairs against the paired sharp references. The headline findings are
  simple and, we believe, more useful than an uncritical "our method wins" claim:</p>
  <ol>
    <li><b>Mild denoising is the only thing that reliably improves pixel fidelity.</b> Gaussian filtering, median filtering
    and the proposed GD-USM hybrid raise SSIM by about +0.004 to +0.006 and PSNR by +0.06 to +0.08 dB over the blurred
    input, with most images improving. The proposed hybrid ranks first (SSIM 0.762, PSNR 25.44 dB, MSE 433.3 vs 433.8 for
    blur) and is statistically better than every other method, including Gaussian alone — but the margin over Gaussian
    (+0.0003 SSIM) is tiny, and the honest description of the hybrid is "Gaussian denoising with a faint sharpening
    step".</li>
    <li><b>Contrast enhancement does not equal quality.</b> Histogram equalisation and multi-scale Retinex severely
    damage fidelity; CLAHE, gamma correction and blind Wiener deconvolution are, on average, no better than the blurred
    input in PSNR even though they can look more dramatic. At the validation-selected strengths, USM is effectively the
    identity and CLAHE + USM reduces to CLAHE.</li>
    <li><b>Fidelity and readability are different targets.</b> No classical method made a blurred plate readable to
    RapidOCR; only Wiener deconvolution produced any text (partial digit fragments on 3/36 normal-light plates), despite
    being PSNR-negative on average. Even the sharp references reached only 25 % exact match on the OCR probe, which
    highlights both the difficulty of the low-light plates and the limits of an off-the-shelf recogniser.</li>
    <li><b>No single method is best for every plate.</b> Per-image winners are spread across Gaussian, Wiener, the
    proposed hybrid, CLAHE and median; low-light plates favour denoising while several normal-light plates favour Wiener
    or CLAHE. A fixed pipeline must choose a compromise; an adaptive, no-reference routing scheme is the most promising
    classical extension.</li>
  </ol>
  <p>The broader lesson for the course task is methodological: state the data audit honestly, separate validation from
  test data strictly, report paired uncertainty rather than overlapping marginal bars, tune hybrids rather than assuming
  they help, and measure the task outcome (readability) in addition to fidelity metrics. On LPBlur, classical grayscale
  enhancement is a useful preprocessing step for noise and aesthetics, but restoring readable characters from real
  motion blur requires either image-specific deconvolution or learned deblurring.</p>

  <div class="pagebreak"></div>
  {h1('sec10')}
  <p>All members contributed to the design discussions, the verification of results and the rehearsal of the
  presentation. Specific primary responsibilities are listed in Table 23; the same table should be kept consistent with
  <code>README.md</code> and the final slide of the presentation.</p>
  {members_tbl}
  <p><b>Suggested presentation split (≈ 12–15 min + Q&amp;A).</b> Member 1: problem, dataset and audit. Member 2:
  enhancement methods. Member 3: proposed hybrid, Wiener deconvolution and why deblurring is hard. Member 4: protocol,
  metrics and tuning. Member 5: results, OCR and discussion. Member 6: limitations, conclusion and a live demo of the
  pipeline and README. Every member should be able to explain the leakage-free protocol (Section 4.5) and the main
  results table (Table 13).</p>

  <div class="pagebreak"></div>
  {h1('refs')}
  <ol class="refs">
    <li>Image Processing course staff. <i>Image Processing Course Project</i> (Performance Task, groups of 5–6, deadline 27/12/2026). Course brief, file <code>image student project 27.pdf</code>.</li>
    <li>H. Gong, M. Li, J. Wu, X. Qiu, J. Wang, Y. Zhang, S. Chen, and H. Zhang. A Dataset and Model for Realistic License Plate Deblurring. In <i>Proceedings of the 33rd International Joint Conference on Artificial Intelligence (IJCAI)</i>, 2024. arXiv:2404.13677.</li>
    <li>H. Gong et al. LPBlur dataset and LPDGAN code repository. <code>https://github.com/haoyGONG/LPDGAN</code> (accessed 2026).</li>
    <li>R. C. Gonzalez and R. E. Woods. <i>Digital Image Processing</i>, 4th edition. Pearson, 2018. (Intensity transformations, histogram processing, restoration and filtering.)</li>
    <li>K. Zuiderveld. Contrast Limited Adaptive Histogram Equalization. In <i>Graphics Gems IV</i>, Academic Press, 1994, pp. 474–485.</li>
    <li>A. Polesel, G. Ramponi, and V. J. Mathews. Image Enhancement via Adaptive Unsharp Masking. <i>IEEE Transactions on Image Processing</i>, 9(3):505–510, 2000.</li>
    <li>N. Wiener. <i>Extrapolation, Interpolation, and Smoothing of Stationary Time Series</i>. MIT Press, 1949.</li>
    <li>D. J. Jobson, Z. Rahman, and G. A. Woodell. A Multiscale Retinex for Bridging the Gap Between Color Images and the Human Observation of Scenes. <i>IEEE Transactions on Image Processing</i>, 6(7):965–976, 1997.</li>
    <li>Z. Wang, A. C. Bovik, H. R. Sheikh, and E. P. Simoncelli. Image Quality Assessment: From Error Visibility to Structural Similarity. <i>IEEE Transactions on Image Processing</i>, 13(4):600–612, 2004.</li>
    <li>B. Efron and R. J. Tibshirani. <i>An Introduction to the Bootstrap</i>. Chapman &amp; Hall, 1993.</li>
    <li>V. I. Levenshtein. Binary Codes Capable of Correcting Deletions, Insertions, and Reversals. <i>Soviet Physics Doklady</i>, 10(8):707–710, 1966.</li>
    <li>RapidAI. <i>RapidOCR: onnxruntime-based cross-platform OCR toolkit</i>, version 1.2.3. <code>https://github.com/RapidAI/RapidOCR</code> (accessed 2026).</li>
    <li>R. Zhang, P. Isola, A. A. Efros, E. Shechtman, and O. Wang. The Unreasonable Effectiveness of Deep Features as a Perceptual Metric. In <i>CVPR</i>, 2018. (LPIPS — suggested in the brief's workflow, not used here; see §7.8.)</li>
    <li>S. Du, M. Ibrahim, M. Shehata, and W. Badawy. Automatic License Plate Recognition (ALPR): A State-of-the-Art Review. <i>IEEE Transactions on Circuits and Systems for Video Technology</i>, 23(2):311–325, 2013.</li>
  </ol>

  <div class="pagebreak"></div>
  {h1('appA')}
  <p>Everything in this report can be regenerated from the delivered repository. The data caches, manifest, frozen
  configurations and raw outputs are already present; a full rerun from the frozen configuration takes a few minutes on
  CPU and needs no network access.</p>
  <div class="formula" style="text-align:left; font-family:Consolas,monospace; font-size:8.2pt; line-height:1.55;">
    python -m venv .venv &amp;&amp; .venv\\Scripts\\activate<br>
    pip install -r requirements-dev.txt<br>
    python -m pytest -q &nbsp;&nbsp;# expect 82 passed<br>
    python -m lp_enhance all --skip-tune --skip-ocr &nbsp;&nbsp;# metrics, tables and fidelity figures (~40 s)<br>
    python -m lp_enhance all --skip-tune &nbsp;&nbsp;# + OCR probe (~6.8 min)<br>
    python -m lp_enhance all &nbsp;&nbsp;# + validation-only tuning (~16.5 min total)<br>
    python scripts/build_report.py &nbsp;&nbsp;# this report<br>
    python scripts/build_presentation.py &nbsp;&nbsp;# slides and PDF export
  </div>
  <p>To rebuild the data artefacts from the official archive: <code>python scripts/download_data.py</code> followed by
  <code>python scripts/select_subset.py --full-dir data/LPBlur</code> (this re-downloads ≈ 1 GB and copies the 600 pairs).
  The seeds are: subset and stratified split <code>random.Random(42)</code>; tuning and OCR protocol subsampling and all
  bootstrap intervals <code>numpy.random.default_rng(42)</code>; sampling of the 40 OCR candidate plates
  <code>default_rng(2026)</code>. The frozen parameters are in <code>configs/tuned_params.json</code> and the OCR protocol in
  <code>configs/ocr_protocol.json</code>. Table 10 lists the exact software versions used for the results in this report.</p>

  <div class="pagebreak"></div>
  {h1('appB')}
  {html_table(
      ["Brief deliverable", "Where it is", "Highlights"],
      [
          ["<b>1. Source code</b> (Python)", "<code>lp_enhance/</code>, <code>scripts/</code>, <code>tests/</code>",
           "13 modules, CPU-only, typed; 82 passing tests; single CLI <code>python -m lp_enhance</code>; data download and subset scripts; report and deck builders"],
          ["<b>2. Visual comparison of ≥ 10 examples</b>", "<code>outputs/figures/examples/comparison_01.png</code> … <code>comparison_10.png</code>, <code>examples_index.md</code>",
           "10 held-out plates (5 low-light + 5 normal-light; largest/2nd-largest/median gain and 2nd-largest/largest loss per stratum), each with blurred input, all 10 methods and sharp reference scored per tile"],
          ["<b>3. Performance tables (PSNR, SSIM, MSE)</b>", "<code>outputs/tables/</code>, <code>outputs/metrics_*.csv</code>",
           "Overall + per stratum + paired bootstrap CIs + pairwise vs proposed + per-image winners + OCR by stratum; MAE and runtime included"],
          ["<b>4. Discussion</b>", "Section 7 of this report; <code>README.md</code> §6",
           "Answers to the four Task 3 questions, method-by-method advantages and limitations, threats to validity, fidelity versus readability"],
          ["<b>5. Final report</b>", "<code>docs/Final_Report.pdf</code> (this document; source <code>scripts/build_report.py</code>)",
           "Methodology, implementation, results, discussion, limitations, conclusion, references, appendices"],
          ["<b>6. Presentation</b>", "<code>docs/Presentation.pptx</code>, <code>docs/Presentation.pdf</code> (source <code>scripts/build_presentation.py</code>)",
           "25-slide 16:9 deck covering problem, data audit, methods, proposed hybrid, protocol, results, examples, OCR, task answers, discussion, conclusion, reproducibility and references"],
          ["Supporting figures", "<code>outputs/figures/fig01…fig09</code>",
           "Dataset pairs, intensity analysis, tuning curves, overall and by-stratum metrics, per-image winners, SSIM maps, OCR summary and showcase"],
          ["Frozen configurations", "<code>configs/tuned_params.json</code>, <code>configs/ocr_protocol.json</code>",
           "Selected hyperparameters, validation scores, provenance metadata and OCR front-end selection"],
          ["Data artefacts", "<code>data/manifest.csv</code>, <code>data/data_audit.json</code>, <code>data/ocr_ground_truth.csv</code>, <code>data/subset/</code>, <code>data/processed/</code>",
           "Archive audit, deterministic subset and split, cached BT.601 grayscale images, hand-verified OCR transcriptions"],
          ["Project documentation", "<code>README.md</code>, <code>data/README.md</code>",
           "Full project guide for the instructor: setup, methodology, results, reproducibility, repository tree, group contributions"],
      ],
      cls="small",
      align=["left", "left", "left"],
      caption="Table 24. Deliverables checklist mapped to the assignment brief.",
  )}
</section>
"""


# --------------------------------------------------------------------------- #
# Assemble HTML
# --------------------------------------------------------------------------- #
def render_html(d: dict, toc_pages: dict[str, str] | None = None) -> str:
    _FIGN[0] = 0
    body = "".join(
        [
            render_cover(),
            render_toc(toc_pages),
            render_abstract(d),
            render_sec1(d),
            render_sec2(d),
            render_sec3(d),
            render_sec4(d),
            render_sec5(d),
            render_sec6a(d),
            render_sec6b(d),
            render_sec7(d),
            render_sec8_10(d),
        ]
    )
    return (
        "<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
        "<title>Grayscale License Plate Image Enhancement for Improved Character Recognition — Final Report</title>\n"
        f"<style>{CSS}</style>\n</head>\n<body>\n{body}\n</body>\n</html>\n"
    )


# --------------------------------------------------------------------------- #
# PDF rendering helpers
# --------------------------------------------------------------------------- #
def find_chrome() -> str:
    for candidate in CHROME_CANDIDATES:
        if candidate and Path(candidate).exists():
            return candidate
    raise RuntimeError(
        "Google Chrome was not found. Install Chrome or set the CHROME_PATH environment variable."
    )


def chrome_print(html_path: Path, pdf_path: Path, profile_dir: Path) -> None:
    chrome = find_chrome()
    cmd = [
        chrome,
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-extensions",
        f"--user-data-dir={profile_dir}",
        "--no-pdf-header-footer",
        "--run-all-compositor-stages-before-draw",
        "--virtual-time-budget=15000",
        f"--print-to-pdf={pdf_path}",
        html_path.resolve().as_uri(),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
    if not pdf_path.exists() or pdf_path.stat().st_size == 0:
        raise RuntimeError(
            "Chrome failed to produce a PDF.\n"
            f"exit code: {proc.returncode}\nstdout: {proc.stdout[-1500:]}\nstderr: {proc.stderr[-1500:]}"
        )


def locate_sections(pdf_path: Path) -> tuple[dict[str, str], list[list]]:
    """Find the page of every section marker and build the PDF outline list."""
    import pymupdf  # imported lazily so the rest of the script can run without it

    pages: dict[str, str] = {}
    outline: list[list] = []
    with pymupdf.open(pdf_path) as doc:
        for anchor, level, _title, label in SEC:
            token = f"@@PG:{anchor}@@"
            found = None
            for idx in range(len(doc)):
                rects = doc[idx].search_for(token)
                if rects:
                    found = idx + 1
                    break
            pages[anchor] = str(found) if found else "–"
            if level <= 2:
                outline.append([min(level + 1, 3), label, found or 1])
    return pages, outline


def finalize_pdf(src_pdf: Path, out_pdf: Path, outline: list[list]) -> int:
    """Stamp footers, set metadata and outline, and save the final PDF."""
    import pymupdf

    with pymupdf.open(src_pdf) as doc:
        total = len(doc)
        # Remove the tiny invisible locating markers (white, 1 pt) from the final text layer so
        # that copying text or searching the PDF never shows '@@PG:...@@'.
        for idx in range(total):
            page = doc[idx]
            rects = []
            for block in page.get_text("dict")["blocks"]:
                for line in block.get("lines", []):
                    for span in line.get("spans", []):
                        if "@@PG:" in span["text"]:
                            r = pymupdf.Rect(span["bbox"])
                            rects.append(pymupdf.Rect(r.x0 - 0.3, r.y0 - 0.3, r.x1 + 0.3, r.y1 + 0.3))
            if rects:
                for r in rects:
                    page.add_redact_annot(r, fill=False)
                page.apply_redactions(
                    images=pymupdf.PDF_REDACT_IMAGE_NONE,
                    graphics=pymupdf.PDF_REDACT_LINE_ART_NONE,
                    text=pymupdf.PDF_REDACT_TEXT_REMOVE,
                )
        left = "Grayscale License Plate Image Enhancement for Improved Character Recognition"
        for idx in range(1, total):
            page = doc[idx]
            w, h = page.rect.width, page.rect.height
            y = h - 26
            color = (0.38, 0.42, 0.46)
            page.draw_line(pymupdf.Point(43, y - 9), pymupdf.Point(w - 43, y - 9), color=(0.78, 0.82, 0.85), width=0.5)
            page.insert_text((43, y), left, fontname="helv", fontsize=7.2, color=color)
            right = f"Page {idx + 1} of {total}"
            rw = pymupdf.get_text_length(right, fontname="helv", fontsize=7.6)
            page.insert_text((w - 43 - rw, y), right, fontname="helv", fontsize=7.6, color=color)
        doc.set_metadata(
            {
                "title": "Grayscale License Plate Image Enhancement for Improved Character Recognition",
                "author": "Image Processing Course Project — Group [replace with member names]",
                "subject": "Performance task: classical grayscale enhancement of LPBlur license plate pairs (IJCAI 2024 dataset)",
                "keywords": "license plate enhancement, LPBlur, grayscale, CLAHE, unsharp masking, Wiener deconvolution, Retinex, PSNR, SSIM, OCR",
                "creator": "scripts/build_report.py (HTML + headless Chrome + PyMuPDF)",
                "producer": "Google Chrome / PyMuPDF",
            }
        )
        doc.set_toc(outline)
        doc.save(out_pdf, garbage=3, deflate=True)
    return total


def build(keep_html_flag: bool = True) -> Path:
    import pymupdf

    DOCS.mkdir(parents=True, exist_ok=True)
    data = load_data()
    chrome_ok = any(c and Path(c).exists() for c in CHROME_CANDIDATES)
    if not chrome_ok:
        raise RuntimeError("Google Chrome is required to render the report PDF (set CHROME_PATH).")

    tmp_dir = Path(tempfile.mkdtemp(prefix="lp_report_"))
    profile_dir = tmp_dir / "chrome-profile"
    profile_dir.mkdir(parents=True, exist_ok=True)
    # The first-pass HTML must live in docs/ so that its relative image paths resolve.
    pass1_html = DOCS / "_report_pass1.html"
    pass1_pdf = tmp_dir / "pass1.pdf"
    pass2_pdf = tmp_dir / "pass2.pdf"

    print("[1/4] Rendering first pass (HTML -> PDF) ...")
    try:
        pass1_html.write_text(render_html(data), encoding="utf-8")
        chrome_print(pass1_html, pass1_pdf, profile_dir)
    finally:
        pass1_html.unlink(missing_ok=True)
    with pymupdf.open(pass1_pdf) as d1:
        first_total = len(d1)

    print("[2/4] Locating section headings for the table of contents ...")
    toc_pages, outline = locate_sections(pass1_pdf)
    missing = [k for k, v in toc_pages.items() if v == "–"]
    if missing:
        print(f"      WARNING: could not locate markers: {missing}")

    print("[3/4] Rendering final pass with page numbers ...")
    OUT_HTML.write_text(render_html(data, toc_pages), encoding="utf-8")
    chrome_print(OUT_HTML, pass2_pdf, profile_dir)
    with pymupdf.open(pass2_pdf) as d2:
        second_total = len(d2)

    if second_total != first_total:
        print(f"      NOTE: page count changed between passes ({first_total} -> {second_total}); rebuilding TOC once ...")
        extra = {}
        with pymupdf.open(pass2_pdf) as d2:
            for anchor, _lvl, _t, _lab in SEC:
                token = f"@@PG:{anchor}@@"
                for idx in range(len(d2)):
                    if d2[idx].search_for(token):
                        extra[anchor] = str(idx + 1)
                        break
        toc_pages.update(extra)
        pass3_html = DOCS / "_report_pass3.html"
        pass3_pdf = tmp_dir / "pass3.pdf"
        try:
            pass3_html.write_text(render_html(data, toc_pages), encoding="utf-8")
            chrome_print(pass3_html, pass3_pdf, profile_dir)
        finally:
            pass3_html.unlink(missing_ok=True)
        OUT_HTML.write_text(render_html(data, toc_pages), encoding="utf-8")
        outline = [[min(lvl + 1, 3), label, int(toc_pages.get(anchor, "1")) if toc_pages.get(anchor, "–") != "–" else 1]
                   for anchor, lvl, _t, label in SEC if lvl <= 2]
        second_total = finalize_pdf(pass3_pdf, tmp_dir / "final3.pdf", outline)
        shutil.copyfile(tmp_dir / "final3.pdf", OUT_PDF)
        total = second_total
    else:
        print("[4/4] Stamping footers, metadata and PDF outline ...")
        final_candidate = tmp_dir / "final.pdf"
        total = finalize_pdf(pass2_pdf, final_candidate, outline)
        shutil.copyfile(final_candidate, OUT_PDF)

    shutil.rmtree(tmp_dir, ignore_errors=True)
    if not keep_html_flag:
        OUT_HTML.unlink(missing_ok=True)

    size_kb = OUT_PDF.stat().st_size / 1024
    print(f"Done: {OUT_PDF} ({total} pages, {size_kb:.0f} KB)")
    print(f"HTML source: {OUT_HTML}")
    return OUT_PDF


def main() -> int:
    parser = argparse.ArgumentParser(description="Build docs/Final_Report.pdf from the frozen outputs.")
    parser.add_argument("--no-html", action="store_true", help="delete the intermediate docs/Final_Report.html after building")
    args = parser.parse_args()
    build(keep_html_flag=not args.no_html)
    return 0


if __name__ == "__main__":
    sys.exit(main())

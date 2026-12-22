"""Build docs/Presentation.pptx and export docs/Presentation.pdf (16:9 deck).

All headline numbers, tables and figures shown on the slides are read or
computed from the frozen project outputs (``configs/``, ``data/``, ``outputs/``)
at build time, so the deck stays consistent with the report and the README.

Usage:
    python scripts/build_presentation.py            # build PPTX + PDF
    python scripts/build_presentation.py --no-pdf   # only the PPTX
    python scripts/build_presentation.py --keep-temp  # keep generated tile images

Requirements: core requirements + ``python-pptx`` + ``pandas`` + ``pillow``
(all in requirements-dev.txt) and Microsoft PowerPoint installed for the PDF
export (Windows COM automation; the PDF is optional, the PPTX is not).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd
from lxml import etree
from PIL import Image, ImageDraw
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
FIG = ROOT / "outputs" / "figures"
EX = FIG / "examples"
OUT_PPTX = DOCS / "Presentation.pptx"
OUT_PDF = DOCS / "Presentation.pdf"

SLIDE_W = 13.333
SLIDE_H = 7.5

# --------------------------------------------------------------------------- #
# Palette and fonts
# --------------------------------------------------------------------------- #
NAVY = RGBColor(0x12, 0x35, 0x5B)
NAVY_D = RGBColor(0x0B, 0x22, 0x3C)
TEAL = RGBColor(0x0E, 0x7C, 0x86)
TEAL_L = RGBColor(0x2F, 0xB3, 0xBD)
TEAL_BG = RGBColor(0xE8, 0xF4, 0xF5)
ORANGE = RGBColor(0xC9, 0x62, 0x18)
ORANGE_BG = RGBColor(0xFD, 0xF1, 0xE4)
RED = RGBColor(0xA9, 0x2E, 0x27)
GREEN = RGBColor(0x1F, 0x7A, 0x52)
GREEN_BG = RGBColor(0xE8, 0xF5, 0xEE)
INK = RGBColor(0x1B, 0x26, 0x33)
MUTED = RGBColor(0x53, 0x60, 0x6C)
SUBTLE = RGBColor(0x7A, 0x87, 0x94)
LIGHT = RGBColor(0xF2, 0xF5, 0xF8)
BAND = RGBColor(0xF4, 0xF7, 0xFA)
LINE = RGBColor(0xD2, 0xDB, 0xE3)
SOFT = RGBColor(0xE6, 0xEC, 0xF2)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
PALE_BLUE = RGBColor(0xCF, 0xE0, 0xEE)
DIM_BLUE = RGBColor(0x9A, 0xB8, 0xD2)

BODY = "Calibri"
HEAD = "Calibri"
EA = "Microsoft YaHei"

SW = 12.233  # usable content width (inches) with 0.55" margins


# --------------------------------------------------------------------------- #
# Data loading and formatting
# --------------------------------------------------------------------------- #
def load_data() -> dict:
    d: dict = {}
    d["audit"] = json.loads((ROOT / "data" / "data_audit.json").read_text(encoding="utf-8"))
    d["tuned"] = json.loads((ROOT / "configs" / "tuned_params.json").read_text(encoding="utf-8"))
    d["ocr_protocol"] = json.loads((ROOT / "configs" / "ocr_protocol.json").read_text(encoding="utf-8"))
    d["main"] = pd.read_csv(ROOT / "outputs" / "tables" / "table_main_results.csv")
    d["summ"] = pd.read_csv(ROOT / "outputs" / "metrics_summary.csv").set_index("method")
    d["by_cond"] = pd.read_csv(ROOT / "outputs" / "tables" / "table_by_condition.csv")
    d["paired"] = pd.read_csv(ROOT / "outputs" / "tables" / "paired_improvements_vs_blur.csv").set_index("method")
    d["pairwise"] = pd.read_csv(ROOT / "outputs" / "tables" / "pairwise_vs_proposed.csv").set_index("other_method")
    d["winners"] = pd.read_csv(ROOT / "outputs" / "tables" / "per_image_winners.csv")
    d["ocr"] = pd.read_csv(ROOT / "outputs" / "ocr_summary.csv").set_index("method")
    d["ocr_by_cond"] = pd.read_csv(ROOT / "outputs" / "tables" / "ocr_by_condition.csv")
    d["ocr_results"] = pd.read_csv(ROOT / "outputs" / "ocr_results.csv")
    d["ocr_gt"] = pd.read_csv(ROOT / "data" / "ocr_ground_truth.csv", comment="#", encoding="utf-8").set_index("id")
    d["per_image"] = pd.read_csv(ROOT / "outputs" / "metrics_per_image.csv")
    d["examples"] = pd.read_csv(EX / "examples_index.csv")
    return d


def signed(x: float, nd: int = 4) -> str:
    v = float(x)
    sign = "+" if v >= 0 else "−"
    return f"{sign}{abs(v):.{nd}f}"


def fmt(x: float, nd: int) -> str:
    return f"{float(x):.{nd}f}"


def ci(mean: float, lo: float, hi: float, nd: int = 4) -> str:
    def one(v: float) -> str:
        return ("+" if v >= 0 else "−") + f"{abs(float(v)):.{nd}f}"

    return f"{signed(mean, nd)} [{one(lo)}, {one(hi)}]"


# --------------------------------------------------------------------------- #
# Low-level drawing helpers
# --------------------------------------------------------------------------- #
def set_font(run, size=12.0, bold=False, color=INK, italic=False, font=BODY, ea=EA) -> None:
    f = run.font
    f.size = Pt(size)
    f.bold = bold
    f.italic = italic
    f.name = font
    f.color.rgb = color
    rPr = run._r.get_or_add_rPr()
    for tag, face in (("a:ea", ea), ("a:cs", font)):
        el = rPr.find(qn(tag))
        if el is None:
            el = etree.SubElement(rPr, qn(tag))
        el.set("typeface", face)


def set_bullet(paragraph, char: str = "•", color: RGBColor = TEAL, marL: float = 0.22, indent: float = -0.22) -> None:
    pPr = paragraph._p.get_or_add_pPr()
    pPr.set("marL", str(int(Inches(marL))))
    pPr.set("indent", str(int(Inches(indent))))
    buClr = etree.SubElement(pPr, qn("a:buClr"))
    clr = etree.SubElement(buClr, qn("a:srgbClr"))
    clr.set("val", str(color))
    buFont = etree.SubElement(pPr, qn("a:buFont"))
    buFont.set("typeface", "Arial")
    buChar = etree.SubElement(pPr, qn("a:buChar"))
    buChar.set("char", char)


def add_para(
    tf,
    runs,
    *,
    first: bool = False,
    size: float = 12.0,
    color: RGBColor = INK,
    bold: bool = False,
    italic: bool = False,
    align=PP_ALIGN.LEFT,
    space_before: float = 0.0,
    space_after: float = 4.0,
    line_spacing: float = 1.0,
    bullet: str | None = None,
    bullet_color: RGBColor = TEAL,
    marL: float = 0.22,
    indent: float = -0.22,
    font: str = BODY,
    ea: str = EA,
):
    p = tf.paragraphs[0] if first else tf.add_paragraph()
    p.alignment = align
    p.space_before = Pt(space_before)
    p.space_after = Pt(space_after)
    p.line_spacing = line_spacing
    if isinstance(runs, str):
        runs = [runs]
    for item in runs:
        if isinstance(item, str):
            txt, st = item, {}
        else:
            txt, st = item
        r = p.add_run()
        r.text = txt
        set_font(
            r,
            size=st.get("size", size),
            bold=st.get("bold", bold),
            color=st.get("color", color),
            italic=st.get("italic", italic),
            font=st.get("font", font),
            ea=st.get("ea", ea),
        )
    if bullet:
        set_bullet(p, bullet, bullet_color, marL, indent)
    return p


def textbox(slide, l: float, t: float, w: float, h: float, anchor=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(Inches(l), Inches(t), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    return tf


def block(slide, l: float, t: float, w: float, h: float, paras: list[dict], anchor=MSO_ANCHOR.TOP):
    tf = textbox(slide, l, t, w, h, anchor=anchor)
    for i, spec in enumerate(paras):
        spec = dict(spec)
        runs = spec.pop("runs")
        add_para(tf, runs, first=(i == 0), **spec)
    return tf


def rect(slide, l: float, t: float, w: float, h: float, *, fill: RGBColor | None = WHITE,
         line: RGBColor | None = None, rounded: bool = False, radius: float = 0.05, line_w: float = 0.75):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, Inches(l), Inches(t), Inches(w), Inches(h))
    if rounded:
        try:
            shp.adjustments[0] = radius
        except Exception:
            pass
    if fill is None:
        shp.fill.background()
    else:
        shp.fill.solid()
        shp.fill.fore_color.rgb = fill
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line
        shp.line.width = Pt(line_w)
    shp.shadow.inherit = False
    return shp


def card(slide, l: float, t: float, w: float, h: float, *, fill: RGBColor = WHITE, line: RGBColor | None = LINE,
         accent: RGBColor | None = None, accent_side: str = "left", rounded: bool = True, radius: float = 0.045):
    rect(slide, l, t, w, h, fill=fill, line=line, rounded=rounded, radius=radius)
    if accent is not None:
        if accent_side == "left":
            rect(slide, l, t + 0.16, 0.065, h - 0.32, fill=accent)
        elif accent_side == "top":
            rect(slide, l + 0.14, t, w - 0.28, 0.065, fill=accent)


def callout(slide, l: float, t: float, w: float, h: float, title: str | None, body: list[dict] | str | list,
            *, accent: RGBColor = TEAL, bg: RGBColor = TEAL_BG, title_color: RGBColor = NAVY,
            title_size: float = 11.5, body_size: float = 10.5):
    card(slide, l, t, w, h, fill=bg, line=None, accent=accent, accent_side="left", rounded=True)
    tx = l + 0.24
    tw = w - 0.40
    y = t + 0.12
    if title:
        tf = textbox(slide, tx, y, tw, 0.30)
        add_para(tf, title, first=True, size=title_size, bold=True, color=title_color, space_after=0)
        y += 0.31
    if isinstance(body, str):
        body = [{"runs": body, "size": body_size, "space_after": 0, "line_spacing": 1.02}]
    tf = textbox(slide, tx, y, tw, max(0.2, t + h - y - 0.08))
    for i, spec in enumerate(body):
        spec = dict(spec)
        runs = spec.pop("runs")
        spec.setdefault("size", body_size)
        spec.setdefault("space_after", 3)
        spec.setdefault("line_spacing", 1.0)
        add_para(tf, runs, first=(i == 0), **spec)


def pill(slide, l: float, t: float, w: float, h: float, label: str, *, fill: RGBColor = LIGHT,
         color: RGBColor = NAVY, line: RGBColor | None = None, size: float = 9.5, bold: bool = True):
    rect(slide, l, t, w, h, fill=fill, line=line, rounded=True, radius=0.5)
    tf = textbox(slide, l, t, w, h, anchor=MSO_ANCHOR.MIDDLE)
    add_para(tf, label, first=True, size=size, bold=bold, color=color, align=PP_ALIGN.CENTER, space_after=0)


def kpi(slide, l: float, t: float, w: float, h: float, value: str, label: str, *, accent: RGBColor = TEAL,
        value_size: float = 26, label_size: float = 9.6, fill: RGBColor = WHITE, value_color: RGBColor = NAVY):
    card(slide, l, t, w, h, fill=fill, line=LINE, accent=accent, accent_side="top")
    tf = textbox(slide, l + 0.18, t + 0.16, w - 0.32, h - 0.26)
    add_para(tf, value, first=True, size=value_size, bold=True, color=value_color, space_after=2, line_spacing=0.95)
    add_para(tf, label, size=label_size, color=MUTED, space_after=0, line_spacing=0.98)


def picture(slide, path: Path | str, l: float, t: float, w: float, h: float, *, border: bool = True,
            border_color: RGBColor = LINE):
    with Image.open(path) as im:
        iw, ih = im.size
    scale = min(w / iw, h / ih)
    pw, ph = iw * scale, ih * scale
    x = l + (w - pw) / 2.0
    y = t + (h - ph) / 2.0
    pic = slide.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(pw), Inches(ph))
    if border:
        pic.line.color.rgb = border_color
        pic.line.width = Pt(0.75)
    return x, y, pw, ph


# ---- tables ---------------------------------------------------------------- #
_TC_ORDER = [
    "a:lnL", "a:lnR", "a:lnT", "a:lnB", "a:lnTlToBr", "a:lnBlToTr", "a:cell3D",
    "a:noFill", "a:solidFill", "a:gradFill", "a:blipFill", "a:pattFill", "a:grpFill", "a:headers", "a:extLst",
]


def cell_border(cell, edge: str, color: RGBColor = LINE, width_pt: float = 0.75) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tag = {"L": "a:lnL", "R": "a:lnR", "T": "a:lnT", "B": "a:lnB"}[edge]
    for el in tcPr.findall(qn(tag)):
        tcPr.remove(el)
    ln = etree.Element(qn(tag))
    ln.set("w", str(int(Pt(width_pt))))
    ln.set("cap", "flat")
    ln.set("cmpd", "sng")
    ln.set("algn", "ctr")
    sf = etree.SubElement(ln, qn("a:solidFill"))
    clr = etree.SubElement(sf, qn("a:srgbClr"))
    clr.set("val", str(color))
    dash = etree.SubElement(ln, qn("a:prstDash"))
    dash.set("val", "solid")
    idx = _TC_ORDER.index(tag)
    pos = None
    for i, child in enumerate(list(tcPr)):
        for j in range(idx + 1, len(_TC_ORDER)):
            if child.tag == qn(_TC_ORDER[j]):
                pos = i
                break
        if pos is not None:
            break
    if pos is None:
        tcPr.append(ln)
    else:
        tcPr.insert(pos, ln)


def add_table(slide, l: float, t: float, w: float, data: list[list], col_w: list[float], *,
              row_h: float = 0.34, header_h: float | None = None, font: float = 10.0, header_font: float = 9.2,
              fills: list[RGBColor | None] | None = None, row_bold: set[int] | None = None,
              row_colors: dict[int, RGBColor] | None = None, aligns: list[str] | None = None,
              header_fill: RGBColor = NAVY, cell_sizes: dict[tuple[int, int], float] | None = None,
              header_aligns: list[str] | None = None, bottom_color: RGBColor = LINE):
    nrows, ncols = len(data), len(data[0])
    total_h = (header_h or row_h) + row_h * (nrows - 1)
    gf = slide.shapes.add_table(nrows, ncols, Inches(l), Inches(t), Inches(w), Inches(total_h))
    table = gf.table
    table.first_row = True
    table.horz_banding = False
    table.vert_banding = False
    table.first_col = False
    scale = w / sum(col_w)
    for i, cw in enumerate(col_w):
        table.columns[i].width = Inches(cw * scale)
    table.rows[0].height = Inches(header_h or row_h)
    for r in range(1, nrows):
        table.rows[r].height = Inches(row_h)
    aligns = aligns or ["l"] + ["c"] * (ncols - 1)
    header_aligns = header_aligns or aligns
    amap = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}
    row_bold = row_bold or set()
    row_colors = row_colors or {}
    for r in range(nrows):
        for c in range(ncols):
            cell = table.cell(r, c)
            cell.margin_left = Inches(0.075)
            cell.margin_right = Inches(0.06)
            cell.margin_top = Inches(0.022)
            cell.margin_bottom = Inches(0.022)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            # borders first (so fills are inserted after them in schema order)
            cell_border(cell, "B", color=bottom_color, width_pt=0.75)
            if r == 0:
                fill = header_fill
            elif fills is not None and r - 1 < len(fills) and fills[r - 1] is not None:
                fill = fills[r - 1]
            else:
                fill = BAND if (r % 2 == 0) else WHITE
            cell.fill.solid()
            cell.fill.fore_color.rgb = fill
            tf = cell.text_frame
            tf.word_wrap = True
            content = data[r][c]
            lines = str(content).split("\n")
            for li, line in enumerate(lines):
                if r == 0:
                    size, bold, color = header_font, True, WHITE
                else:
                    size = (cell_sizes or {}).get((r, c), font)
                    bold = (r - 1) in row_bold
                    color = row_colors.get(r - 1, INK)
                p = tf.paragraphs[0] if li == 0 else tf.add_paragraph()
                p.alignment = amap[(header_aligns if r == 0 else aligns)[c]]
                p.space_before = Pt(0)
                p.space_after = Pt(0)
                p.line_spacing = 0.98
                run = p.add_run()
                run.text = line
                set_font(run, size=size, bold=bold, color=color)
    return table


# ---- slide chrome ---------------------------------------------------------- #
def new_slide(prs: Presentation):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = slide.background
    bg.fill.solid()
    bg.fill.fore_color.rgb = WHITE
    return slide


def header(slide, kicker: str, title: str) -> None:
    rect(slide, 0.55, 0.40, 0.07, 0.62, fill=TEAL)
    tf = textbox(slide, 0.77, 0.34, 11.9, 0.26)
    add_para(tf, kicker.upper(), first=True, size=9.5, bold=True, color=TEAL, space_after=0)
    tf = textbox(slide, 0.75, 0.585, 12.05, 0.60)
    add_para(tf, title, first=True, size=24, bold=True, color=NAVY, space_after=0, line_spacing=0.98)


def add_footers(prs: Presentation, skip: set[int]) -> int:
    total = len(prs.slides)
    left = "Grayscale License Plate Image Enhancement for Improved Character Recognition  ·  Image Processing Course Project"
    for i, slide in enumerate(prs.slides, start=1):
        if i in skip:
            continue
        rect(slide, 0.55, 7.08, SW, 0.012, fill=LINE)
        tf = textbox(slide, 0.55, 7.13, 10.6, 0.24)
        add_para(tf, left, first=True, size=7.5, color=SUBTLE, space_after=0)
        tf = textbox(slide, 11.3, 7.13, 1.48, 0.24)
        add_para(tf, f"{i} / {total}", first=True, size=8.0, bold=True, color=MUTED, align=PP_ALIGN.RIGHT, space_after=0)
    return total


# --------------------------------------------------------------------------- #
# Generated assets (cover strip, GD-USM stage tiles)
# --------------------------------------------------------------------------- #
def make_cover_strip(tmp: Path) -> Path:
    ids = ["grab3407", "grab5377", "grab4728", "grab4745"]
    gap, pad, bw = 14, 10, 2
    tiles = []
    for pid in ids:
        b = Image.open(ROOT / "data" / "processed" / "gray" / "blur" / f"{pid}.png").convert("RGB")
        s = Image.open(ROOT / "data" / "processed" / "gray" / "sharp" / f"{pid}.png").convert("RGB")
        tiles.append((b, s))
    tw, th = tiles[0][0].size
    cw, ch = tw + 2 * bw, th + 2 * bw
    W = 2 * pad + 4 * cw + 3 * gap
    H = 2 * pad + 2 * ch + gap
    canvas = Image.new("RGB", (W, H), (18, 53, 91))
    draw = ImageDraw.Draw(canvas)
    for i, (b, s) in enumerate(tiles):
        x = pad + i * (cw + gap)
        for j, img in enumerate((b, s)):
            y = pad + j * (ch + gap)
            draw.rectangle([x, y, x + cw - 1, y + ch - 1], fill=(219, 231, 243))
            canvas.paste(img, (x + bw, y + bw))
    out = tmp / "cover_strip.png"
    canvas.save(out)
    return out


def make_gdusm_tiles(tmp: Path) -> dict[str, Path]:
    """Stage-1 / stage-2 outputs of the frozen GD-USM configuration on grab4728."""
    sys.path.insert(0, str(ROOT))
    from lp_enhance.methods import gaussian_method, proposed_method  # local import

    src = ROOT / "data" / "processed" / "gray" / "blur" / "grab4728.png"
    img = Image.open(src).convert("L")
    import numpy as np

    arr = np.asarray(img)
    stage1 = gaussian_method(arr, sigma=2.3)
    stage2 = proposed_method(arr, sigma=2.3, amount=0.25, sigma_usm=2.0, threshold=0.0)
    paths = {"blur": tmp / "gd_blur.png", "stage1": tmp / "gd_stage1.png", "stage2": tmp / "gd_stage2.png"}
    img.save(paths["blur"])
    Image.fromarray(stage1).save(paths["stage1"])
    Image.fromarray(stage2).save(paths["stage2"])
    paths["sharp"] = ROOT / "data" / "processed" / "gray" / "sharp" / "grab4728.png"
    return paths


# --------------------------------------------------------------------------- #
# Slide 1 — Title
# --------------------------------------------------------------------------- #
def slide_title(prs: Presentation, d: dict, cover_strip: Path) -> None:
    slide = new_slide(prs)
    rect(slide, 0, 0, SLIDE_W, SLIDE_H, fill=NAVY)
    # subtle decorative blocks
    rect(slide, 0, 0, 0.16, SLIDE_H, fill=TEAL)
    rect(slide, 11.95, 0, 1.383, 0.10, fill=TEAL_L)
    tf = textbox(slide, 0.85, 0.62, 11.5, 0.3)
    add_para(
        tf,
        "IMAGE PROCESSING COURSE PROJECT   ·   PERFORMANCE TASK   ·   GROUPS OF 5–6",
        first=True, size=10, bold=True, color=RGBColor(0x8F, 0xD3, 0xD8), space_after=0,
    )
    tf = textbox(slide, 0.82, 1.02, 11.9, 1.95)
    add_para(
        tf,
        "Grayscale License Plate Image Enhancement\nfor Improved Character Recognition",
        first=True, size=37, bold=True, color=WHITE, space_after=0, line_spacing=1.0,
    )
    rect(slide, 0.85, 3.03, 0.95, 0.065, fill=TEAL_L)
    tf = textbox(slide, 0.84, 3.22, 11.5, 0.8)
    add_para(
        tf,
        [("A reproducible benchmark of ten classical methods on 600 LPBlur pairs — ", {}),
         ("fidelity (PSNR · SSIM · MSE)", {"bold": True, "color": WHITE}),
         (" and ", {}),
         ("OCR readability", {"bold": True, "color": WHITE}),
         (".", {})],
        first=True, size=15, color=PALE_BLUE, space_after=0, line_spacing=1.05,
    )
    tf = textbox(slide, 0.84, 4.08, 11.6, 0.75)
    add_para(
        tf,
        [("Group: ", {"color": DIM_BLUE}),
         ("[Member 1], [Member 2], [Member 3], [Member 4], [Member 5], [Member 6]", {"color": PALE_BLUE}),
         ("     ·     Deadline 27/12/2026", {"color": DIM_BLUE})],
        first=True, size=10.5, space_after=4,
    )
    add_para(
        tf,
        "Dataset: LPBlur  ·  Gong et al., “A Dataset and Model for Realistic License Plate Deblurring”, IJCAI 2024  ·  github.com/haoyGONG/LPDGAN",
        size=9.5, color=DIM_BLUE, space_after=0,
    )
    tf = textbox(slide, 1.62, 4.93, 10.1, 0.26)
    add_para(
        tf,
        "GRAYSCALE LPBLUR PAIRS   ·   TOP ROW: BLURRED INPUT   ·   BOTTOM ROW: PAIRED SHARP REFERENCE",
        first=True, size=8, bold=True, color=RGBColor(0x7F, 0xA8, 0xC8), align=PP_ALIGN.CENTER, space_after=0,
    )
    picture(slide, cover_strip, 1.62, 5.22, 10.1, 2.05, border=False)


# --------------------------------------------------------------------------- #
# Slide 2 — Agenda and headline numbers
# --------------------------------------------------------------------------- #
def slide_agenda(prs: Presentation, d: dict) -> None:
    slide = new_slide(prs)
    header(slide, "Overview", "What this project delivers — in one slide")
    agenda = [
        ("01", "Problem, objectives & assignment constraints", "Task 1–4 from the brief; what is in and out of scope", "03"),
        ("02", "Dataset audit, low-light proxy & splits", "LPBlur archive vs the brief; 600-pair stratified benchmark", "04–06"),
        ("03", "Ten methods, GD-USM hybrid & pipeline", "Two-stage validation-only tuning; frozen configuration", "07–11"),
        ("04", "Fidelity results: overall, stratum, paired", "PSNR · SSIM · MSE with analytic and bootstrap 95 % CIs", "12–15"),
        ("05", "Visual examples & local SSIM maps", "10 held-out plates; where the metric gains come from", "16–18"),
        ("06", "OCR readability probe", "36 hand-transcribed test plates; Wiener vs the rest", "19–20"),
        ("07", "Task 3 answers, limitations, conclusion", "What the evidence supports — and what it does not", "21–23"),
        ("08", "Reproducibility & deliverables", "One repository, 82 tests, one command for every output", "24–25"),
    ]
    y = 1.34
    for num, title, sub, pages in agenda:
        tf = textbox(slide, 0.55, y - 0.03, 0.55, 0.4)
        add_para(tf, num, first=True, size=15, bold=True, color=TEAL_L, space_after=0)
        tf = textbox(slide, 1.12, y - 0.04, 4.55, 0.56)
        add_para(tf, title, first=True, size=12.5, bold=True, color=NAVY, space_after=0, line_spacing=0.98)
        add_para(tf, sub, size=9.3, color=MUTED, space_after=0, line_spacing=0.98)
        tf = textbox(slide, 5.62, y - 0.02, 0.52, 0.3)
        add_para(tf, pages, first=True, size=9.3, bold=True, color=SUBTLE, align=PP_ALIGN.RIGHT, space_after=0)
        y += 0.585
    tf = textbox(slide, 0.55, 6.28, 5.6, 0.3)
    add_para(
        tf,
        "600 pairs  ·  10 methods  ·  361 tuned configurations  ·  432 OCR runs  ·  82 tests  ·  44-page report",
        first=True, size=9.2, bold=True, color=MUTED, space_after=0,
    )

    sm = d["summ"]
    pr = d["paired"].loc["proposed"]
    oc = d["ocr_results"]
    n_ocr = int(oc["id"].nunique())
    sharp_oc = oc[oc["method"] == "sharp"]
    other_oc = oc[oc["method"] != "sharp"]
    exact_any = int(other_oc.groupby("id")["exact_match"].any().sum())
    n_frag = int(other_oc["recognised"].sum())
    kpi4_label = (
        "OCR exact-match ceiling of the sharp references "
        f"(RapidOCR, clahe8 front-end; coverage {sharp_oc['recognised'].mean() * 100:.1f} %)"
    )

    x0, y0, cw, ch, gap = 6.47, 1.34, 3.06, 1.72, 0.17
    kpi(slide, x0, y0, cw, ch, f"{signed(pr.delta_ssim_mean, 4)} SSIM",
        f"Mean gain of proposed GD-USM over the blurred input (180 held-out pairs; better on {pr.ssim_improved_pct:.1f} %)", accent=TEAL, value_size=25)
    kpi(slide, x0 + cw + gap, y0, cw, ch, f"{sm.loc['proposed', 'psnr_mean']:.2f} dB PSNR",
        f"{sm.loc['proposed', 'mse_mean']:.1f} MSE for GD-USM vs {sm.loc['blur', 'psnr_mean']:.2f} dB / {sm.loc['blur', 'mse_mean']:.1f} for blur — all within a hair of Gaussian denoising", accent=TEAL, value_size=25)
    kpi(slide, x0, y0 + ch + gap, cw, ch, f"{exact_any} / {n_ocr} plates",
        f"Read exactly by OCR after any method on blurred plates; Wiener gives {n_frag} partial digit strings, normal light only", accent=ORANGE, value_size=25, value_color=ORANGE)
    kpi(slide, x0 + cw + gap, y0 + ch + gap, cw, ch, f"{sharp_oc['exact_match'].mean() * 100:.1f} % exact", kpi4_label, accent=NAVY, value_size=25)
    callout(
        slide, x0, y0 + 2 * ch + 2 * gap, 2 * cw + gap, 1.42, "Bottom line", [
            {"runs": [("Classical enhancement mildly denoises and improves SSIM/PSNR, but it does not restore characters destroyed by real motion blur. ", {}),
                      ("Readability must be measured separately from fidelity.", {"bold": True, "color": NAVY})], "size": 10.8, "line_spacing": 1.02},
        ], accent=TEAL, bg=TEAL_BG, title_size=11.5,
    )


# --------------------------------------------------------------------------- #
# Slide 3 — Problem and objectives
# --------------------------------------------------------------------------- #
def slide_problem(prs: Presentation, d: dict) -> None:
    slide = new_slide(prs)
    header(slide, "01 · Problem & objectives", "Can classical grayscale enhancement make blurred plates readable?")

    tf = textbox(slide, 0.55, 1.32, 5.8, 0.3)
    add_para(tf, "Why blurred license plates are hard", first=True, size=14, bold=True, color=NAVY, space_after=0)
    items = [
        [("ALPR is mature on clean, front-facing captures; ", {"bold": True}), ("its accuracy drops sharply with camera motion and low light.", {})],
        [("Motion blur ", {"bold": True}), ("smears character strokes into their neighbours; ", {}),
         ("low light ", {"bold": True}), ("lowers contrast and raises sensor noise; ", {}),
         ("JPEG ", {"bold": True}), ("removes the remaining high-frequency detail.", {})],
        [("A plate is a short string of high-contrast symbols — ", {}),
         ("a small blur can turn a registration into an ambiguous one.", {"bold": True})],
    ]
    paras = [{"runs": it, "size": 11.2, "bullet": "•", "space_after": 7, "line_spacing": 1.03} for it in items]
    block(slide, 0.55, 1.70, 5.72, 1.9, paras)

    callout(
        slide, 0.55, 3.66, 5.72, 1.42, "Research question", [
            {"runs": "With the paired sharp image as ground truth, can non-learned grayscale enhancement improve the quality and character readability of blurred LPBlur crops?",
             "size": 11.5, "italic": True, "color": NAVY, "line_spacing": 1.03, "space_after": 0},
        ], accent=TEAL, bg=TEAL_BG, title_size=11.5,
    )
    card(slide, 0.55, 5.22, 5.72, 0.93, fill=LIGHT, line=LINE, accent=SUBTLE)
    tf = textbox(slide, 0.75, 5.32, 5.4, 0.78)
    add_para(tf, "Out of scope / optional", first=True, size=9.6, bold=True, color=NAVY, space_after=2)
    add_para(tf, "Deep-learning deblurring (optional in the brief — not used)  ·  LPIPS (suggested, not used)  ·  multi-scale Retinex is included as an extension (MSR).",
             size=9.3, color=MUTED, space_after=0, line_spacing=0.98)

    tasks = [
        ("TASK 1", "Dataset & grayscale", "Select ≥ 500 LPBlur pairs; convert blurred and sharp images with the same luminance transform; compare pairs; analyse degradation and intensity distributions.", TEAL),
        ("TASK 2", "Enhancement methods", "Implement ≥ 4 techniques from HE, CLAHE, gamma, USM, Wiener and Gaussian/median. We implement all of them plus MSR, CLAHE + USM and a proposed GD-USM hybrid.", TEAL),
        ("TASK 3", "Compare against sharp references", "Judge character visibility, low-light handling, blur reduction without noise amplification, and edge/detail preservation.", TEAL),
        ("TASK 4", "Quantify & test readability", "PSNR, SSIM and MSE (plus MAE); compare readability before/after with an OCR probe; MAE is included, LPIPS is not.", TEAL),
    ]
    tx0, ty0, tw, th, tg = 6.55, 1.32, 3.02, 2.30, 0.18
    for i, (tag, title, body, acc) in enumerate(tasks):
        col, row = i % 2, i // 2
        x = tx0 + col * (tw + tg)
        y = ty0 + row * (th + tg)
        card(slide, x, y, tw, th, fill=WHITE, line=LINE, accent=acc, accent_side="top")
        tf = textbox(slide, x + 0.18, y + 0.17, tw - 0.34, 0.22)
        add_para(tf, tag, first=True, size=8.8, bold=True, color=TEAL, space_after=0)
        tf = textbox(slide, x + 0.18, y + 0.43, tw - 0.34, 0.34)
        add_para(tf, title, first=True, size=13.5, bold=True, color=NAVY, space_after=0, line_spacing=0.95)
        tf = textbox(slide, x + 0.18, y + 0.86, tw - 0.34, th - 1.0)
        add_para(tf, body, first=True, size=10.2, color=INK, space_after=0, line_spacing=1.02)

    rect(slide, 0.55, 6.34, SW, 0.52, fill=NAVY, rounded=True, radius=0.18)
    tf = textbox(slide, 0.75, 6.34, SW - 0.4, 0.52, anchor=MSO_ANCHOR.MIDDLE)
    add_para(
        tf,
        [("CONSTRAINTS HONOURED   ", {"bold": True, "color": RGBColor(0x8F, 0xD3, 0xD8), "size": 8.8}),
         ("grayscale mandatory  ·  sharp image = ground truth  ·  no test images for parameter tuning  ·  deep learning optional (none used)", {"color": WHITE, "size": 10.2})],
        first=True, space_after=0, align=PP_ALIGN.CENTER,
    )


# --------------------------------------------------------------------------- #
# Slide 4 — Dataset audit
# --------------------------------------------------------------------------- #
def slide_audit(prs: Presentation, d: dict) -> None:
    slide = new_slide(prs)
    header(slide, "02 · Dataset", "LPBlur: what the brief promises vs what the archive contains")
    data = [
        ["Property", "Brief / paper", "Released archive (audited)"],
        ["Number of pairs", "10,288", "10,408 paired images"],
        ["Crop size", "224 × 112", "350 × 150  ·  20,816 RGB JPEG files"],
        ["Condition labels", "normal-light · low-light · rainy", "none — only blur/ and sharp/ folders"],
        ["Plate transcriptions", "not provided", "none shipped  ·  36 hand-transcribed for our OCR probe"],
        ["Integrity", "—", "0 unpaired  ·  0 invalid  ·  0 unreadable files"],
    ]
    add_table(slide, 0.55, 1.38, 7.5, data, [1.55, 1.95, 4.0], row_h=0.54, header_h=0.40, font=10.2, header_font=9.4,
              aligns=["l", "l", "l"], row_bold=set())
    tf = textbox(slide, 0.55, 4.58, 7.5, 0.24)
    add_para(tf, "Audited by scripts/select_subset.py; full result in data/data_audit.json (20,816 files, all 350 × 150 RGB JPEG).",
             first=True, size=8.8, color=SUBTLE, space_after=0, line_spacing=0.98)

    callout(
        slide, 0.55, 4.94, 7.5, 1.36, "Reading the audit", [
            {"runs": [("The released archive is ", {}), ("cleaner and larger", {"bold": True, "color": NAVY}),
                      (" than the paper states (10,408 pairs, no corrupt files) — but it ", {}),
                      ("lacks the condition labels and transcriptions", {"bold": True, "color": NAVY}),
                      (" the brief assumes. We benchmark what exists and document what does not.", {})],
             "size": 10.8, "line_spacing": 1.02, "space_after": 0},
        ], accent=TEAL, bg=TEAL_BG, title_size=11.5,
    )
    tf = textbox(slide, 0.55, 6.42, 7.5, 0.52)
    add_para(tf, [("Source: ", {"bold": True, "color": NAVY}),
                  ("Gong et al., “A Dataset and Model for Realistic License Plate Deblurring”, IJCAI 2024 (arXiv:2404.13677) · LPBlur via github.com/haoyGONG/LPDGAN. Used unmodified for non-commercial coursework.", {})],
             first=True, size=8.6, color=MUTED, space_after=0, line_spacing=1.0)

    card(slide, 8.3, 1.38, 4.48, 5.42, fill=WHITE, line=LINE, accent=TEAL, accent_side="top")
    tf = textbox(slide, 8.52, 1.55, 4.08, 0.34)
    add_para(tf, "What we did about it", first=True, size=14, bold=True, color=NAVY, space_after=0)
    bullets = [
        [("Downloaded LPBlur.zip ", {"bold": True}), ("(112 MB; ≈ 1 GB extracted) and audited every file: all 20,816 images are 350 × 150 RGB JPEG, 0 unpaired, 0 invalid.", {})],
        [("No illumination or weather metadata exist", {"bold": True}), (" → low light is an explicit ", {}), ("luminance proxy", {"bold": True, "color": TEAL}),
         (": mean BT.601 luminance of the blurred image < 50 / 255.", {})],
        [("2,118 / 10,408 pairs (20.35 %)", {"bold": True, "color": NAVY}), (" fall under the proxy; the remaining 79.65 % are normal-light by construction.", {})],
        [("“Rainy” cannot be tested", {"bold": True, "color": ORANGE}), (" — the released archive contains no rainy label, folder or metadata.", {})],
        [("The 36 OCR labels", {"bold": True}), (" are our own hand transcriptions of held-out test references, verified and frozen before the OCR run.", {})],
    ]
    paras = [{"runs": b, "size": 11.1, "bullet": "•", "space_after": 8, "line_spacing": 1.02} for b in bullets]
    block(slide, 8.52, 2.0, 4.06, 3.6, paras)
    callout(
        slide, 8.50, 5.62, 4.08, 1.00, None, [
            {"runs": [("Audit verdict: ", {"bold": True, "color": NAVY}),
                      ("the archive is clean and larger than the paper's headline, but “low light” must be reconstructed from luminance and “rainy” cannot be tested.", {})],
             "size": 9.4, "line_spacing": 1.0, "space_after": 0},
        ], accent=TEAL, bg=TEAL_BG,
    )


# --------------------------------------------------------------------------- #
# Slide 5 — Low-light proxy, subset, splits + fig02
# --------------------------------------------------------------------------- #
def slide_subset(prs: Presentation, d: dict) -> None:
    slide = new_slide(prs)
    header(slide, "02 · Dataset", "From 10,408 pairs to a balanced, stratified 600-pair benchmark")
    bullets = [
        [("Threshold sensitivity — ", {"bold": True}),
         ("low-light count at thresholds 40 / 50 / 60 / 70: 1,325 / 2,118 / 2,906 / 3,690. The 50 / 255 proxy is coarse but not knife-edge.", {})],
        [("Balanced subset: ", {"bold": True}), ("300 low-light + 300 normal-light pairs, drawn without replacement with random.Random(42).", {})],
        [("Stratified split: ", {"bold": True}), ("420 tune (210 + 210) for every tuning decision; 180 test (90 + 90) loaded once for the final evaluation.", {})],
        [("Subset profile: ", {"bold": True}), ("mean luminance 71.6 → 73.2 (blurred → sharp); gradient energy 3.04 → 5.14 (+69 %); 97.8 % of pairs have a sharper reference.", {})],
        [("By stratum: ", {"bold": True}), ("low-light gradient 1.78 → 2.55; normal-light 4.30 → 7.72. Low-light plates carry less than half the gradient energy.", {})],
    ]
    paras = [{"runs": b, "size": 11.0, "bullet": "•", "space_after": 8, "line_spacing": 1.03} for b in bullets]
    block(slide, 0.55, 1.36, 5.3, 4.0, paras)
    card(slide, 0.55, 5.28, 5.3, 1.28, fill=ORANGE_BG, line=None, accent=ORANGE, accent_side="left")
    tf = textbox(slide, 0.78, 5.40, 4.95, 1.08)
    add_para(tf, "Why not a simple random sample?", first=True, size=11, bold=True, color=NAVY, space_after=2)
    add_para(tf, "The archive is ~20 % low-light; an unbalanced sample would under-represent exactly the cases Task 3 asks about. We sample 300 + 300 on purpose and report per-stratum results alongside overall means.",
             size=9.8, color=INK, space_after=0, line_spacing=1.0)

    picture(slide, FIG / "fig02_intensity_analysis.png", 6.05, 1.32, 6.73, 4.5)
    tf = textbox(slide, 6.05, 5.92, 6.73, 0.62)
    add_para(tf, [("Report Figure 2. ", {"bold": True, "color": NAVY}),
                  ("(a) Average blurred vs sharp intensity histograms almost overlap. (b) Distribution of mean luminance is bimodal by construction (300 + 300). (c) Per-pair gradient energy: blur lowers it in 97.8 % of pairs. Numbers are exactly those printed in the figure titles.", {})],
             first=True, size=8.6, color=MUTED, space_after=0, line_spacing=1.0)


# --------------------------------------------------------------------------- #
# Slide 6 — Grayscale & degradation + fig01
# --------------------------------------------------------------------------- #
def slide_grayscale(prs: Presentation, d: dict) -> None:
    slide = new_slide(prs)
    header(slide, "02 · Dataset", "Identical grayscale transform, measurable degradation")
    cards = [
        ("Grayscale conversion (mandatory)", [
            [("Y = round(0.299 R + 0.587 G + 0.114 B)", {"bold": True, "color": NAVY}), (", clipped to uint8 — the ", {}),
             ("same BT.601 transform", {"bold": True}), (" for blurred and sharp images.", {})],
            [("Cached as lossless PNG: 600 × 2 images. RGB appears only for the illustrative pair figure in the report.", {})],
        ]),
        ("What blur does to the pair", [
            [("Luminance barely changes (71.6 vs 73.2) — ", {}), ("blur is spatial, not photometric.", {"bold": True, "color": NAVY})],
            [("Gradient energy falls in 97.8 % of pairs: 3.04 → 5.14 on average; 1.78 → 2.55 low light, 4.30 → 7.72 normal light.", {})],
        ]),
    ]
    for i, (title, lines) in enumerate(cards):
        x = 0.55 + i * 6.25
        card(slide, x, 1.30, 5.98, 1.26, fill=LIGHT, line=LINE, accent=TEAL, accent_side="left")
        tf = textbox(slide, x + 0.22, 1.40, 5.62, 1.08)
        add_para(tf, title, first=True, size=11.5, bold=True, color=NAVY, space_after=2)
        for ln in lines:
            add_para(tf, ln, size=9.9, color=INK, space_after=2, line_spacing=0.99)

    picture(slide, FIG / "fig01_dataset_examples.png", 0.55, 2.70, SW, 3.10)
    tf = textbox(slide, 0.55, 5.86, SW, 0.28)
    add_para(tf, [("Report Figure 1. ", {"bold": True, "color": NAVY}),
                  ("Six tune-split pairs (three low-light, three normal-light), RGB shown for illustration only. Top: blurred crops; bottom: aligned sharp references. Titles give mean luminance, standard deviation and gradient energy.", {})],
             first=True, size=8.4, color=MUTED, space_after=0, line_spacing=0.98)
    card(slide, 0.55, 6.22, SW, 0.62, fill=TEAL_BG, line=None, accent=TEAL, accent_side="left")
    tf = textbox(slide, 0.80, 6.22, SW - 0.45, 0.62, anchor=MSO_ANCHOR.MIDDLE)
    add_para(tf, [("Consequence: ", {"bold": True, "color": NAVY}),
                  ("enhancement should restore spatial structure (edges), not shift brightness — brightening moves pixels away from the paired sharp reference.", {"color": INK})],
             first=True, size=10.6, space_after=0)


# --------------------------------------------------------------------------- #
# Slide 7 — Pipeline
# --------------------------------------------------------------------------- #
def slide_pipeline(prs: Presentation, d: dict) -> None:
    slide = new_slide(prs)
    header(slide, "03 · Methodology", "Leakage-free pipeline: one frozen configuration, evaluated once")
    stages = [
        ("1", "LPBlur pairs", "350 × 150 RGB JPEG\n10,408 archived · 600 selected"),
        ("2", "Grayscale", "BT.601, shared by blur & sharp\nlossless PNG cache"),
        ("3", "10 enhancement methods", "HE · CLAHE · gamma · USM · Wiener\nGaussian · median · MSR · hybrids"),
        ("4", "Metrics vs sharp reference", "MSE · PSNR · MAE · SSIM\npaired bootstrap CIs"),
        ("5", "Outputs", "tables · figures · OCR probe\nreport · slide deck"),
    ]
    bw, gap = 2.23, 0.27
    x = 0.55
    for i, (num, title, sub) in enumerate(stages):
        last = i == len(stages) - 1
        fill = NAVY if last else WHITE
        card(slide, x, 1.36, bw, 1.50, fill=fill, line=None if last else LINE, rounded=True, radius=0.07)
        rect(slide, x + 0.16, 1.50, 0.30, 0.30, fill=TEAL_L, rounded=True, radius=0.5)
        tf = textbox(slide, x + 0.16, 1.50, 0.30, 0.30, anchor=MSO_ANCHOR.MIDDLE)
        add_para(tf, num, first=True, size=10.5, bold=True, color=NAVY_D, align=PP_ALIGN.CENTER, space_after=0)
        tf = textbox(slide, x + 0.16, 1.86, bw - 0.30, 0.36)
        add_para(tf, title, first=True, size=11.6, bold=True, color=WHITE if last else NAVY, space_after=0, line_spacing=0.94)
        tf = textbox(slide, x + 0.16, 2.22, bw - 0.28, 0.56)
        add_para(tf, sub, first=True, size=8.3, color=PALE_BLUE if last else MUTED, space_after=0, line_spacing=0.98)
        if not last:
            arrow = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + bw + 0.035), Inches(1.93), Inches(0.20), Inches(0.34))
            arrow.fill.solid()
            arrow.fill.fore_color.rgb = TEAL_L
            arrow.line.fill.background()
            arrow.shadow.inherit = False
        x += bw + gap

    cols = [
        ("420 tune pairs", "Validation-only tuning", "All 361 candidates scored here", TEAL, [
            "Stage 1: per-method grid — 241 configurations (HE 1 · CLAHE 18 · gamma 7 · USM 35 · Wiener 160 · Gaussian 10 · median 4 · MSR 6).",
            "Stage 2: top-3 base configs × 20-point USM grid → 60 GD-USM and 60 CLAHE + USM candidates.",
            "Selection: highest mean SSIM (tie-break PSNR, then MSE). Test split never loaded.",
        ]),
        ("180 test pairs", "Frozen evaluation, once", "No decision uses these images", NAVY, [
            "configs/tuned_params.json stores every parameter, validation score, provenance and search-space size.",
            "7,980 test plate evaluations = 180 images × 11 variants (blurred input + 10 methods), 15.6 s on CPU.",
            "Paired bootstrap vs blur and vs proposed: 4,000 resamples, seed 42; per-stratum and per-image winners.",
        ]),
        ("36 labelled plates", "OCR readability probe", "Independent, task-level measure", ORANGE, [
            "Fixed front-end clahe8 chosen label-free on 24 tune sharp references; identical for blur, every method and sharp.",
            "12 variants × 36 plates = 432 RapidOCR runs; metrics: coverage, exact match, CER, edit distance.",
            "Sharp reference included as an oracle ceiling — it is not assumed to be readable.",
        ]),
    ]
    cx, cw, cg = 0.55, 3.95, 0.19
    for i, (tag, title, sub, acc, items) in enumerate(cols):
        x = cx + i * (cw + cg)
        card(slide, x, 3.18, cw, 2.28, fill=WHITE, line=LINE, accent=acc, accent_side="top")
        tf = textbox(slide, x + 0.18, 3.32, cw - 0.34, 0.22)
        add_para(tf, tag.upper(), first=True, size=8.8, bold=True, color=acc, space_after=0)
        tf = textbox(slide, x + 0.18, 3.56, cw - 0.34, 0.30)
        add_para(tf, title, first=True, size=13, bold=True, color=NAVY, space_after=0)
        tf = textbox(slide, x + 0.18, 3.87, cw - 0.34, 0.22)
        add_para(tf, sub, first=True, size=8.8, italic=True, color=SUBTLE, space_after=0)
        paras = [{"runs": t, "size": 9.3, "bullet": "•", "space_after": 3, "line_spacing": 0.99} for t in items]
        block(slide, x + 0.18, 4.14, cw - 0.32, 1.25, paras)

    pills = ["Same seed → same split", "Frozen JSON configs", "82 passing tests", "One CLI: python -m lp_enhance"]
    pw, pg = 2.88, 0.19
    for i, t in enumerate(pills):
        pill(slide, 0.55 + i * (pw + pg), 5.72, pw, 0.46, t, fill=LIGHT, color=NAVY, line=LINE, size=9.8)
    tf = textbox(slide, 0.55, 6.30, SW, 0.32)
    add_para(tf, "Guard-rails: training and tuning code has no path to the test split; evaluation validates the frozen configuration and its provenance before scoring.",
             first=True, size=9.4, color=MUTED, space_after=0)


# --------------------------------------------------------------------------- #
# Slide 8 — Ten methods table
# --------------------------------------------------------------------------- #
def slide_methods(prs: Presentation, d: dict) -> None:
    slide = new_slide(prs)
    header(slide, "03 · Methodology", "Ten enhancement methods, tuned on validation only")
    data = [
        ["Method", "Principle", "Search grid (candidates)", "Selected on validation", "Val SSIM ↑"],
        ["Histogram equalisation (HE)", "Global CDF mapping — no free parameters", "— (1)", "none", "0.3973"],
        ["CLAHE", "Local contrast on tiles, clipped histograms", "clip_limit {0.5…3.0} × tile {4, 8, 16} (18)", "clip_limit 0.5, tile_size 8", "0.7711"],
        ["Gamma correction", "Point transform s = 255 · (r/255)^γ", "γ {0.8, 0.85, 0.9, 0.95, 1.05, 1.1, 1.2} (7)", "γ = 0.95", "0.7744"],
        ["Unsharp masking (USM)", "I + λ · (I − G_σ * I)", "λ {0.1…1.5} × σ {0.5…2.0} (35)", "λ 0.1, σ 0.5, threshold 0", "0.7741"],
        ["Wiener deconvolution", "W = H* / (|H|² + K), analytic motion PSF", "length {2…37} × angle {−15°…15°} × K {0.003…0.3} (160)", "length 31 px, 7.5°, K 0.1", "0.7715"],
        ["Gaussian filtering", "Isotropic low-pass G_σ (reflect-101)", "σ {0.5…3.0}, 10 values (10)", "σ = 2.3", "0.7802"],
        ["Median filtering", "k × k running median, non-linear", "ksize {3, 5, 7, 9} (4)", "ksize = 9", "0.7787"],
        ["Multi-scale Retinex (MSR)", "Retinex at 3 scales, moment-matched output", "3 σ sets × std_scale {1.0, 1.15} (6)", "σ (30, 100, 250), std_scale 1.0", "0.7266"],
        ["CLAHE + USM (hybrid)", "CLAHE followed by unsharp mask", "top-3 CLAHE × 20-point USM grid (60)", "clip 0.5, tile 8; λ 0.1, σ 0.5", "0.7711"],
        ["Proposed GD-USM (hybrid)", "Gaussian denoise → unsharp mask", "top-3 Gaussian × 20-point USM grid (60)", "σ 2.3; λ 0.25, σ_usm 2.0, thr 0", "0.7804"],
    ]
    fills = [None] * 10
    fills[9] = TEAL_BG
    add_table(slide, 0.55, 1.34, SW, data, [1.72, 3.30, 3.20, 2.68, 1.33], row_h=0.40, header_h=0.36, font=9.7, header_font=8.8,
              aligns=["l", "l", "l", "l", "c"], fills=fills, row_bold={9}, row_colors={9: NAVY})
    tf = textbox(slide, 0.55, 5.97, SW, 0.26)
    add_para(tf, [("Validation SSIM on the 420 tune pairs (blurred baseline 0.7741). ", {"bold": True, "color": NAVY}),
                  ("Stage 1 = 241 candidates; stage 2 = 120. Methods 1–8 are the brief's required classical families; MSR, CLAHE + USM and GD-USM extend them. Exact grids: report Table 6 and configs/tuned_params.json.", {})],
             first=True, size=8.8, color=MUTED, space_after=0, line_spacing=0.98)
    callout(
        slide, 0.55, 6.26, SW, 0.62, None, [
            {"runs": [("Note the pattern already visible on validation: ", {"color": INK}),
                      ("the two smoothing filters and the proposed hybrid lead; HE, MSR and CLAHE trail.", {"bold": True, "color": NAVY})],
             "size": 10.2, "space_after": 0},
        ], accent=TEAL, bg=TEAL_BG,
    )


# --------------------------------------------------------------------------- #
# Slide 9 — Proposed GD-USM
# --------------------------------------------------------------------------- #
def slide_proposed(prs: Presentation, d: dict, tiles: dict[str, Path]) -> None:
    slide = new_slide(prs)
    header(slide, "03 · Methodology", "Proposed GD-USM: denoise first, then restore edge contrast")
    tf = textbox(slide, 0.55, 1.30, 6.0, 0.3)
    add_para(tf, "Why denoise, then sharpen?", first=True, size=14, bold=True, color=NAVY, space_after=0)
    bullets = [
        [("Blurred captures carry sensor noise, JPEG artefacts and blur halos; sharp references have more edge energy (gradient 5.14 vs 3.04).", {})],
        [("Sharpening a noisy input amplifies noise; smoothing alone erases useful residual contrast.", {})],
        [("GD-USM suppresses noise first, then restores a fraction of the high-frequency residual.", {})],
    ]
    block(slide, 0.55, 1.66, 6.02, 1.1, [{"runs": b, "size": 10.8, "bullet": "•", "space_after": 4, "line_spacing": 1.0} for b in bullets])

    card(slide, 0.55, 2.86, 6.02, 1.48, fill=LIGHT, line=LINE, accent=TEAL, accent_side="left")
    tf = textbox(slide, 0.78, 2.96, 5.66, 0.30)
    add_para(tf, "Frozen configuration", first=True, size=10.5, bold=True, color=TEAL, space_after=2)
    tf = textbox(slide, 0.78, 3.26, 5.68, 1.02)
    add_para(tf, "Stage 1 · Gaussian denoise", first=True, size=9.2, bold=True, color=NAVY, space_after=1)
    add_para(tf, "I₁ = G_σ * I      σ = 2.3", size=10.4, bold=True, color=INK, font="Consolas", space_after=3)
    add_para(tf, "Stage 2 · Unsharp mask", size=9.2, bold=True, color=NAVY, space_after=1)
    add_para(tf, "I₂ = I₁ + λ · (I₁ − G_usm * I₁)      λ = 0.25, σ_usm = 2.0, thr = 0", size=9.2, bold=True, color=INK, font="Consolas", space_after=0)

    tf = textbox(slide, 0.55, 4.50, 6.02, 0.3)
    add_para(tf, "Chosen by protocol, not by assumption", first=True, size=13.5, bold=True, color=NAVY, space_after=0)
    bullets = [
        [("Stage 1: ", {"bold": True}), ("10 Gaussian σ values → keep top 3. ", {}),
         ("Stage 2: ", {"bold": True}), ("20-point USM grid (λ, σ_usm) per base → 60 candidates each for GD-USM and CLAHE + USM.", {})],
        [("Best validation SSIM 0.7804 ", {"bold": True}), ("(blur 0.7741 · Gaussian 0.7802), frozen with full provenance in configs/tuned_params.json.", {})],
        [("Test verdict: ", {"bold": True}), ("better than every method including Gaussian — but by +0.0003 SSIM / +0.0049 dB PSNR (55.0 % of plates). About ", {}),
         ("95 % of the gain over blur is Gaussian smoothing alone.", {"bold": True, "color": TEAL})],
    ]
    block(slide, 0.55, 4.86, 6.02, 1.6, [{"runs": b, "size": 10.2, "bullet": "•", "space_after": 4, "line_spacing": 0.99} for b in bullets])

    # 2 x 2 tile illustration (grab4728: SSIM 0.716 -> 0.748 -> 0.746; sharp = oracle)
    t_x, t_w, t_h, t_gap = 6.85, 2.86, 1.23, 0.21
    tile_specs = [
        ("Blurred input — SSIM 0.716", tiles["blur"], t_x, 1.58),
        ("Stage 1 · Gaussian σ 2.3 — SSIM 0.748", tiles["stage1"], t_x + t_w + t_gap, 1.58),
        ("Stage 2 · GD-USM output — SSIM 0.746", tiles["stage2"], t_x, 3.22),
        ("Sharp reference — oracle", tiles["sharp"], t_x + t_w + t_gap, 3.22),
    ]
    for label, path, x, y in tile_specs:
        ltf = textbox(slide, x, y - 0.25, t_w, 0.22)
        add_para(ltf, label, first=True, size=8.6, bold=True, color=MUTED, space_after=0)
        picture(slide, path, x, y, t_w, t_h)
    tf = textbox(slide, 6.85, 4.48, 5.93, 0.22)
    add_para(tf, "Illustration on grab4728 (Example 06 in the report). SSIM vs the sharp reference.", first=True, size=8.2, color=SUBTLE, space_after=0)

    callout(
        slide, 6.85, 4.78, 5.93, 1.62, "Honest verdict", [
            {"runs": [("Statistically first under the protocol; practically ", {}),
                      ("“Gaussian denoising with a faint sharpening step”. ", {"bold": True, "color": NAVY}),
                      ("The hybrid improves on blur mainly by smoothing noise and halos, not by recovering characters — and it lowers SSIM on 11.7 % of test plates.", {})],
             "size": 10.4, "line_spacing": 1.02, "space_after": 0},
        ], accent=ORANGE, bg=ORANGE_BG, title_size=11.2,
    )


# --------------------------------------------------------------------------- #
# Slide 10 — Validation-only tuning + fig03
# --------------------------------------------------------------------------- #
def slide_tuning(prs: Presentation, d: dict) -> None:
    slide = new_slide(prs)
    header(slide, "03 · Methodology", "361 candidates, one metric, zero test data")
    bullets = [
        [("Stage 1 — per-method grid ", {"bold": True}), ("on the 420 tune pairs: 241 configurations (HE 1 · CLAHE 18 · gamma 7 · USM 35 · Wiener 160 · Gaussian 10 · median 4 · MSR 6).", {})],
        [("Stage 2 — hybrids: ", {"bold": True}), ("top-3 base configurations × 20-point USM grid → 60 candidates for GD-USM and 60 for CLAHE + USM.", {})],
        [("Selection metric: ", {"bold": True}), ("highest mean SSIM on validation, tie-break PSNR then MSE. All 361 rows are logged in outputs/tuning_results.csv.", {})],
        [("No test data: ", {"bold": True}), ("the test split is loaded only by the final evaluation stage — no test image influenced any parameter, grid or OCR protocol.", {})],
        [("Declared honestly: ", {"bold": True}), ("validation optima sit on grid bounds for CLAHE clip (0.5), median k (9) and USM amount (0.1). Grids were not extended after seeing test data.", {})],
    ]
    block(slide, 0.55, 1.34, 5.42, 4.3, [{"runs": b, "size": 10.9, "bullet": "•", "space_after": 7, "line_spacing": 1.02} for b in bullets])
    card(slide, 0.55, 5.42, 5.42, 1.24, fill=LIGHT, line=LINE, accent=NAVY, accent_side="left")
    tf = textbox(slide, 0.78, 5.52, 5.05, 1.08)
    add_para(tf, "Protocol recorded in the frozen file", first=True, size=10.4, bold=True, color=NAVY, space_after=2)
    add_para(tf, "selection_split = \"tune\"  ·  test_split_used_for_tuning = false  ·  420 / 420 tune images used  ·  seed 42  ·  elapsed 577 s",
             size=9.0, color=INK, font="Consolas", space_after=0, line_spacing=1.0)

    picture(slide, FIG / "fig03_tuning_curves.png", 6.15, 1.30, 6.63, 2.72)
    tf = textbox(slide, 6.15, 4.05, 6.63, 0.24)
    add_para(tf, [("Report Figure 3. ", {"bold": True, "color": NAVY}), ("Validation curves of every candidate; selected points are marked.", {})],
             first=True, size=8.4, color=MUTED, space_after=0)

    tuned = d["tuned"]
    base = tuned["baseline_blur"]
    methods = tuned["methods"]
    rows = [["Selection on 420 tune pairs", "Val SSIM ↑", "Val PSNR dB", "Val MSE ↓"]]
    rows.append(["Blurred input (baseline)", fmt(base["val_ssim"], 4), fmt(base["val_psnr"], 2), fmt(base["val_mse"], 1)])
    fills = [SOFT]
    for name, label in [("proposed", "Proposed GD-USM"), ("gaussian", "Gaussian σ 2.3"), ("median", "Median k 9"), ("gamma", "Gamma γ 0.95"), ("wiener", "Wiener (31 px, 7.5°, K 0.1)")]:
        m = methods[name]
        rows.append([label, fmt(m["val_ssim"], 4), fmt(m["val_psnr"], 2), fmt(m["val_mse"], 1)])
        fills.append(TEAL_BG if name == "proposed" else None)
    add_table(slide, 6.15, 4.36, 6.63, rows, [2.75, 1.30, 1.30, 1.28], row_h=0.30, header_h=0.31, font=9.2, header_font=8.4,
              fills=fills, row_bold={1}, row_colors={1: NAVY})


# --------------------------------------------------------------------------- #
# Slide 11 — Metrics and protocol
# --------------------------------------------------------------------------- #
def slide_metrics(prs: Presentation, d: dict) -> None:
    slide = new_slide(prs)
    header(slide, "03 · Methodology", "What we measure — and how uncertainty is quantified")
    cols = [
        ("Full-reference fidelity", "Every image vs its paired sharp reference", TEAL, [
            "MSE = (1/HW) Σ (x − y)² over all pixels; lower is better.",
            "PSNR = 10 · log₁₀(255² / MSE) dB; +∞ when images are identical.",
            "MAE = (1/HW) Σ |x − y| — extra measure from the brief's workflow.",
            "SSIM: 11 × 11 Gaussian window (σ 1.5), K₁ 0.01, K₂ 0.03, L 255, reflect-101; full-size map averaged.",
            "x = blurred or enhanced grayscale image; y = paired sharp reference.",
        ]),
        ("Statistics and uncertainty", "How large is the effect, image by image?", NAVY, [
            "Marginal 95 % CI for main means: mean ± 1.96 · s / √n (n = 180).",
            "Paired comparisons vs blur and vs proposed: percentile bootstrap, 4,000 resamples, seed 42.",
            "Per-image win counts (ties credited) and per-stratum breakdowns (n = 90 + 90).",
            "Mean per-image MSE reduction 100·(MSE_blur − MSE_method) / MSE_blur, distinct from the change in aggregate MSE.",
            "No multiplicity adjustment; secondary contrasts are exploratory.",
        ]),
        ("OCR readability probe", "Can a machine read the plate?", ORANGE, [
            "Engine: RapidOCR (onnxruntime), CPU; an optional dependency, independent of the enhancement code.",
            "Front-end fixed label-free on 24 tune sharp references → clahe8 (CLAHE clip 2.0, 8 × 8 tiles); same front-end for blur, all ten methods and sharp.",
            "36 hand-transcribed held-out test plates (19 normal + 17 low-light) × 12 variants = 432 runs.",
            "Strings normalised; metrics: detection coverage, exact match, CER, edit distance.",
            "Sharp reference = oracle ceiling. n = 36, one engine → comparative, indicative.",
        ]),
    ]
    notes = [
        ("Reference-based", "Every score compares a variant with the paired sharp image; no metric in the main tables is reference-free."),
        ("How to read a CI", "Intervals describe uncertainty across the 180 plates; overlapping CIs do not imply equal performance."),
        ("Probe, not benchmark", "OCR never feeds back: the front-end is fixed on tune sharp references, independent of the enhancement."),
    ]
    cw, cg = 3.95, 0.19
    for i, ((title, tag, acc, items), (ntitle, nbody)) in enumerate(zip(cols, notes)):
        x = 0.55 + i * (cw + cg)
        card(slide, x, 1.32, cw, 4.66, fill=WHITE, line=LINE, accent=acc, accent_side="top")
        tf = textbox(slide, x + 0.20, 1.50, cw - 0.38, 0.32)
        add_para(tf, title, first=True, size=14, bold=True, color=NAVY, space_after=0)
        tf = textbox(slide, x + 0.20, 1.84, cw - 0.38, 0.24)
        add_para(tf, tag, first=True, size=9.0, italic=True, color=SUBTLE, space_after=0)
        paras = [{"runs": it, "size": 9.7, "bullet": "•", "bullet_color": acc, "space_after": 5, "line_spacing": 1.0} for it in items]
        block(slide, x + 0.20, 2.18, cw - 0.36, 2.60, paras)
        callout(
            slide, x + 0.20, 4.86, cw - 0.40, 0.98, ntitle, [
                {"runs": nbody, "size": 8.7, "line_spacing": 0.99, "space_after": 0},
            ], accent=acc, bg=LIGHT, title_size=9.5, body_size=8.7,
        )
    callout(
        slide, 0.55, 6.14, SW, 0.68, None, [
            {"runs": [("Reading rule: ", {"bold": True, "color": NAVY}),
                      ("fidelity metrics answer “is it closer to the reference?”; OCR answers “can a machine read the plate?”. The two rankings disagree on LPBlur — so both are reported and never substituted for one another.", {})],
             "size": 10.3, "space_after": 0},
        ], accent=TEAL, bg=TEAL_BG,
    )


# --------------------------------------------------------------------------- #
# Slide 12 — Main test results (overall)
# --------------------------------------------------------------------------- #
def slide_results_overall(prs: Presentation, d: dict) -> None:
    slide = new_slide(prs)
    header(slide, "04 · Fidelity results", "Held-out test: mild denoising wins, contrast enhancement loses")
    s = d["summ"]
    order = ["blur", "proposed", "gaussian", "median", "wiener", "gamma", "unsharp", "clahe", "clahe_unsharp", "msr", "hist_eq"]
    labels = {
        "blur": "Blurred input (baseline)", "proposed": "Proposed GD-USM", "gaussian": "Gaussian filtering",
        "median": "Median filtering", "wiener": "Wiener deconvolution", "gamma": "Gamma correction",
        "unsharp": "Unsharp masking (USM)", "clahe": "CLAHE", "clahe_unsharp": "CLAHE + USM",
        "msr": "Multi-scale Retinex (MSR)", "hist_eq": "Histogram equalisation (HE)",
    }
    rows = [["Rank", "Method (n = 180)", "SSIM ↑", "PSNR dB ↑", "MSE ↓", "Time ms/img"]]
    fills: list[RGBColor | None] = []
    rank = 0
    for name in order:
        if name == "blur":
            rows.append(["—", labels[name], fmt(s.loc[name, "ssim_mean"], 3), fmt(s.loc[name, "psnr_mean"], 2), fmt(s.loc[name, "mse_mean"], 1), "—"])
            fills.append(SOFT)
        else:
            rank += 1
            rows.append([str(rank), labels[name], fmt(s.loc[name, "ssim_mean"], 3), fmt(s.loc[name, "psnr_mean"], 2), fmt(s.loc[name, "mse_mean"], 1), fmt(s.loc[name, "runtime_ms_mean"], 2)])
            fills.append(TEAL_BG if name == "proposed" else None)
    add_table(slide, 0.55, 1.32, 6.92, rows, [0.50, 2.22, 1.02, 1.12, 1.02, 1.04], row_h=0.332, header_h=0.36,
              font=9.6, header_font=8.3, fills=fills, row_bold={1}, row_colors={1: NAVY},
              aligns=["c", "l", "c", "c", "c", "c"])
    tf = textbox(slide, 0.55, 5.42, 6.92, 0.42)
    add_para(tf, [("Table 13 of the report. ", {"bold": True, "color": NAVY}),
                  ("Means vs paired sharp reference; 95 % analytic CIs, SD, medians and MAE are in outputs/metrics_summary.csv and the report table. Rank is by mean SSIM among enhancement methods.", {})],
             first=True, size=8.3, color=MUTED, space_after=0, line_spacing=0.98)
    callout(
        slide, 0.55, 5.86, 6.92, 0.90, "Ranking by mean SSIM", [
            {"runs": "proposed 0.7622 > Gaussian 0.7619 > median 0.7605 > Wiener 0.7571 > gamma 0.7568 ≈ USM ≈ blur 0.7564 > CLAHE 0.7544 > MSR 0.7066 > HE 0.4155",
             "size": 9.9, "bold": True, "color": NAVY, "line_spacing": 1.0, "space_after": 0},
        ], accent=TEAL, bg=TEAL_BG, title_size=10.2,
    )

    picture(slide, FIG / "fig04_test_metrics_overall.png", 7.72, 1.32, 5.06, 1.80)
    tf = textbox(slide, 7.72, 3.13, 5.06, 0.24)
    add_para(tf, [("Report Figure 4. ", {"bold": True, "color": NAVY}), ("Mean SSIM, PSNR and MSE with 95 % analytic CIs; HE is clipped.", {})],
             first=True, size=8.2, color=MUTED, space_after=0)
    bullets = [
        [("Proposed GD-USM ranks 1st: ", {"bold": True}), ("SSIM 0.762, PSNR 25.44 dB, MSE 433.3 vs blur 0.756 / 25.37 dB / 433.8. Pairwise gain +0.0059 SSIM (CI [+0.0050, +0.0068]) and +0.076 dB PSNR (CI [+0.053, +0.100]); better on 88.3 % of plates.", {})],
        [("Gaussian and median follow closely ", {"bold": True}), ("(+0.0056 and +0.0041 SSIM). Gaussian alone gives ≈ 95 % of the hybrid's SSIM gain.", {})],
        [("Contrast methods lose PSNR: ", {"bold": True}), ("CLAHE −0.48 dB · gamma −0.37 dB · Wiener −0.84 dB · MSR −0.94 dB.", {})],
        [("HE collapses: ", {"bold": True}), ("SSIM 0.415, PSNR 10.22 dB, MSE 8,082 — 18.6 × the baseline MSE.", {})],
        [("USM ≈ identity ", {"bold": True}), ("at the validation-selected amount 0.1; CLAHE + USM is numerically almost identical to CLAHE.", {})],
        [("Runtime is not the trade-off: ", {"bold": True}), ("eight methods take ≤ 1.71 ms per plate (median 1.71 ms, the rest ≤ 0.89 ms); only Wiener (4.81 ms) and MSR (32.85 ms) are slower.", {})],
    ]
    block(slide, 7.72, 3.44, 5.06, 3.3, [{"runs": b, "size": 9.7, "bullet": "•", "space_after": 4, "line_spacing": 0.99} for b in bullets])


# --------------------------------------------------------------------------- #
# Slide 13 — Results by illumination proxy stratum
# --------------------------------------------------------------------------- #
def slide_results_stratum(prs: Presentation, d: dict) -> None:
    slide = new_slide(prs)
    header(slide, "04 · Fidelity results", "Low light is easier for fidelity metrics — and harder for OCR")
    bc = d["by_cond"]
    order = [("blur", "Blurred input"), ("proposed", "Proposed GD-USM"), ("gaussian", "Gaussian"), ("median", "Median"),
             ("wiener", "Wiener"), ("clahe", "CLAHE"), ("gamma", "Gamma"), ("unsharp", "USM"), ("msr", "MSR"), ("hist_eq", "HE")]
    rows = [["Method", "Low SSIM ↑", "Low PSNR ↑", "Normal SSIM ↑", "Normal PSNR ↑"]]
    fills: list[RGBColor | None] = []
    bold_rows: set[int] = set()
    for name, label in order:
        lo = bc[(bc["method"] == name) & (bc["illumination"] == "low")].iloc[0]
        no = bc[(bc["method"] == name) & (bc["illumination"] == "normal")].iloc[0]
        rows.append([label, fmt(lo["ssim_mean"], 3), fmt(lo["psnr_mean"], 2), fmt(no["ssim_mean"], 3), fmt(no["psnr_mean"], 2)])
        if name == "blur":
            fills.append(SOFT)
        elif name == "proposed":
            fills.append(TEAL_BG)
            bold_rows.add(len(rows) - 2)
        else:
            fills.append(None)
    add_table(slide, 0.55, 1.32, 6.58, rows, [1.72, 1.13, 1.18, 1.30, 1.25], row_h=0.345, header_h=0.46, font=9.8, header_font=8.5,
              fills=fills, row_bold=bold_rows, row_colors={i: NAVY for i in bold_rows}, aligns=["l", "c", "c", "c", "c"])
    tf = textbox(slide, 0.55, 5.22, 6.58, 0.42)
    add_para(tf, [("Table 14 of the report (n = 90 per stratum). ", {"bold": True, "color": NAVY}),
                  ("Low light = mean blurred luminance < 50 / 255. Full MSE and paired differences vs blur are in outputs/tables/table_by_condition.csv.", {})],
             first=True, size=8.4, color=MUTED, space_after=0, line_spacing=0.98)
    callout(
        slide, 0.55, 5.74, 6.58, 1.0, "Takeaway", [
            {"runs": [("A single fixed method is a compromise: ", {"bold": True, "color": NAVY}),
                      ("low-light plates reward mild denoising; some normal-light plates reward Wiener or CLAHE — and the same low-light plates are the hardest for OCR even when sharp.", {})],
             "size": 10.2, "line_spacing": 1.0, "space_after": 0},
        ], accent=TEAL, bg=TEAL_BG, title_size=10.2,
    )

    picture(slide, FIG / "fig05_test_metrics_by_condition.png", 7.34, 1.32, 5.44, 1.76)
    tf = textbox(slide, 7.34, 3.12, 5.44, 0.24)
    add_para(tf, [("Report Figure 5. ", {"bold": True, "color": NAVY}), ("Mean SSIM and PSNR by stratum; error bars omitted.", {})],
             first=True, size=8.2, color=MUTED, space_after=0)
    bullets = [
        [("Low light is “easier” for fidelity: ", {"bold": True}), ("blurred input already SSIM 0.871 / 30.73 dB vs 0.641 / 20.00 dB in normal light. Less detail is there for blur to destroy (gradient 1.78 vs 4.30).", {})],
        [("Low-light winners: ", {"bold": True}), ("GD-USM and Gaussian (+0.007 SSIM, +0.15 dB PSNR, MSE 86.4 vs 87.9); median third. Gamma −0.73 dB · CLAHE −0.96 dB · MSR −1.02 dB · Wiener −1.12 dB · HE 7.18 dB.", {})],
        [("Normal light changes the ranking: ", {"bold": True}), ("Wiener leads SSIM (0.649, +0.008) but loses 0.55 dB PSNR and ~11 % MSE; GD-USM has the best PSNR (20.007, +0.005 dB) and CLAHE matches blur's MSE with +0.003 dB.", {})],
        [("Opposite behaviour by stratum ", {"bold": True}), ("is why per-stratum reporting matters more than a single overall mean.", {})],
    ]
    block(slide, 7.34, 3.44, 5.44, 3.3, [{"runs": b, "size": 9.8, "bullet": "•", "space_after": 5, "line_spacing": 0.99} for b in bullets])


# --------------------------------------------------------------------------- #
# Slide 14 — Paired and pairwise comparisons
# --------------------------------------------------------------------------- #
def slide_paired(prs: Presentation, d: dict) -> None:
    slide = new_slide(prs)
    header(slide, "04 · Fidelity results", "Paired tests: real but small gains — Gaussian is the real benchmark")
    p = d["paired"]
    order = [("proposed", "Proposed GD-USM"), ("gaussian", "Gaussian"), ("median", "Median"), ("wiener", "Wiener"),
             ("gamma", "Gamma"), ("unsharp", "USM"), ("clahe", "CLAHE"), ("msr", "MSR"), ("hist_eq", "HE")]
    rows = [["vs blurred input", "ΔSSIM [95 % CI]", "SSIM better", "ΔPSNR dB [95 % CI]", "PSNR better"]]
    fills: list[RGBColor | None] = []
    for name, label in order:
        r = p.loc[name]

        def cival(m, lo, hi, nd):
            def one(v):
                return ("+" if v >= 0 else "−") + f"{abs(float(v)):.{nd}f}"
            return f"{signed(m, nd)} [{one(lo)},{one(hi)}]"

        rows.append([label, cival(r.delta_ssim_mean, r.delta_ssim_ci_low, r.delta_ssim_ci_high, 4), f"{r.ssim_improved_pct:.1f} %",
                     cival(r.delta_psnr_mean, r.delta_psnr_ci_low, r.delta_psnr_ci_high, 3), f"{r.psnr_improved_pct:.1f} %"])
        fills.append(TEAL_BG if name == "proposed" else None)
    add_table(slide, 0.55, 1.32, 6.62, rows, [1.42, 1.85, 0.86, 1.68, 0.81], row_h=0.362, header_h=0.38, font=8.7, header_font=8.1,
              fills=fills, row_bold={1}, row_colors={1: NAVY}, aligns=["l", "c", "c", "c", "c"])
    tf = textbox(slide, 0.55, 5.02, 6.62, 0.3)
    add_para(tf, "Paired image-by-image differences vs blur; 4,000-resample percentile bootstrap, seed 42 (report Table 15).",
             first=True, size=8.3, color=SUBTLE, space_after=0)
    callout(
        slide, 0.55, 5.38, 6.62, 1.36, "Reading the paired table", [
            {"runs": [("Only proposed, Gaussian and median have ΔSSIM CIs wholly above zero. ", {"bold": True, "color": NAVY}),
                      ("USM's interval collapses to zero (amount 0.1 ≈ identity); CLAHE is significantly worse than blur in SSIM; gamma is SSIM-neutral but loses 0.37 dB; HE and MSR are decisively harmful.", {})],
             "size": 9.9, "line_spacing": 1.0, "space_after": 0},
        ], accent=TEAL, bg=TEAL_BG, title_size=10.3,
    )

    pw = d["pairwise"]
    order2 = [("gaussian", "Gaussian"), ("median", "Median"), ("wiener", "Wiener"), ("gamma", "Gamma"),
              ("unsharp", "USM"), ("clahe", "CLAHE"), ("msr", "MSR"), ("hist_eq", "HE")]
    rows2 = [["Proposed vs other", "ΔSSIM [95 % CI]", "Proposed better", "ΔPSNR dB"]]
    fills2: list[RGBColor | None] = []
    for name, label in order2:
        r = pw.loc[name]

        def cival2(m, lo, hi, nd):
            def one(v):
                return ("+" if v >= 0 else "−") + f"{abs(float(v)):.{nd}f}"
            return f"{signed(m, nd)} [{one(lo)},{one(hi)}]"

        rows2.append([label, cival2(r.delta_ssim_mean, r.delta_ssim_ci_low, r.delta_ssim_ci_high, 4), f"{r.ssim_reference_better_pct:.1f} %",
                      signed(r.delta_psnr_mean, 3)])
        fills2.append(TEAL_BG if name == "gaussian" else None)
    add_table(slide, 7.36, 1.32, 5.42, rows2, [1.38, 1.90, 1.10, 1.04], row_h=0.362, header_h=0.38, font=8.7, header_font=8.1,
              fills=fills2, row_bold={1}, row_colors={1: NAVY}, aligns=["l", "c", "c", "c"])
    callout(
        slide, 7.36, 4.80, 5.42, 1.94, "Gaussian is the real competitor", [
            {"runs": [("Against Gaussian the hybrid wins only 55.0 % of plates: ", {"bold": True, "color": NAVY}),
                      ("ΔSSIM +0.0003 (CI [+0.0002, +0.0004]), ΔPSNR +0.0049 dB. ", {}),
                      ("Real under the paired bootstrap, but tiny: ≈ 95 % of the hybrid's SSIM gain and ≈ 94 % of its PSNR gain come from Gaussian smoothing alone.", {})],
             "size": 10.0, "line_spacing": 1.01, "space_after": 4},
            {"runs": [("Against every non-Gaussian method the margin is clear: ", {"bold": True, "color": NAVY}),
                      ("ΔSSIM +0.0018 (median) to +0.3468 (HE), better on 70–100 % of plates.", {})],
             "size": 10.0, "line_spacing": 1.01, "space_after": 0},
        ], accent=ORANGE, bg=ORANGE_BG, title_size=10.8,
    )


# --------------------------------------------------------------------------- #
# Slide 15 — Per-image winners
# --------------------------------------------------------------------------- #
def slide_winners(prs: Presentation, d: dict) -> None:
    slide = new_slide(prs)
    header(slide, "04 · Fidelity results", "No single method wins every plate")
    w = d["winners"]
    ws = w[w["metric"] == "ssim"].set_index("method")
    wp = w[w["metric"] == "psnr"].set_index("method")

    picture(slide, FIG / "fig06_per_image_winners.png", 0.55, 1.40, 6.72, 2.78)
    tf = textbox(slide, 0.55, 4.22, 6.72, 0.24)
    add_para(tf, [("Report Figure 6. ", {"bold": True, "color": NAVY}), ("Images on which each method attains the best SSIM; every tied winner is credited.", {})],
             first=True, size=8.3, color=MUTED, space_after=0)
    callout(
        slide, 0.55, 4.72, 6.72, 1.32, "Mean rank ≠ per-image rank", [
            {"runs": [("Wiener and CLAHE win many individual plates even though their means are not better than blur. ", {}),
                      ("A per-image oracle needs the reference image and is not deployable; ", {"bold": True, "color": NAVY}),
                      ("for one fixed method, GD-USM or Gaussian is the defensible choice.", {})],
             "size": 10.3, "line_spacing": 1.01, "space_after": 0},
        ], accent=TEAL, bg=TEAL_BG, title_size=10.8,
    )
    tf = textbox(slide, 0.55, 6.22, 6.72, 0.42)
    add_para(tf, "232 winner credits across 180 plates — 52 plates have more than one winner. CLAHE & CLAHE + USM tie on 29 plates; Gaussian & proposed tie on 23.",
             first=True, size=8.6, color=SUBTLE, space_after=0, line_spacing=0.98)

    bullets = [
        [("SSIM winners: ", {"bold": True}), (f"Gaussian {int(ws.loc['gaussian','wins'])} ({ws.loc['gaussian','win_pct']:.1f} %), Wiener {int(ws.loc['wiener','wins'])} ({ws.loc['wiener','win_pct']:.1f} %), proposed {int(ws.loc['proposed','wins'])} ({ws.loc['proposed','win_pct']:.1f} %), CLAHE {int(ws.loc['clahe','wins'])} ({ws.loc['clahe','win_pct']:.1f} %), CLAHE + USM {int(ws.loc['clahe_unsharp','wins'])}, median {int(ws.loc['median','wins'])}, gamma {int(ws.loc['gamma','wins'])}.", {})],
        [("Nobody wins everything: ", {"bold": True}), ("HE, MSR and USM never win a single plate on SSIM; even the top method, Gaussian, wins only about one plate in three.", {})],
        [("PSNR winners are even more spread: ", {"bold": True}), (f"Gaussian {int(wp.loc['gaussian','wins'])} · CLAHE {int(wp.loc['clahe','wins'])} · CLAHE + USM {int(wp.loc['clahe_unsharp','wins'])} · proposed {int(wp.loc['proposed','wins'])} · median {int(wp.loc['median','wins'])} · Wiener {int(wp.loc['wiener','wins'])}.", {})],
        [("Ties are structural: ", {"bold": True}), ("CLAHE and CLAHE + USM give identical SSIM on 163 / 180 plates; Gaussian and proposed on 26 / 180.", {})],
        [("Why this matters: ", {"bold": True}), ("the average ranking hides substantial heterogeneity; a fixed pipeline cannot be optimal for every plate, which motivates a no-reference router (future work).", {})],
    ]
    block(slide, 7.56, 1.36, 5.22, 5.3, [{"runs": b, "size": 10.4, "bullet": "•", "space_after": 8, "line_spacing": 1.02} for b in bullets])


# --------------------------------------------------------------------------- #
# Slide 16 — Success examples
# --------------------------------------------------------------------------- #
def _pi(d: dict, eid: str, method: str):
    s = d["per_image"]
    return s[(s["id"] == eid) & (s["method"] == method)].iloc[0]


def _example_card(slide, x, y, w, h, title, metrics, body, *, accent=TEAL):
    card(slide, x, y, w, h, fill=WHITE, line=LINE, accent=accent, accent_side="top")
    tf = textbox(slide, x + 0.18, y + 0.14, w - 0.34, 0.24)
    add_para(tf, title, first=True, size=10.6, bold=True, color=NAVY, space_after=0)
    if metrics:
        tf = textbox(slide, x + 0.18, y + 0.40, w - 0.34, 0.46)
        for i, line in enumerate(metrics):
            add_para(tf, line, first=(i == 0), size=10.0, bold=True, color=accent, space_after=1, line_spacing=0.98)
        by = y + 0.90
    else:
        by = y + 0.44
    tf = textbox(slide, x + 0.18, by, w - 0.34, y + h - by - 0.10)
    add_para(tf, body, first=True, size=9.1, color=INK, space_after=0, line_spacing=1.0)


def slide_examples_success(prs: Presentation, d: dict) -> None:
    slide = new_slide(prs)
    header(slide, "05 · Visual examples", "Where GD-USM helps: large gains in both strata")
    for i, eid in enumerate(["grab3407", "grab4745"]):
        picture(slide, EX / f"comparison_{1 if i == 0 else 7:02d}.png", 0.55 + i * 6.23, 1.28, 6.0, 3.40)
    tf = textbox(slide, 0.55, 4.72, SW, 0.24)
    add_para(tf, [("Report Figures 9 and 15. ", {"bold": True, "color": NAVY}),
                  ("Each panel shows the blurred input, all ten enhancement methods and the paired sharp reference (bottom right); the green label marks proposed GD-USM. SSIM and PSNR are measured against the sharp reference.", {})],
             first=True, size=8.4, color=MUTED, space_after=0, line_spacing=0.98)

    b = _pi(d, "grab3407", "blur")
    p = _pi(d, "grab3407", "proposed")
    g = _pi(d, "grab3407", "gaussian")
    cl = _pi(d, "grab3407", "clahe")
    he = _pi(d, "grab3407", "hist_eq")
    _example_card(
        slide, 0.55, 5.02, 3.95, 1.94, "Example 01 · grab3407 — low light",
        [f"SSIM {b.ssim:.3f} → {p.ssim:.3f} ({signed(p.ssim - b.ssim, 4)})",
         f"PSNR {b.psnr:.2f} → {p.psnr:.2f} dB ({signed(p.psnr - b.psnr, 2)} dB)"],
        f"Largest GD-USM gain in the low-light stratum (rank 1 of 90). Gaussian is fractionally better on SSIM ({g.ssim:.3f} / {g.psnr:.2f} dB); median also gains. Wiener loses {b.psnr - _pi(d, 'grab3407', 'wiener').psnr:.2f} dB, CLAHE falls to {cl.psnr:.2f} dB and HE destroys the plate ({he.ssim:.3f} / {he.psnr:.2f} dB). The gain is cleaner background grain — the sharp reference still shows shapes the smoothed output lacks.",
    )
    b = _pi(d, "grab4745", "blur")
    p = _pi(d, "grab4745", "proposed")
    g = _pi(d, "grab4745", "gaussian")
    w = _pi(d, "grab4745", "wiener")
    cl = _pi(d, "grab4745", "clahe")
    he = _pi(d, "grab4745", "hist_eq")
    msr = _pi(d, "grab4745", "msr")
    _example_card(
        slide, 4.69, 5.02, 3.95, 1.94, "Example 07 · grab4745 — normal light",
        [f"SSIM {b.ssim:.3f} → {p.ssim:.3f} ({signed(p.ssim - b.ssim, 4)})",
         f"PSNR {b.psnr:.2f} → {p.psnr:.2f} dB ({signed(p.psnr - b.psnr, 2)} dB)"],
        f"Second-largest gain in the normal-light stratum (rank 2 of 90). Gaussian is nearly identical ({g.ssim:.3f} / {g.psnr:.2f} dB), and Wiener gains more SSIM here ({w.ssim:.3f}) without losing PSNR. CLAHE ({cl.psnr:.2f} dB), MSR ({msr.psnr:.2f} dB) and HE ({he.psnr:.2f} dB) all lose fidelity. Strokes look slightly firmer, yet the output is far from the sharp reference.",
    )
    _example_card(
        slide, 8.83, 5.02, 3.95, 1.94, "Reading the two panels", None,
        "In both success cases the improvement is a mild denoising effect: background grain and blur halos are reduced and stroke contrast gets a small lift, but no character shape is reconstructed. That is exactly what the aggregate numbers say — +0.0059 SSIM, 88.3 % of plates improved, and still zero OCR gain. Visual smoothness must not be confused with recovered information.",
        accent=ORANGE,
    )


# --------------------------------------------------------------------------- #
# Slide 17 — Failure examples
# --------------------------------------------------------------------------- #
def slide_examples_failure(prs: Presentation, d: dict) -> None:
    slide = new_slide(prs)
    header(slide, "05 · Visual examples", "Where it hurts: the same parameters can lower fidelity")
    for i, eid in enumerate(["grab1049", "grab460"]):
        picture(slide, EX / f"comparison_{4 if i == 0 else 10:02d}.png", 0.55 + i * 6.23, 1.28, 6.0, 3.40)
    tf = textbox(slide, 0.55, 4.72, SW, 0.26)
    add_para(tf, [("Report Figures 12 and 18. ", {"bold": True, "color": NAVY}),
                  ("Near-worst GD-USM losses in each stratum: Example 04 = 2nd-largest low-light loss, Example 10 = largest normal-light loss. Every variant is shown.", {})],
             first=True, size=8.4, color=MUTED, space_after=0, line_spacing=0.98)

    b = _pi(d, "grab1049", "blur")
    p = _pi(d, "grab1049", "proposed")
    cl = _pi(d, "grab1049", "clahe")
    ga = _pi(d, "grab1049", "gamma")
    wi = _pi(d, "grab1049", "wiener")
    he = _pi(d, "grab1049", "hist_eq")
    _example_card(
        slide, 0.55, 5.02, 3.95, 1.94, "Example 04 · grab1049 — low light",
        [f"SSIM {b.ssim:.3f} → {p.ssim:.3f} ({signed(p.ssim - b.ssim, 4)})",
         f"PSNR {b.psnr:.2f} → {p.psnr:.2f} dB ({signed(p.psnr - b.psnr, 2)} dB)"],
        f"Second-largest loss in the low-light stratum (rank 89 of 90). CLAHE, normally a loser, is best here ({cl.ssim:.3f} / {cl.psnr:.2f} dB); gamma ({ga.ssim:.3f} / {ga.psnr:.2f} dB) and the blurred input also beat GD-USM. This plate already has crisp edge structure, so smoothing removes real detail instead of noise. Wiener drops to {wi.psnr:.2f} dB, HE to {he.psnr:.2f} dB.",
    )
    b = _pi(d, "grab460", "blur")
    p = _pi(d, "grab460", "proposed")
    cl = _pi(d, "grab460", "clahe")
    ga = _pi(d, "grab460", "gamma")
    wi = _pi(d, "grab460", "wiener")
    he = _pi(d, "grab460", "hist_eq")
    _example_card(
        slide, 4.69, 5.02, 3.95, 1.94, "Example 10 · grab460 — normal light",
        [f"SSIM {b.ssim:.3f} → {p.ssim:.3f} ({signed(p.ssim - b.ssim, 4)})",
         f"PSNR {b.psnr:.2f} → {p.psnr:.2f} dB ({signed(p.psnr - b.psnr, 2)} dB)"],
        f"Worst GD-USM case in the whole test set (rank 90 of 90). CLAHE + USM leads ({cl.ssim:.3f} / {cl.psnr:.2f} dB) and gamma ({ga.ssim:.3f} / {ga.psnr:.2f} dB) also beats blur. Wiener rings badly ({wi.ssim:.3f} / {wi.psnr:.2f} dB) and HE collapses to {he.psnr:.2f} dB. A single fixed denoiser cannot suit every plate: the blur and noise structure differs.",
    )
    _example_card(
        slide, 8.83, 5.02, 3.95, 1.94, "The other side of the average", None,
        "GD-USM lowers SSIM on 11.7 % of test plates (21 / 180) and PSNR on 35.6 % (64 / 180). Four of the ten showcased plates are losses (Examples 04, 05, 09, 10), selected by rank rather than by outcome. That is why the report gives paired win rates, per-stratum tables and per-image winners instead of only means — and why a no-reference method router is the natural next step.",
        accent=ORANGE,
    )


# --------------------------------------------------------------------------- #
# Slide 18 — SSIM maps
# --------------------------------------------------------------------------- #
def slide_ssim_maps(prs: Presentation, d: dict) -> None:
    slide = new_slide(prs)
    header(slide, "05 · Visual examples", "Where do the metrics come from? Local SSIM maps")
    picture(slide, FIG / "fig07_ssim_maps.png", 0.55, 1.28, SW, 3.02)
    tf = textbox(slide, 0.55, 4.37, SW, 0.24)
    add_para(tf, [("Report Figure 19. ", {"bold": True, "color": NAVY}),
                  ("Example 03 · grab3022 (low light): top row shows the image variants, bottom row their local SSIM against the sharp reference. The colour scale runs from 0 (dark mismatch) to 1 (identical).", {})],
             first=True, size=8.4, color=MUTED, space_after=0, line_spacing=0.98)
    cards = [
        ("How to read the maps", "Each pixel is the local SSIM (11 × 11 Gaussian window, σ = 1.5) between a variant and the paired sharp reference. Pale means structurally close; dark purple means mismatch. The error concentrates on the character strokes — exactly the information that blur destroyed.", TEAL),
        ("What the enhancements change", "Blurred input: SSIM 0.929 / PSNR 32.29 dB. Gaussian and GD-USM: 0.936 / 32.46 dB — the stroke map lightens slightly (+0.007 SSIM). CLAHE: 0.917 / 31.67 dB, a little darker overall. HE: 0.363 / 7.13 dB — the map turns almost uniformly dark because global contrast moved every region away from the reference.", TEAL),
        ("Why the gain is small", "A +0.007 SSIM gain is a subtle lightening inside the character regions, not a new character. Even in the best maps the stroke outlines remain orange-red: the sharp reference is not reconstructed. A larger visual change (HE, MSR, CLAHE) does not mean closer to the reference — here it usually means further away.", ORANGE),
    ]
    cw, cg = 3.95, 0.19
    for i, (title, body, acc) in enumerate(cards):
        x = 0.55 + i * (cw + cg)
        card(slide, x, 4.80, cw, 1.94, fill=WHITE, line=LINE, accent=acc, accent_side="top")
        tf = textbox(slide, x + 0.18, 4.95, cw - 0.34, 0.26)
        add_para(tf, title, first=True, size=11.2, bold=True, color=NAVY, space_after=0)
        tf = textbox(slide, x + 0.18, 5.27, cw - 0.34, 1.36)
        add_para(tf, body, first=True, size=9.4, color=INK, space_after=0, line_spacing=1.0)


# --------------------------------------------------------------------------- #
# Slide 19 — OCR probe results
# --------------------------------------------------------------------------- #
def _ocr_stat(d: dict, method: str, cond: str | None = None) -> dict:
    s = d["ocr_results"]
    s = s[s["method"] == method]
    if cond is not None:
        s = s[s["illumination"] == cond]
    n = len(s)
    rec = s[s["recognised"] == True]  # noqa: E712
    return {
        "n": n,
        "coverage": float(s["recognised"].mean()),
        "exact": float(s["exact_match"].mean()),
        "cer": float((s["edit_distance"] / s["label_length"]).mean()),
        "ed": float(s["edit_distance"].mean()),
        "conf": float(rec["confidence"].mean()) if len(rec) else 0.0,
    }


def slide_ocr_results(prs: Presentation, d: dict) -> None:
    slide = new_slide(prs)
    header(slide, "06 · OCR readability probe", "Readability: OCR reads nothing after any of the ten methods")
    sh = _ocr_stat(d, "sharp")
    wi = _ocr_stat(d, "wiener")
    bl = _ocr_stat(d, "blur")
    ocr = d["ocr"]
    rows = [["Variant (n = 36 plates)", "Coverage", "Exact", "CER [95 % CI]", "Edit dist.", "Conf.*"]]
    rows.append(["Sharp reference — oracle", f"{sh['coverage'] * 100:.1f} %", f"{sh['exact'] * 100:.1f} %",
                 f"{sh['cer']:.3f} [{ocr.loc['sharp', 'cer_ci_low']:.3f}, {ocr.loc['sharp', 'cer_ci_high']:.3f}]", f"{sh['ed']:.2f}", f"{sh['conf']:.2f}"])
    for cond, label in [("normal", "normal light (n = 19)"), ("low", "low light (n = 17)")]:
        x = _ocr_stat(d, "sharp", cond)
        rows.append([f"   · {label}", f"{x['coverage'] * 100:.1f} %", f"{x['exact'] * 100:.1f} %", f"{x['cer']:.3f}", f"{x['ed']:.2f}", "—"])
    rows.append(["Wiener deconvolution", f"{wi['coverage'] * 100:.1f} %", f"{wi['exact'] * 100:.1f} %",
                 f"{wi['cer']:.3f} [{ocr.loc['wiener', 'cer_ci_low']:.3f}, {ocr.loc['wiener', 'cer_ci_high']:.3f}]", f"{wi['ed']:.2f}", f"{wi['conf']:.2f}"])
    for cond, label in [("normal", "normal light (n = 19)"), ("low", "low light (n = 17)")]:
        x = _ocr_stat(d, "wiener", cond)
        rows.append([f"   · {label}", f"{x['coverage'] * 100:.1f} %", f"{x['exact'] * 100:.1f} %", f"{x['cer']:.3f}", f"{x['ed']:.2f}", "—"])
    rows.append(["Blur + 9 other methods (each)", f"{bl['coverage'] * 100:.1f} %", f"{bl['exact'] * 100:.1f} %", f"{bl['cer']:.3f}", f"{bl['ed']:.2f}", "—"])
    fills = [SOFT, None, None, TEAL_BG, None, None, ORANGE_BG]
    bold = {3}
    add_table(slide, 0.55, 1.32, 6.95, rows, [2.18, 0.84, 0.72, 1.60, 0.80, 0.72], row_h=0.375, header_h=0.44, font=9.4, header_font=8.3,
              fills=fills, row_bold=bold, row_colors={i: NAVY for i in bold}, aligns=["l", "c", "c", "c", "c", "c"])
    tf = textbox(slide, 0.55, 4.52, 6.95, 0.26)
    add_para(tf, "* Mean confidence of recognised strings.  Report Tables 18–19.  Other methods = HE, CLAHE, gamma, USM, Gaussian, median, MSR, CLAHE + USM, proposed GD-USM.",
             first=True, size=7.9, color=SUBTLE, space_after=0, line_spacing=0.98)
    callout(
        slide, 0.55, 4.90, 6.95, 1.22, "A quantified null result", [
            {"runs": [("0 / 36 exact matches after every method. ", {"bold": True, "color": NAVY}),
                      ("One-sided 95 % upper bound on the true exact-match rate: 8.0 % (two-sided Clopper–Pearson 9.7 %). The sharp-oracle rate is 25.0 % [11.1, 38.9] with 69.4 % coverage — the recogniser, not the enhancer, is the limiting factor.", {})],
             "size": 9.8, "line_spacing": 1.0, "space_after": 0},
        ], accent=TEAL, bg=TEAL_BG, title_size=10.5,
    )
    callout(
        slide, 0.55, 6.22, 6.95, 0.68, None, [
            {"runs": [("Why so strict? ", {"bold": True, "color": NAVY}),
                      ("RapidOCR runs on the whole 350 × 150 crop with one fixed front-end; a plate-specific detector + recogniser might read more. Within this protocol the result is unambiguous: fidelity gains do not transfer to text.", {})],
             "size": 9.5, "line_spacing": 1.0, "space_after": 0},
        ], accent=ORANGE, bg=ORANGE_BG,
    )

    picture(slide, FIG / "fig08_ocr_summary.png", 7.72, 1.32, 5.06, 2.50)
    tf = textbox(slide, 7.72, 3.86, 5.06, 0.24)
    add_para(tf, [("Report Figure 7. ", {"bold": True, "color": NAVY}),
                  ("Coverage, exact match and CER overall and by stratum; error bars are 95 % bootstrap CIs.", {})],
             first=True, size=8.2, color=MUTED, space_after=0, line_spacing=0.98)
    bullets = [
        [("No enhancement unlocks recognition. ", {"bold": True}), ("Nine of the ten methods — including GD-USM, Gaussian and median — return no text at all on all 36 plates, exactly like the blurred baseline.", {})],
        [("Wiener is the only OCR-positive method. ", {"bold": True}), ("It returns three partial digit strings, all on normal-light plates (090 from 苏E7M090, 200 from 苏EKZ007, 93 from 苏U0593H), CER 0.972 — while losing 0.84 dB PSNR on average.", {})],
        [("Even the oracle has a ceiling. ", {"bold": True}), ("Sharp references give text on 25 / 36 plates (69.4 %) and exact matches on 9 / 36 (25.0 %). Normal light is far easier than low light: coverage 94.7 % vs 41.2 %.", {})],
        [("Fidelity is not readability. ", {"bold": True}), ("The SSIM/PSNR winners are OCR-invisible, and the only method with OCR fragments is one of the worst on PSNR. Both measures are reported, never substituted for one another.", {})],
    ]
    block(slide, 7.72, 4.24, 5.06, 2.65, [{"runs": b, "size": 9.8, "bullet": "•", "space_after": 5, "line_spacing": 1.0} for b in bullets])


# --------------------------------------------------------------------------- #
# Slide 20 — OCR showcase
# --------------------------------------------------------------------------- #
def slide_ocr_showcase(prs: Presentation, d: dict) -> None:
    slide = new_slide(prs)
    header(slide, "06 · OCR readability probe", "The only OCR fragments: Wiener reads parts of three plates")
    picture(slide, FIG / "fig09_ocr_showcase.png", 0.55, 1.32, 7.35, 3.98)
    tf = textbox(slide, 0.55, 5.36, 7.35, 0.24)
    add_para(tf, [("Report Figure 8. ", {"bold": True, "color": NAVY}),
                  ("The three test plates on which any method returned text, shown for blur, CLAHE, Wiener, proposed GD-USM and the sharp reference.", {})],
             first=True, size=8.4, color=MUTED, space_after=0, line_spacing=0.98)
    callout(
        slide, 0.55, 5.72, 7.35, 1.18, "Reading the showcase", [
            {"runs": [("Wiener's fragments are real but unusable: wrong lengths, wrong characters, none an exact plate. ", {"bold": True, "color": NAVY}),
                      ("Its fixed PSF (31 px, 7.5°, K = 0.1) only occasionally aligns with the true camera motion, so the fragments are rare and unreliable. Notice row 3: even the sharp reference is misread (J0593H for 苏U0593H) — a reminder that 25 % exact is the OCR ceiling on this set, not 100 %.", {})],
             "size": 9.8, "line_spacing": 1.0, "space_after": 0},
        ], accent=TEAL, bg=TEAL_BG, title_size=10.5,
    )
    ocr = d["ocr_results"]

    def row(eid: str, method: str):
        return ocr[(ocr["id"] == eid) & (ocr["method"] == method)].iloc[0]

    specs = [
        ("grab436", "normal", TEAL, "苏E7M090"),
        ("grab6583", "normal", TEAL, "苏EKZ007"),
        ("grab1226", "normal", ORANGE, "苏U0593H"),
    ]
    for i, (eid, cond, acc, _label) in enumerate(specs):
        y = 1.32 + i * 1.72
        w = row(eid, "wiener")
        s = row(eid, "sharp")
        card(slide, 8.12, y, 4.66, 1.56, fill=WHITE, line=LINE, accent=acc, accent_side="left")
        tf = textbox(slide, 8.36, y + 0.13, 4.24, 0.26)
        add_para(tf, [(f"{eid}  ·  {cond} light  ·  {s['label']}", {"bold": True, "color": NAVY, "size": 10.8})], first=True, space_after=2)
        tf = textbox(slide, 8.36, y + 0.42, 4.24, 1.04)
        if s["exact_match"]:
            oracle_txt = f"the sharp oracle reads the plate exactly (conf {s['confidence']:.2f})."
        else:
            oracle_txt = f"even the sharp oracle misreads it as “{s['text']}” (edit distance {int(s['edit_distance'])}, conf {s['confidence']:.2f})."
        add_para(tf, [("Wiener → ", {"bold": True, "color": acc, "size": 10.0}),
                      (f"“{w['text']}”", {"bold": True, "color": INK, "size": 10.2}),
                      (f"  (conf {w['confidence']:.2f}, edit distance {int(w['edit_distance'])}).", {"color": INK, "size": 10.0})],
                 first=True, space_after=3, line_spacing=1.0)
        add_para(tf, [("Blur, CLAHE and GD-USM return no text; ", {"color": MUTED, "size": 9.8}), (oracle_txt, {"color": MUTED, "size": 9.8})],
                 space_after=0, line_spacing=1.0)
    callout(
        slide, 8.12, 6.52, 4.66, 0.38, None, [
            {"runs": [("Probe scale: 36 plates × 12 variants = 432 RapidOCR runs.", {"bold": True, "color": NAVY})],
             "size": 9.0, "space_after": 0, "align": PP_ALIGN.CENTER},
        ], accent=NAVY, bg=LIGHT,
    )
    # re-centre the small probe-scale note vertically
    # (callout textbox starts at +0.12; with 0.38 height the single line needs tighter padding)


# --------------------------------------------------------------------------- #
# Slide 21 — Task 3 answers
# --------------------------------------------------------------------------- #
def slide_task3(prs: Presentation, d: dict) -> None:
    slide = new_slide(prs)
    header(slide, "07 · Task 3 answers", "The four comparison questions, answered from the evidence")
    data = [
        ["Task 3 question", "Answer supported by the evidence", "Evidence"],
        ["Which method improves character visibility?",
         "None restores characters destroyed by motion blur. Mild denoising (Gaussian, median, GD-USM) cleans noise and halos around strokes, and contrast methods can make strokes look crisper to a human eye — yet no method yields a single OCR character on the blurred plates. Only Wiener produces partial fragments, on 3 / 36 normal-light plates, and none is exact.",
         "§6.6–6.7 · Tables 18–19 · Figures 7–8"],
        ["Which method handles low illumination better?",
         "Gaussian σ = 2.3 and proposed GD-USM: low-light SSIM 0.879 (blur 0.871), PSNR 30.88 dB (blur 30.73), MSE 86.4 (blur 87.9); median is third. CLAHE (−0.96 dB), Wiener (−1.12 dB), gamma (−0.73 dB) and MSR (−1.02 dB) lose PSNR in low light; HE collapses (7.18 dB). Low-light plates are easier for fidelity yet harder for OCR, even when sharp.",
         "§6.3 · Table 14 · Figure 5"],
        ["Which method reduces blur without introducing excessive noise?",
         "No classical method truly removes real motion blur without artefacts. Wiener removes some blur but adds ringing and noise (PSNR −0.84 dB); USM at the tuned strength changes nothing. Gaussian, median and GD-USM suppress noise rather than deblur. GD-USM is the best fidelity/noise compromise; Wiener is the only method whose structural recovery is visible and OCR-detectable at all.",
         "§6.2–6.4 · Tables 13–16"],
        ["Which method preserves character edges and details?",
         "By full-reference metrics, Gaussian, median and GD-USM (highest SSIM) preserve global structure best, although they soften stroke edges slightly. USM is designed for edges but at amount 0.1 is effectively identity; stronger amounts amplified noise on validation. Wiener invents ringing; CLAHE and gamma sharpen apparent edges while shifting intensities; HE and MSR damage both edges and tones.",
         "§6.2 · §7.2–7.4 · Figures 9–19"],
    ]
    add_table(slide, 0.55, 1.30, SW, data, [1.92, 8.55, 1.76], row_h=0.86, header_h=0.42, font=9.3, header_font=8.8,
              fills=[None, None, None, None], row_bold=set(), aligns=["l", "l", "l"])
    callout(
        slide, 0.55, 5.42, SW, 1.10, "Bottom line", [
            {"runs": [("For fidelity choose GD-USM (or plain Gaussian); for low light the same two methods lead. ", {"bold": True, "color": NAVY}),
                      ("But no classical method here truly deblurs: GD-USM is a gentle denoiser with faint sharpening, USM tuned to near-identity, and Wiener alone attempts inversion at the cost of PSNR and ringing — the single method with any (partial) OCR reading. The evidence supports a fidelity/noise compromise, not a claim of restored readability.", {})],
             "size": 10.2, "line_spacing": 1.02, "space_after": 0},
        ], accent=TEAL, bg=TEAL_BG, title_size=10.8,
    )
    tf = textbox(slide, 0.55, 6.63, SW, 0.26)
    add_para(tf, "Quoted figures are held-out test means (n = 180; n = 90 per stratum). Section, table and figure numbers refer to docs/Final_Report.pdf; §2.2 of the report tabulates how every sentence of the brief is covered.",
             first=True, size=8.3, color=SUBTLE, space_after=0, line_spacing=0.98)


# --------------------------------------------------------------------------- #
# Slide 22 — Limitations and future work
# --------------------------------------------------------------------------- #
def slide_limitations(prs: Presentation, d: dict) -> None:
    slide = new_slide(prs)
    header(slide, "07 · Limitations & future work", "What this study does not show — and where to go next")
    cols = [
        (0.55, "Limitations", "What this project cannot claim", ORANGE, ORANGE_BG, [
            [("One dataset, one degradation family. ", {"bold": True}), ("Every result is on LPBlur crops; other sensors, plate layouts, languages and blur types are untested.", {})],
            [("No weather labels. ", {"bold": True}), ("The brief mentions rainy images, but the released archive has none. “Low light” is a luminance proxy (< 50 / 255), not measured illuminance (counts at 40 / 50 / 60 / 70: 1,325 / 2,118 / 2,906 / 3,690).", {})],
            [("Small gains, mostly denoising. ", {"bold": True}), ("+0.0059 SSIM / +0.076 dB PSNR over blur; ≈ 95 % of the SSIM gain is Gaussian σ = 2.3 alone. A blind global Wiener PSF cannot match per-image motion.", {})],
            [("Metrics have blind spots. ", {"bold": True}), ("PSNR and SSIM reward closeness to a paired sharp reference that is itself motion-affected, and they do not measure human legibility. LPIPS was suggested in the brief but not computed.", {})],
            [("OCR evidence is indicative. ", {"bold": True}), ("n = 36 plates, one engine (RapidOCR), 25 % exact even on sharp references; 0 / 36 exact after any method has a one-sided 95 % upper bound of 8.0 %. A plate-specific detector / recogniser may differ.", {})],
            [("Search and scope limits. ", {"bold": True}), ("Validation optima hit grid bounds for CLAHE clip (0.5) and median k (9); deep learning (optional) and per-image method selection were not attempted; timings come from one CPU laptop.", {})],
        ]),
        (6.76, "Future work", "Natural next steps", TEAL, TEAL_BG, [
            [("Learned deblurring. ", {"bold": True}), ("Train or evaluate LPDGAN- or Restormer-style models on the same splits, with this classical pipeline as the baseline and fallback.", {})],
            [("Per-image blur estimation. ", {"bold": True}), ("Estimate the PSF blindly from each plate (glare, edge profiles) so Wiener ringing is avoided; or unfold a Wiener layer into a small network.", {})],
            [("No-reference method routing. ", {"bold": True}), ("Per-image winners are spread across Gaussian, Wiener, GD-USM and CLAHE; a lightweight no-reference score could pick the method per plate, using the 180-plate results as training labels.", {})],
            [("Richer readability evaluation. ", {"bold": True}), ("A larger hand-transcribed set, several OCR engines (PaddleOCR, Tesseract, commercial ALPR), character-level detection and a human legibility study.", {})],
            [("More degradation axes and formats. ", {"bold": True}), ("Rain, glare, compression strength and motion direction; colour inputs and other plate formats, including the 8-character green new-energy plates already present in the 36 labels.", {})],
            [("Perceptual and task metrics. ", {"bold": True}), ("LPIPS / NIQE / BRISQUE, downstream ALPR exact-match, and nested cross-validation or a power analysis to calibrate the small effect sizes.", {})],
        ]),
    ]
    for x, kicker, sub, acc, bg, items in cols:
        card(slide, x, 1.30, 6.02, 5.58, fill=WHITE, line=LINE, accent=acc, accent_side="top")
        tf = textbox(slide, x + 0.24, 1.46, 5.55, 0.24)
        add_para(tf, kicker.upper(), first=True, size=9.2, bold=True, color=acc, space_after=0)
        tf = textbox(slide, x + 0.24, 1.71, 5.55, 0.32)
        add_para(tf, sub, first=True, size=14, bold=True, color=NAVY, space_after=0)
        block(slide, x + 0.24, 2.16, 5.56, 4.6, [{"runs": it, "size": 11.3, "bullet": "•", "bullet_color": acc, "space_after": 9, "line_spacing": 1.02} for it in items])


# --------------------------------------------------------------------------- #
# Slide 23 — Conclusion and lessons
# --------------------------------------------------------------------------- #
def slide_conclusion(prs: Presentation, d: dict) -> None:
    slide = new_slide(prs)
    header(slide, "07 · Conclusion", "What the evidence supports — in five sentences")
    s = d["summ"]
    kw = dict(w=2.93, h=1.34, value_size=21.5, label_size=9.2)
    kpi(slide, 0.55, 1.30, value=f"{s.loc['blur', 'ssim_mean']:.3f} → {s.loc['proposed', 'ssim_mean']:.3f}",
        label="Mean SSIM, blurred input → GD-USM (+0.0059; better on 88.3 % of plates)", accent=TEAL, **kw)
    kpi(slide, 3.65, 1.30, value=f"{s.loc['blur', 'psnr_mean']:.2f} → {s.loc['proposed', 'psnr_mean']:.2f} dB",
        label="Mean PSNR (+0.076 dB; MSE 433.8 → 433.3; Gaussian alone gives ≈ 95 % of the SSIM gain)", accent=TEAL, **kw)
    kpi(slide, 6.75, 1.30, value="0 / 36",
        label="Plates read exactly by OCR after any of the ten methods (blurred baseline also 0 / 36)", accent=ORANGE, value_color=ORANGE, w=2.93, h=1.34, value_size=25.5, label_size=9.2)
    kpi(slide, 9.85, 1.30, value="25.0 %",
        label="Exact-match rate of the sharp reference oracle (9 / 36; coverage 69.4 %)", accent=NAVY, w=2.93, h=1.34, value_size=25.5, label_size=9.2)

    tf = textbox(slide, 0.55, 2.84, SW, 0.30)
    add_para(tf, "What we take away", first=True, size=14, bold=True, color=NAVY, space_after=0)
    takeaways = [
        ("The protocol holds.", "One luminance transform for both images, selection only on the 420 tune pairs, frozen configs, a single evaluation on 180 held-out pairs, paired bootstrap CIs and 82 passing tests. Every table and headline KPI in this deck is generated from the CSV / JSON outputs."),
        ("GD-USM ranks first under the brief's protocol.", "Highest mean SSIM (0.7622), PSNR (25.44 dB) and MSE (433.3) among ten methods, and better than blur on 88.3 % of plates. It also beats every other method under the paired bootstrap — including Gaussian, but only by +0.0003 SSIM / +0.0049 dB."),
        ("The gain is denoising, not deblurring.", "Gaussian σ = 2.3 alone supplies ≈ 95 % of the SSIM gain. Contrast methods move pixels away from the sharp reference: HE collapses to SSIM 0.415 / PSNR 10.22 dB, while MSR, CLAHE and gamma lose PSNR on average."),
        ("Readability is a different question.", "OCR reads 0 / 36 blurred plates after any of the ten methods; Wiener gives three partial fragments (normal light only) at the price of −0.84 dB PSNR. Even the sharp oracle is only 25.0 % exact with 69.4 % coverage."),
        ("Negative results, stated honestly.", "Classical grayscale enhancement as tested does not make blurred LPBlur plates machine-readable. Win rates, per-stratum results, per-image winners and the OCR oracle give a defensible answer to all four tasks — and a clean baseline for learned deblurring."),
    ]
    y = 3.22
    for i, (lead, body) in enumerate(takeaways, start=1):
        tf = textbox(slide, 0.55, y, 0.42, 0.36)
        add_para(tf, f"{i}", first=True, size=15, bold=True, color=TEAL_L, space_after=0)
        tf = textbox(slide, 0.98, y - 0.01, 11.8, 0.62)
        add_para(tf, [(lead + "  ", {"bold": True, "color": NAVY, "size": 10.7}), (body, {"color": INK, "size": 10.4})],
                 first=True, space_after=0, line_spacing=1.0)
        y += 0.52
    callout(
        slide, 0.55, 6.00, SW, 0.92, None, [
            {"runs": [("One-sentence answer to the brief:  ", {"bold": True, "color": NAVY}),
                      ("on 600 balanced LPBlur pairs under a leakage-free protocol, GD-USM gives the best fidelity of ten classical grayscale methods — but the gain is mostly mild denoising (+0.0059 SSIM), no method restores characters destroyed by real motion blur, and OCR reads zero blurred plates before and after enhancement.", {"italic": True, "color": INK})],
             "size": 10.2, "line_spacing": 1.02, "space_after": 0},
        ], accent=TEAL, bg=TEAL_BG,
    )


# --------------------------------------------------------------------------- #
# Slide 24 — Reproducibility and deliverables
# --------------------------------------------------------------------------- #
def _code_card(slide, l: float, t: float, w: float, h: float, lines: list[tuple[str, str]]) -> None:
    rect(slide, l, t, w, h, fill=NAVY_D, line=None, rounded=True, radius=0.05)
    tf = textbox(slide, l + 0.22, t + 0.14, w - 0.40, h - 0.24)
    for i, (cmd, comment) in enumerate(lines):
        runs = [(cmd, {"color": RGBColor(0xE8, 0xF1, 0xF8), "font": "Consolas", "size": 9.3})]
        if comment:
            runs.append(("  " + comment, {"color": RGBColor(0x8F, 0xD3, 0xD8), "font": "Consolas", "size": 9.3}))
        add_para(tf, runs, first=(i == 0), space_after=2.2, line_spacing=1.0)


def _deliverable(slide, x: float, y: float, w: float, h: float, num: str, title: str, body: str, accent: RGBColor) -> None:
    card(slide, x, y, w, h, fill=WHITE, line=LINE, accent=accent, accent_side="left")
    pill(slide, x + 0.16, y + 0.15, 0.36, 0.34, num, fill=accent, color=WHITE, size=9.0)
    tf = textbox(slide, x + 0.64, y + 0.10, w - 0.78, 0.25)
    add_para(tf, title, first=True, size=10.4, bold=True, color=NAVY, space_after=0)
    tf = textbox(slide, x + 0.64, y + 0.36, w - 0.78, h - 0.42)
    add_para(tf, body, first=True, size=8.8, color=MUTED, space_after=0, line_spacing=0.99)


def slide_reproducibility(prs: Presentation, d: dict) -> None:
    slide = new_slide(prs)
    header(slide, "08 · Reproducibility", "One repository, one command chain, every number regenerated")
    tf = textbox(slide, 0.55, 1.28, 6.15, 0.28)
    add_para(tf, "Reproduce every number", first=True, size=13, bold=True, color=NAVY, space_after=0)
    _code_card(slide, 0.55, 1.64, 6.15, 1.86, [
        ("python -m pip install -r requirements-dev.txt", "# core + OCR + tests + docs"),
        ("python -m lp_enhance all --skip-tune --skip-ocr", "# frozen config, < 1 min"),
        ("python -m lp_enhance all --skip-tune", "# + OCR probe, ≈ 7 min"),
        ("python -m lp_enhance all", "# full retune (361 candidates), ≈ 16–17 min"),
        ("python scripts/build_report.py", "# Final_Report.html + .pdf (Chrome)"),
        ("python scripts/build_presentation.py", "# Presentation.pptx + .pdf (PowerPoint)"),
        ("python -m pytest -q", "# 82 passed"),
    ])
    tf = textbox(slide, 0.55, 3.64, 6.15, 0.28)
    add_para(tf, "Environment, runtime and determinism", first=True, size=13, bold=True, color=NAVY, space_after=0)
    card(slide, 0.55, 3.98, 6.15, 2.86, fill=LIGHT, line=LINE, accent=TEAL, accent_side="left")
    items = [
        [("Stack: ", {"bold": True}), ("Python 3.14.7 venv · numpy 2.5.4 · OpenCV 5.1.0 · Pillow 13.0.0 · pandas 3.1.2 · matplotlib 3.11.2 · pytest 9.2.0.", {})],
        [("Optional OCR: ", {"bold": True}), ("RapidOCR 1.2.3 + onnxruntime 1.32.0 (CPU only; skipped cleanly when absent).", {})],
        [("Docs toolchain: ", {"bold": True}), ("python-pptx 1.0.2 · PyMuPDF 2.3 · headless Chrome · PowerPoint COM export.", {})],
        [("Hardware: ", {"bold": True}), ("Windows 11 Home · Intel Core i5-10500H (6 cores / 12 threads) · 8 GB RAM.", {})],
        [("Measured runtime: ", {"bold": True}), ("prepare < 1 s · tune 577.2 s · evaluate 15.6 s · OCR 366.9 s · visualize 20.5 s · tests ≈ 1.5 s.", {})],
        [("Determinism: ", {"bold": True}), ("seeds 42 (subset, tuning subsets, bootstrap) and 2026 (OCR transcription sample); every method is deterministic on CPU.", {})],
    ]
    block(slide, 0.80, 4.12, 5.72, 2.66, [{"runs": it, "size": 9.8, "bullet": "•", "space_after": 4, "line_spacing": 1.0} for it in items])

    tf = textbox(slide, 6.95, 1.28, 5.83, 0.28)
    add_para(tf, "Deliverables checklist", first=True, size=13, bold=True, color=NAVY, space_after=0)
    dels = [
        ("01", "README.md", "Instructor-facing guide: overview, setup, pipeline, dataset audit, methods, results, discussion, FAQ and member placeholders.", TEAL),
        ("02", "docs/Final_Report.pdf  ·  Final_Report.html", "44 pages, 19 figures, 24 tables, clickable two-pass table of contents, footers, outline and metadata.", NAVY),
        ("03", "docs/Presentation.pptx  ·  Presentation.pdf", "This editable 25-slide 16:9 deck, exported with PowerPoint; tables and figures are generated from the frozen outputs at build time.", NAVY),
        ("04", "lp_enhance/  ·  scripts/  ·  tests/", "13 modules (10 methods, metrics, tuning, evaluation, OCR, figures), data and report / deck builders, 82 passing tests.", TEAL),
        ("05", "data/  ·  configs/  ·  outputs/", "600 RGB pairs + grayscale caches; frozen tuned_params.json and ocr_protocol.json; metrics, tables, figures, OCR results.", TEAL),
    ]
    for i, (num, title, body, acc) in enumerate(dels):
        _deliverable(slide, 6.95, 1.66 + i * 1.055, 5.83, 0.97, num, title, body, acc)


# --------------------------------------------------------------------------- #
# Slide 25 — References and Q&A
# --------------------------------------------------------------------------- #
def slide_references(prs: Presentation, d: dict) -> None:
    slide = new_slide(prs)
    header(slide, "References", "References and discussion")
    refs = [
        "Image Processing course staff. Image Processing Course Project — Performance Task (groups 5–6, deadline 27/12/2026). Course brief.",
        "H. Gong, M. Li, J. Wu, X. Qiu, J. Wang, Y. Zhang, S. Chen, and H. Zhang. A Dataset and Model for Realistic License Plate Deblurring. IJCAI 2024. arXiv:2404.13677.",
        "H. Gong et al. LPBlur dataset and LPDGAN code repository. github.com/haoyGONG/LPDGAN (accessed 2026).",
        "R. C. Gonzalez and R. E. Woods. Digital Image Processing, 4th ed. Pearson, 2018.",
        "K. Zuiderveld. Contrast Limited Adaptive Histogram Equalization. Graphics Gems IV, Academic Press, 1994, pp. 474–485.",
        "A. Polesel, G. Ramponi, and V. J. Mathews. Image Enhancement via Adaptive Unsharp Masking. IEEE TIP, 9(3):505–510, 2000.",
        "N. Wiener. Extrapolation, Interpolation, and Smoothing of Stationary Time Series. MIT Press, 1949.",
        "D. J. Jobson, Z. Rahman, and G. A. Woodell. A Multiscale Retinex for Bridging the Gap Between Color Images and the Human Observation of Scenes. IEEE TIP, 6(7):965–976, 1997.",
        "Z. Wang, A. C. Bovik, H. R. Sheikh, and E. P. Simoncelli. Image Quality Assessment: From Error Visibility to Structural Similarity. IEEE TIP, 13(4):600–612, 2004.",
        "B. Efron and R. J. Tibshirani. An Introduction to the Bootstrap. Chapman & Hall, 1993.",
        "RapidAI. RapidOCR 1.2.3 — onnxruntime-based OCR toolkit. github.com/RapidAI/RapidOCR (accessed 2026).",
        "Full reference list (14 entries), including Levenshtein (1966), Zhang et al. LPIPS (CVPR 2018) and Du et al. ALPR review (2013): docs/Final_Report.pdf, References.",
    ]
    paras = []
    for i, r in enumerate(refs, start=1):
        paras.append({"runs": [(f"[{i}]  ", {"bold": True, "color": TEAL, "size": 9.2}), (r, {"color": INK if i < len(refs) else MUTED, "size": 9.2, "italic": i == len(refs)})],
                      "space_after": 5.5, "line_spacing": 1.0})
    block(slide, 0.55, 1.38, 7.30, 3.55, paras)
    callout(
        slide, 0.55, 5.12, 7.30, 1.62, "Data and code notes", [
            {"runs": [("LPBlur images belong to the original authors and are used unmodified for non-commercial coursework (cite Gong et al., IJCAI 2024). ", {}),
                      ("The 600-pair subset, grayscale caches, frozen configs and CSV outputs ship with the project; the full archive (112 MB zipped, ≈ 1 GB extracted) is fetched on demand by scripts/download_data.py.", {})],
             "size": 9.4, "line_spacing": 1.01, "space_after": 4},
            {"runs": [("The deck is generated by scripts/build_presentation.py from the same outputs as the report. Member names and IDs on slide 1 and 25, on the report cover and in §10, and in the README are placeholders to be filled before submission.", {"color": MUTED})],
             "size": 8.8, "line_spacing": 1.0, "space_after": 0},
        ], accent=TEAL, bg=TEAL_BG, title_size=10.5,
    )

    rect(slide, 8.12, 1.30, 4.66, 5.58, fill=NAVY, line=None, rounded=True, radius=0.035)
    rect(slide, 8.12, 1.30, 4.66, 0.09, fill=TEAL_L)
    tf = textbox(slide, 8.48, 1.72, 3.94, 0.62)
    add_para(tf, "Thank you", first=True, size=32, bold=True, color=WHITE, space_after=0)
    tf = textbox(slide, 8.48, 2.38, 3.94, 0.32)
    add_para(tf, "Questions & discussion", first=True, size=15, color=RGBColor(0x8F, 0xD3, 0xD8), space_after=0)
    rect(slide, 8.48, 2.86, 1.0, 0.05, fill=TEAL_L)
    tf = textbox(slide, 8.48, 3.04, 3.94, 0.86)
    add_para(tf, "Group 5 / 6", first=True, size=10.5, bold=True, color=PALE_BLUE, space_after=3)
    add_para(tf, "[Member 1] · [Member 2] · [Member 3] · [Member 4] · [Member 5] · [Member 6]", size=9.4, color=DIM_BLUE, space_after=2, line_spacing=1.0)
    add_para(tf, "Deadline 27/12/2026", size=9.4, color=DIM_BLUE, space_after=0)
    tf = textbox(slide, 8.48, 4.18, 3.94, 1.2)
    add_para(tf, "Project pack", first=True, size=9.2, bold=True, color=RGBColor(0x8F, 0xD3, 0xD8), space_after=4)
    for line in ["README.md — setup, method and discussion", "docs/Final_Report.pdf — 44 pages", "docs/Presentation.pdf — 25 slides", "configs/ + outputs/ — frozen numbers"]:
        add_para(tf, [("▸  ", {"color": TEAL_L, "size": 9.8}), (line, {"color": PALE_BLUE, "size": 9.8})], space_after=3, line_spacing=1.0)
    pill(slide, 8.48, 5.86, 3.94, 0.44, "82 / 82 tests  ·  deterministic pipeline  ·  CPU only", fill=RGBColor(0x1B, 0x47, 0x73), color=WHITE, size=9.4)


# --------------------------------------------------------------------------- #
# Export and main
# --------------------------------------------------------------------------- #
def export_pdf() -> None:
    """Export OUT_PPTX to OUT_PDF with PowerPoint COM automation."""
    if OUT_PDF.exists():
        OUT_PDF.unlink()
    pptx = str(OUT_PPTX).replace("'", "''")
    pdf = str(OUT_PDF).replace("'", "''")
    ps = "\n".join([
        "$ErrorActionPreference = 'Stop'",
        "$pp = New-Object -ComObject PowerPoint.Application",
        "try {",
        f"  $pres = $pp.Presentations.Open('{pptx}', $true, $false, $false)",
        f"  $pres.SaveAs('{pdf}', 32)",
        "  $pres.Close()",
        "} finally {",
        "  try { $pp.Quit() } catch {}",
        "}",
    ])
    proc = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True, timeout=300)
    if proc.returncode != 0 or not OUT_PDF.exists():
        raise RuntimeError(
            f"PowerPoint PDF export failed (rc={proc.returncode}): {(proc.stderr or proc.stdout).strip()[:800]}"
        )
    print(f"Exported {OUT_PDF} ({OUT_PDF.stat().st_size / 1e6:.1f} MB)")


def build(*, no_pdf: bool = False, keep_temp: bool = False) -> Path:
    d = load_data()
    tmp = Path(tempfile.mkdtemp(prefix="lp_deck_"))
    try:
        cover = make_cover_strip(tmp)
        tiles = make_gdusm_tiles(tmp)
        prs = Presentation()
        prs.slide_width = Inches(SLIDE_W)
        prs.slide_height = Inches(SLIDE_H)

        slide_title(prs, d, cover)          # 1
        slide_agenda(prs, d)                # 2
        slide_problem(prs, d)               # 3
        slide_audit(prs, d)                 # 4
        slide_subset(prs, d)                # 5
        slide_grayscale(prs, d)             # 6
        slide_pipeline(prs, d)              # 7
        slide_methods(prs, d)               # 8
        slide_proposed(prs, d, tiles)       # 9
        slide_tuning(prs, d)                # 10
        slide_metrics(prs, d)               # 11
        slide_results_overall(prs, d)       # 12
        slide_results_stratum(prs, d)       # 13
        slide_paired(prs, d)                # 14
        slide_winners(prs, d)               # 15
        slide_examples_success(prs, d)      # 16
        slide_examples_failure(prs, d)      # 17
        slide_ssim_maps(prs, d)             # 18
        slide_ocr_results(prs, d)           # 19
        slide_ocr_showcase(prs, d)          # 20
        slide_task3(prs, d)                 # 21
        slide_limitations(prs, d)           # 22
        slide_conclusion(prs, d)            # 23
        slide_reproducibility(prs, d)       # 24
        slide_references(prs, d)            # 25

        total = add_footers(prs, skip={1})
        cp = prs.core_properties
        cp.title = "Grayscale License Plate Image Enhancement for Improved Character Recognition"
        cp.subject = "Image Processing Course Project — Performance Task (LPBlur, 600 pairs, 10 methods)"
        cp.author = "Image Processing Course Project Group"
        cp.keywords = "LPBlur; license plate; grayscale enhancement; CLAHE; Wiener; SSIM; PSNR; OCR; GD-USM"
        cp.comments = "Editable 16:9 deck. Numbers and figures are generated from the frozen project outputs by scripts/build_presentation.py."

        DOCS.mkdir(parents=True, exist_ok=True)
        prs.save(OUT_PPTX)
        print(f"Saved {OUT_PPTX} ({total} slides, {OUT_PPTX.stat().st_size / 1e6:.1f} MB)")
    finally:
        if keep_temp:
            print(f"Kept temporary assets in {tmp}")
        else:
            shutil.rmtree(tmp, ignore_errors=True)

    if not no_pdf:
        export_pdf()
    return OUT_PPTX


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-pdf", action="store_true", help="build the PPTX only (skip the PowerPoint PDF export)")
    ap.add_argument("--keep-temp", action="store_true", help="keep the generated cover strip and GD-USM tiles")
    args = ap.parse_args(argv)
    build(no_pdf=args.no_pdf, keep_temp=args.keep_temp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


#!/usr/bin/env python3
"""
Build Fig 1 (HAGF Unified Architecture & Capabilities) as a 100% native, editable
Microsoft PowerPoint (.pptx) figure in authentic Nature Methods / Nature Communications /
Information Fusion researcher-drawn style (inspired directly by the user's reference
template slide_02.png):
  - Pure white canvas (no SaaS dashboard wrappers, no web-UI cards, no speedometers)
  - Soft muted Morandi academic pastel palette (Apricot, Dusty Rose, Sage, Periwinkle, Wisteria)
  - Native PowerPoint hand-drawn molecular sketches (cfDNA fragments, 4-mer duplex,
    chromosome CNV ideogram, CpG lollipop track) + width-proportional checkered matrices (1x -> 80x)
  - Classic PowerPoint trapezoid encoders/completer + slender vertical embedding vectors
  - True PowerPoint subscript/superscript typography (zero raw underscores or broken combining marks)
  - Thin straight/orthogonal academic connectors + circled math operators
  - Open white bottom row (i-iv) mirroring Nature Methods Panel c style

Outputs an editable .pptx file that Microsoft PowerPoint exports natively to vector PDF & PNG.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

# ── Authentic Nature/Morandi Academic Palette (harmonized with user's slide_02.png) ──
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
ZONE_BG = RGBColor(0xF7, 0xF8, 0xFA)
ZONE_BD = RGBColor(0xC9, 0xD1, 0xDA)
HAIRLINE = RGBColor(0xD8, 0xDE, 0xE6)

INK_DARK = RGBColor(0x1F, 0x29, 0x37)
INK_MID = RGBColor(0x4B, 0x55, 0x63)
INK_LIGHT = RGBColor(0x6B, 0x72, 0x80)
LINE_GRAY = RGBColor(0x5A, 0x65, 0x72)
LINE_SOFT = RGBColor(0x94, 0xA3, 0xB8)

# (LightFill, MidFill, Border, DarkInk)
APRICOT = (RGBColor(0xFA, 0xED, 0xDC), RGBColor(0xF0, 0xCE, 0xA2), RGBColor(0xC0, 0x82, 0x42), RGBColor(0x7C, 0x49, 0x16))
ROSE    = (RGBColor(0xFA, 0xE6, 0xE7), RGBColor(0xEB, 0xB8, 0xBC), RGBColor(0xBE, 0x68, 0x6F), RGBColor(0x7E, 0x2F, 0x36))
SAGE    = (RGBColor(0xE8, 0xF3, 0xEA), RGBColor(0xBF, 0xDF, 0xC4), RGBColor(0x62, 0x99, 0x6C), RGBColor(0x2D, 0x5A, 0x36))
PERI    = (RGBColor(0xE8, 0xEF, 0xFA), RGBColor(0xBE, 0xD0, 0xEC), RGBColor(0x63, 0x83, 0xB8), RGBColor(0x2B, 0x47, 0x78))
WIST    = (RGBColor(0xEF, 0xEA, 0xF7), RGBColor(0xD1, 0xC4, 0xE6), RGBColor(0x82, 0x6B, 0xAC), RGBColor(0x49, 0x35, 0x70))
ICE     = (RGBColor(0xEA, 0xF2, 0xFA), RGBColor(0xC5, 0xDC, 0xF2), RGBColor(0x5C, 0x88, 0xB8), RGBColor(0x24, 0x4A, 0x73))
SLATE   = (RGBColor(0xF1, 0xF4, 0xF8), RGBColor(0xD5, 0xDC, 0xE5), RGBColor(0x88, 0x96, 0xA6), RGBColor(0x3E, 0x4B, 0x5B))
CRIMSON = RGBColor(0xB8, 0x3A, 0x46)

FONT_NAME = "Arial"


def set_no_shadow(shape) -> None:
    spPr = shape._element.spPr
    effectLst = spPr.find(qn("a:effectLst"))
    if effectLst is None:
        effectLst = OxmlElement("a:effectLst")
        spPr.append(effectLst)


def set_arrow_end(connector, end_type: str = "triangle", size: str = "med") -> None:
    ln = connector.line._get_or_add_ln()
    tail = OxmlElement("a:tailEnd")
    tail.set("type", end_type)
    tail.set("w", size)
    tail.set("len", size)
    ln.append(tail)


def add_line(
    slide, x1: float, y1: float, x2: float, y2: float,
    color: RGBColor = LINE_GRAY, width_pt: float = 1.0,
    dash: MSO_LINE_DASH_STYLE | None = None, arrow: bool = False,
    arrow_size: str = "sm",
):
    conn = slide.shapes.add_connector(
        MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2)
    )
    conn.line.color.rgb = color
    conn.line.width = Pt(width_pt)
    if dash is not None:
        conn.line.dash_style = dash
    if arrow:
        set_arrow_end(conn, "triangle", arrow_size)
    set_no_shadow(conn)
    return conn


def add_poly_arrow(
    slide, pts: list[tuple[float, float]],
    color: RGBColor = LINE_GRAY, width_pt: float = 1.0,
    dash: MSO_LINE_DASH_STYLE | None = None, arrow_last: bool = True,
    arrow_size: str = "sm",
):
    for i in range(len(pts) - 1):
        is_last = (i == len(pts) - 2)
        add_line(
            slide, pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1],
            color=color, width_pt=width_pt, dash=dash,
            arrow=(arrow_last and is_last), arrow_size=arrow_size,
        )


def set_rich_runs(
    tf,
    paragraphs: list[list[tuple[str, dict]]],
    font_pt: float = 8.5,
    bold: bool = False,
    italic: bool = False,
    color: RGBColor = INK_DARK,
    align=PP_ALIGN.CENTER,
    valign=MSO_ANCHOR.MIDDLE,
    pad_lr: float = 0.02,
    pad_tb: float = 0.01,
) -> None:
    """Populate a text_frame with native PowerPoint rich runs (true sub/sup, mixed styles)."""
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(pad_lr)
    tf.margin_right = Inches(pad_lr)
    tf.margin_top = Inches(pad_tb)
    tf.margin_bottom = Inches(pad_tb)
    for pi, runs in enumerate(paragraphs):
        p = tf.paragraphs[0] if pi == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_before = Pt(0)
        p.space_after = Pt(0)
        for txt, st in runs:
            r = p.add_run()
            r.text = txt
            r.font.name = FONT_NAME
            r.font.size = Pt(st.get("pt", font_pt))
            r.font.bold = st.get("b", bold)
            r.font.italic = st.get("i", italic)
            r.font.color.rgb = st.get("c", color)
            if st.get("sub"):
                r._r.get_or_add_rPr().set("baseline", "-25000")
            elif st.get("sup"):
                r._r.get_or_add_rPr().set("baseline", "32000")


def add_rich_text(
    slide, x: float, y: float, w: float, h: float,
    paragraphs: list[list[tuple[str, dict]]],
    font_pt: float = 8.5, bold: bool = False, italic: bool = False,
    color: RGBColor = INK_DARK, align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP,
    rot: float = 0.0,
):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if rot != 0.0:
        tb.rotation = rot
    set_rich_runs(
        tb.text_frame, paragraphs, font_pt=font_pt, bold=bold, italic=italic,
        color=color, align=align, valign=valign, pad_lr=0.0, pad_tb=0.0,
    )
    return tb


def add_box(
    slide, x: float, y: float, w: float, h: float,
    shape_type=MSO_SHAPE.RECTANGLE,
    fill: RGBColor | None = WHITE,
    border: RGBColor | None = LINE_GRAY,
    border_pt: float = 0.9,
    dash: MSO_LINE_DASH_STYLE | None = None,
    text: str = "",
    rich: list[list[tuple[str, dict]]] | None = None,
    font_pt: float = 9.0, bold: bool = False,
    italic: bool = False, text_color: RGBColor = INK_DARK,
    align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
    rot: float = 0.0, radius: float | None = None,
):
    shp = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    if radius is not None and shape_type == MSO_SHAPE.ROUNDED_RECTANGLE:
        shp.adjustments[0] = radius
    if fill is None:
        shp.fill.background()
    else:
        shp.fill.solid()
        shp.fill.fore_color.rgb = fill
    if border is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = border
        shp.line.width = Pt(border_pt)
        if dash is not None:
            shp.line.dash_style = dash
    if rot != 0.0:
        shp.rotation = rot
    set_no_shadow(shp)

    if rich is not None:
        set_rich_runs(
            shp.text_frame, rich, font_pt=font_pt, bold=bold, italic=italic,
            color=text_color, align=align, valign=valign, pad_lr=0.03, pad_tb=0.01,
        )
    elif text:
        paras = [[(ln, {})] for ln in text.split("\n")]
        set_rich_runs(
            shp.text_frame, paras, font_pt=font_pt, bold=bold, italic=italic,
            color=text_color, align=align, valign=valign, pad_lr=0.03, pad_tb=0.01,
        )
    return shp


def add_text(
    slide, x: float, y: float, w: float, h: float, text: str,
    font_pt: float = 9.5, bold: bool = False, italic: bool = False,
    color: RGBColor = INK_DARK, align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP,
    rot: float = 0.0,
):
    paras = [[(ln, {})] for ln in text.split("\n")]
    return add_rich_text(
        slide, x, y, w, h, paras, font_pt=font_pt, bold=bold, italic=italic,
        color=color, align=align, valign=valign, rot=rot,
    )


def add_matrix(
    slide, x: float, y: float, nrows: int, ncols: int, cell_w: float, cell_h: float,
    pal: tuple[RGBColor, RGBColor, RGBColor, RGBColor], seed_off: int = 0,
):
    """Draw a classic Nature/PowerPoint checkered omics feature matrix."""
    for r in range(nrows):
        for c in range(ncols):
            v = (r * 5 + c * 3 + seed_off) % 5
            if v in (0, 3):
                fc = pal[1]
            elif v == 1:
                fc = pal[0]
            else:
                fc = WHITE
            add_box(
                slide, x + c * cell_w, y + r * cell_h, cell_w, cell_h,
                shape_type=MSO_SHAPE.RECTANGLE,
                fill=fc, border=pal[2], border_pt=0.55,
            )


def add_trapezoid(
    slide, x: float, y: float, w: float, h: float,
    pal: tuple[RGBColor, RGBColor, RGBColor, RGBColor],
    rich: list[list[tuple[str, dict]]], font_pt: float = 9.5, flip: bool = False,
):
    """Draw a classic horizontal encoder trapezoid narrowing left->right with horizontal rich text."""
    inset = h * 0.22
    if not flip:
        pts = [(x, y), (x + w, y + inset), (x + w, y + h - inset), (x, y + h)]
    else:
        pts = [(x, y + inset), (x + w, y), (x + w, y + h), (x, y + h - inset)]
    fb = slide.shapes.build_freeform(Inches(pts[0][0]), Inches(pts[0][1]))
    fb.add_line_segments([(Inches(px), Inches(py)) for px, py in pts[1:]], close=True)
    shp = fb.convert_to_shape()
    shp.fill.solid()
    shp.fill.fore_color.rgb = pal[0]
    shp.line.color.rgb = pal[2]
    shp.line.width = Pt(1.1)
    set_no_shadow(shp)
    if rich:
        add_rich_text(
            slide, x, y, w, h, rich,
            font_pt=font_pt, bold=True, italic=True, color=pal[3],
            align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
        )
    return shp


def add_vector_bar(
    slide, x: float, y: float, w: float, h: float, n_seg: int,
    pal: tuple[RGBColor, RGBColor, RGBColor, RGBColor], dashed: bool = False,
):
    """Classic vertical latent / posterior vector bar (like q(z^m) in slide_02.png)."""
    sh = h / n_seg
    for i in range(n_seg):
        fc = WHITE if dashed else (pal[1] if i % 2 == 0 else pal[0])
        add_box(
            slide, x, y + i * sh, w, sh,
            fill=fc, border=CRIMSON if dashed else pal[2],
            border_pt=0.75 if dashed else 0.65,
            dash=MSO_LINE_DASH_STYLE.DASH if dashed else None,
        )


# ── Native PowerPoint Hand-Drawn Biological Sketches (Replacing Generic Text Pills!) ──

def draw_bio_fragments(slide, x: float, y: float, w: float) -> None:
    """Row 1: Minimal nucleosome core + short (<150 bp) & mononucleosomal (167 bp) cfDNA fragments."""
    # Tiny nucleosome core oval on the left
    add_box(slide, x + 0.04, y + 0.06, 0.24, 0.22, shape_type=MSO_SHAPE.OVAL,
            fill=APRICOT[1], border=APRICOT[2], border_pt=0.85)
    add_box(slide, x + 0.09, y + 0.11, 0.14, 0.12, shape_type=MSO_SHAPE.OVAL,
            fill=APRICOT[0], border=APRICOT[2], border_pt=0.6)
    # 3 staggered cfDNA fragment bars (short tumor <150 bp + normal 167 bp)
    bars = [
        (x + 0.36, y + 0.04, 0.44, APRICOT[2], True),
        (x + 0.88, y + 0.04, 0.36, APRICOT[1], False),
        (x + 0.36, y + 0.14, 0.78, APRICOT[2], False),
        (x + 0.44, y + 0.24, 0.56, APRICOT[1], False),
    ]
    for bx, by, bw, bcol, is_short in bars:
        add_box(slide, bx, by, bw, 0.055, shape_type=MSO_SHAPE.ROUNDED_RECTANGLE,
                fill=bcol, border=APRICOT[3] if is_short else APRICOT[2], border_pt=0.55, radius=0.4)
    add_text(slide, x, y + 0.33, w, 0.15, "cfDNA <150 & 167 bp", font_pt=7.1, italic=True, color=APRICOT[3], align=PP_ALIGN.CENTER)


def draw_bio_motifs(slide, x: float, y: float, w: float) -> None:
    """Row 2: Minimal DNA duplex with 4-mer end-motif nucleotide ticks (C-C-C-A)."""
    x0, x1 = x + 0.08, x + w - 0.10
    y1, y2 = y + 0.08, y + 0.24
    # Two parallel backbone strands
    add_line(slide, x0, y1, x1, y1, color=ROSE[2], width_pt=1.2)
    add_line(slide, x0, y2, x1, y2, color=ROSE[2], width_pt=1.2)
    # 4-mer highlight ticks on the left end + muted interior rungs
    tick_cols = [CRIMSON, CRIMSON, CRIMSON, APRICOT[2], ROSE[1], ROSE[1], ROSE[1], ROSE[1]]
    n_ticks = len(tick_cols)
    step = (x1 - x0 - 0.12) / (n_ticks - 1)
    for ti, tcol in enumerate(tick_cols):
        tx = x0 + 0.06 + ti * step
        add_line(slide, tx, y1 + 0.01, tx, y2 - 0.01, color=tcol, width_pt=1.6 if ti < 4 else 0.85)
    # Tiny motif bracket label
    add_text(slide, x + 0.06, y - 0.03, 0.54, 0.12, "C C C A", font_pt=6.4, bold=True, color=CRIMSON, align=PP_ALIGN.LEFT)
    add_text(slide, x, y + 0.31, w, 0.15, "4-mer / Transcript", font_pt=7.1, italic=True, color=ROSE[3], align=PP_ALIGN.CENTER)


def draw_bio_cnv(slide, x: float, y: float, w: float) -> None:
    """Row 3: Minimal chromosome ideogram (p/q arms + centromere) + CNV gain/loss profile."""
    # p-arm and q-arm rounded capsules meeting at centromere
    cy = y + 0.10
    add_box(slide, x + 0.06, cy, 0.36, 0.13, shape_type=MSO_SHAPE.ROUNDED_RECTANGLE,
            fill=SAGE[0], border=SAGE[2], border_pt=0.85, radius=0.45)
    add_box(slide, x + 0.43, cy, 0.56, 0.13, shape_type=MSO_SHAPE.ROUNDED_RECTANGLE,
            fill=SAGE[0], border=SAGE[2], border_pt=0.85, radius=0.45)
    # Centromere pin
    add_box(slide, x + 0.39, cy + 0.02, 0.07, 0.09, shape_type=MSO_SHAPE.OVAL,
            fill=SAGE[2], border=SAGE[3], border_pt=0.5)
    # Gain block (+chr8) on p-arm & loss block (-chr17) on q-arm
    add_box(slide, x + 0.15, cy - 0.06, 0.16, 0.055, fill=SAGE[2], border=None)
    add_box(slide, x + 0.62, cy + 0.135, 0.20, 0.055, fill=ROSE[2], border=None)
    add_text(slide, x, y + 0.32, w, 0.15, "chr8+ / chr17−", font_pt=7.1, italic=True, color=SAGE[3], align=PP_ALIGN.CENTER)


def draw_bio_methylation(slide, x: float, y: float, w: float) -> None:
    """Row 4: Classic CpG methylation lollipop track (filled methylated vs open unmethylated)."""
    y_dna = y + 0.24
    add_line(slide, x + 0.04, y_dna, x + w - 0.04, y_dna, color=PERI[2], width_pt=1.2)
    states = [True, True, False, True, False]
    xs = [x + 0.12 + i * ((w - 0.24) / 4.0) for i in range(5)]
    for lx, meth in zip(xs, states):
        add_line(slide, lx, y_dna, lx, y_dna - 0.13, color=PERI[2], width_pt=0.85)
        add_box(slide, lx - 0.04, y_dna - 0.20, 0.08, 0.08, shape_type=MSO_SHAPE.OVAL,
                fill=PERI[2] if meth else WHITE, border=PERI[3] if meth else PERI[2], border_pt=0.8)
    add_text(slide, x, y + 0.31, w, 0.15, "CpG DMRs", font_pt=7.1, italic=True, color=PERI[3], align=PP_ALIGN.CENTER)


def build_fig1_pptx(out_path: Path) -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(6.75)
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # Blank layout

    # Pure crisp white background (authentic journal figure)
    bg = slide.background
    bg.fill.solid()
    bg.fill.fore_color.rgb = WHITE

    # =========================================================================
    # PANEL A: Unified Architecture of ASBF (y = 0.06" .. 4.38")
    # =========================================================================
    add_text(slide, 0.14, 0.05, 0.25, 0.28, "a", font_pt=14, bold=True, color=INK_DARK)
    add_text(slide, 0.36, 0.07, 7.60, 0.26, "Unified architecture of ASBF (Asynchronous Spectral-Width Bayes-LLR Fusion)",
             font_pt=11.5, bold=True, color=INK_DARK)

    # Subtle column headers (clean text only — NO noisy colored pills!)
    add_text(slide, 0.16, 0.35, 2.30, 0.22, "Asymmetric Inputs (1×–80×)", font_pt=9.4, bold=True, color=INK_DARK, align=PP_ALIGN.CENTER)
    add_text(slide, 2.55, 0.35, 2.65, 0.22, "Width-Equalized Encoders (Prop. 1)", font_pt=9.4, bold=True, color=INK_DARK, align=PP_ALIGN.CENTER)
    add_text(slide, 5.45, 0.35, 5.20, 0.22, "Evidential-LLR & Conflict-Gated Synergy Fusion (Props. 2–3)", font_pt=9.4, bold=True, color=INK_DARK, align=PP_ALIGN.CENTER)
    add_text(slide, 10.85, 0.35, 2.34, 0.22, "Calibrated Outputs", font_pt=9.4, bold=True, color=INK_DARK, align=PP_ALIGN.CENTER)

    # Subtle translucent gray grouping frame ONLY for the nested OOF block and the Fusion Core (like slide_02.png!)
    add_box(slide, 3.66, 0.61, 1.54, 3.66, shape_type=MSO_SHAPE.ROUNDED_RECTANGLE,
            fill=ZONE_BG, border=ZONE_BD, border_pt=0.9, dash=MSO_LINE_DASH_STYLE.DASH, radius=0.05)
    add_text(slide, 3.68, 0.63, 1.50, 0.19, "Async 5-Fold OOF", font_pt=8.2, bold=True, color=INK_MID, align=PP_ALIGN.CENTER)

    add_box(slide, 5.42, 0.61, 5.24, 3.66, shape_type=MSO_SHAPE.ROUNDED_RECTANGLE,
            fill=ZONE_BG, border=ZONE_BD, border_pt=1.0, radius=0.04)

    # ── 4 Parallel Modality Rows (Bio Sketches + Width Matrices -> Encoders -> OOF -> Vectors) ──
    modalities = [
        ("Frag. / miRNA", "1× (66–200)",       3, APRICOT, "1", False, 0.88),
        ("Motifs / mRNA", "4–50×",             5, ROSE,    "2", True,  1.74),
        ("CNV / CNA",     "40–63×",            7, SAGE,    "3", False, 2.60),
        ("Methylation",   "80× (up to 19.5k)", 9, PERI,    "4", False, 3.46),
    ]
    cw, ch = 0.125, 0.125

    for idx, (mname, ratio_lbl, ncols, pal, midx, is_miss, y_top) in enumerate(modalities):
        y_mid = y_top + 0.26

        # Modality name & width ratio cleanly above matrix
        add_text(slide, 0.18, y_top - 0.17, 1.25, 0.18, mname, font_pt=8.7, bold=True, color=pal[3])
        add_text(slide, 1.38, y_top - 0.16, 1.04, 0.17, ratio_lbl, font_pt=7.7, color=INK_MID, align=PP_ALIGN.RIGHT)

        # Width-proportional checkered feature matrix (right-aligned at x=2.34 so 1x -> 80x pops visually!)
        mw = ncols * cw
        mx = 2.34 - mw
        add_matrix(slide, mx, y_top + 0.06, 3, ncols, cw, ch, pal, seed_off=idx * 2)

        # Authentic hand-drawn PowerPoint biological sketch to the left of each matrix!
        sketch_w = mx - 0.28
        if idx == 0:
            draw_bio_fragments(slide, 0.20, y_top + 0.04, min(sketch_w, 1.56))
        elif idx == 1:
            draw_bio_motifs(slide, 0.20, y_top + 0.04, min(sketch_w, 1.34))
        elif idx == 2:
            draw_bio_cnv(slide, 0.20, y_top + 0.04, min(sketch_w, 1.08))
        else:
            draw_bio_methylation(slide, 0.20, y_top + 0.04, min(sketch_w, 0.88))

        # Arrow Matrix -> Encoder Trapezoid
        add_line(slide, 2.36, y_mid, 2.66, y_mid, color=LINE_GRAY, width_pt=1.0, arrow=True)

        # Classic PowerPoint Trapezoid Encoder with true subscript E_1..E_4
        add_trapezoid(slide, 2.68, y_top + 0.02, 0.68, 0.48, pal,
                      [[("E", {"b": True, "i": True}), (midx, {"b": True, "i": False, "sub": True, "pt": 7.5})]],
                      font_pt=10.2)

        # Arrow Encoder -> OOF Calibration Box
        add_line(slide, 3.38, y_mid, 3.74, y_mid, color=LINE_GRAY, width_pt=1.0, arrow=True)

        # Two crisp stacked OOF Calibration chips (MAP Temp. T_m + Reliab. r_m)
        add_box(slide, 3.76, y_top + 0.04, 0.88, 0.21, shape_type=MSO_SHAPE.RECTANGLE,
                fill=WHITE, border=pal[2], border_pt=0.75,
                rich=[[("MAP Temp. ", {}), ("T", {"i": True}), (midx, {"sub": True, "pt": 6.2})]],
                font_pt=7.4, text_color=INK_DARK)
        add_box(slide, 3.76, y_top + 0.27, 0.88, 0.21, shape_type=MSO_SHAPE.RECTANGLE,
                fill=pal[0], border=pal[2], border_pt=0.75,
                rich=[[("Reliab. ", {"b": True}), ("r", {"b": True, "i": True}), (midx, {"b": True, "sub": True, "pt": 6.2})]],
                font_pt=7.4, text_color=pal[3])

        # Arrow OOF -> Slender Vertical Vector Bar (e_m, p_m)
        add_line(slide, 4.66, y_mid, 4.86, y_mid, color=CRIMSON if is_miss else LINE_GRAY,
                 width_pt=0.95, dash=MSO_LINE_DASH_STYLE.DASH if is_miss else None, arrow=True)
        add_vector_bar(slide, 4.88, y_top + 0.03, 0.16, 0.46, 5, pal, dashed=is_miss)
        if is_miss:
            add_text(slide, 4.74, y_top + 0.51, 0.46, 0.16, "missing", font_pt=6.8, bold=True, italic=True, color=CRIMSON, align=PP_ALIGN.CENTER)
        else:
            add_rich_text(slide, 4.72, y_top + 0.51, 0.50, 0.16,
                          [[("e", {"i": True}), (midx, {"sub": True, "pt": 6.0}), (", ", {}),
                            ("p", {"i": True}), (midx, {"sub": True, "pt": 6.0})]],
                          font_pt=7.3, color=INK_MID, align=PP_ALIGN.CENTER)

        # Connect vector bar into Fusion Core
        add_line(slide, 5.06, y_mid, 5.42, y_mid, color=CRIMSON if is_miss else LINE_GRAY,
                 width_pt=1.0, dash=MSO_LINE_DASH_STYLE.DASH if is_miss else None, arrow=True)

    # Compact encoder design caption neatly under Encoders (y = 4.01")
    add_rich_text(slide, 2.42, 4.00, 1.24, 0.34,
                  [[("Dual-Geom. GLU + μP", {})],
                   [("Spectral Eff. Width ", {}), ("R", {"i": True}), ("m", {"i": True, "sub": True, "pt": 6.0})]],
                  font_pt=7.3, color=INK_MID, align=PP_ALIGN.CENTER)
    add_text(slide, 3.68, 4.08, 1.50, 0.18, "20 sub-models / pass", font_pt=7.4, italic=True, color=INK_MID, align=PP_ALIGN.CENTER)

    # =========================================================================
    # INSIDE FUSION CORE (x = 5.42 .. 10.66, y = 0.61 .. 4.27)
    # 3 Clean Academic Horizontal Tracks (Zero Heavy SaaS Cards!)
    # =========================================================================

    # ── Track 1 (Top): Privileged Cross-Modal Completer (Prop. 3b) ──
    add_text(slide, 5.56, 0.67, 3.80, 0.20, "Privileged Cross-Modal Completer (Prop. 3b)", font_pt=8.8, bold=True, color=APRICOT[3])
    for ti, (tnum, tpal, tmiss) in enumerate([("1", APRICOT, False), ("2", ROSE, True), ("3", SAGE, False), ("4", PERI, False)]):
        ty = 0.91 + ti * 0.165
        truns = [("e", {"i": True, "b": tmiss}), (tnum, {"sub": True, "b": tmiss, "pt": 6.0})]
        if tmiss:
            truns.append(("?", {"b": True}))
        add_box(slide, 5.58, ty, 0.36, 0.145, fill=WHITE if tmiss else tpal[0], border=CRIMSON if tmiss else tpal[2],
                border_pt=0.75, dash=MSO_LINE_DASH_STYLE.DASH if tmiss else None,
                rich=[truns], font_pt=7.2, text_color=CRIMSON if tmiss else tpal[3])
        add_line(slide, 5.95, ty + 0.072, 6.26, 1.22, color=CRIMSON if tmiss else LINE_SOFT,
                 width_pt=0.8, dash=MSO_LINE_DASH_STYLE.DASH if tmiss else None)

    add_trapezoid(slide, 6.28, 0.95, 0.78, 0.54, APRICOT, [[("Comp.", {"b": True, "i": True})]], font_pt=9.0, flip=False)
    add_line(slide, 7.08, 1.22, 7.36, 1.22, color=LINE_GRAY, width_pt=1.0, arrow=True)

    # Predicted missing vector + variance (shortened bar slightly so label sits in pure whitespace!)
    add_vector_bar(slide, 7.38, 0.99, 0.16, 0.42, 5, ROSE, dashed=True)
    add_rich_text(slide, 7.14, 1.46, 0.68, 0.18,
                  [[("LLR", {"b": True, "i": True}), ("2", {"b": True, "sub": True, "pt": 6.2}), ("*", {"b": True, "sup": True, "pt": 6.8}),
                    (", ", {}), ("σ", {"b": True, "i": True}), ("2", {"b": True, "sub": True, "pt": 6.2}), ("2", {"b": True, "sup": True, "pt": 6.2})]],
                  font_pt=7.3, color=ROSE[3], align=PP_ALIGN.CENTER)

    add_line(slide, 7.56, 1.22, 7.86, 1.22, color=LINE_GRAY, width_pt=1.0, arrow=True)
    add_box(slide, 7.88, 0.95, 1.48, 0.54, shape_type=MSO_SHAPE.ROUNDED_RECTANGLE,
            fill=WHITE, border=APRICOT[2], border_pt=0.9, radius=0.14,
            rich=[
                [("Inverse-Var. Discount", {"b": True})],
                [("(1 + ", {"b": True}), ("β σ", {"b": True, "i": True}), ("2", {"b": True, "sub": True, "pt": 6.5}),
                 ("2", {"b": True, "sup": True, "pt": 6.5}), (")", {"b": True}), ("−1", {"b": True, "sup": True, "pt": 6.5})],
            ],
            font_pt=8.0, text_color=APRICOT[3])
    add_text(slide, 9.44, 0.96, 1.15, 0.50, "Drop-1 & Drop-2\nsym. temp. calib.\n(0 complete shift)",
             font_pt=7.3, italic=True, color=INK_MID, align=PP_ALIGN.LEFT)

    # Subtle horizontal separator inside Fusion Core
    add_line(slide, 5.56, 1.70, 10.52, 1.70, color=HAIRLINE, width_pt=0.75, dash=MSO_LINE_DASH_STYLE.DASH)

    # ── Track 2 (Middle): 3-Way JS Uncertainty + Prior-Subtracted Bayes-LLR ──
    add_text(slide, 5.56, 1.76, 2.35, 0.20, "3-Way JS Uncertainty (Prop. 3a)", font_pt=8.8, bold=True, color=INK_DARK)
    add_box(slide, 5.58, 2.00, 2.18, 0.30, shape_type=MSO_SHAPE.ROUNDED_RECTANGLE,
            fill=WHITE, border=LINE_SOFT, border_pt=0.85, radius=0.15,
            rich=[[("H", {"b": True, "i": True}), ("(", {"b": True}), ("p", {"b": True, "i": True}), ("S", {"b": True, "sub": True, "pt": 6.2}),
                   (") / ln ", {"b": True}), ("C", {"b": True, "i": True}), (" ≡ ", {"b": True}),
                   ("H", {"b": True, "i": True, "c": SLATE[3]}), ("alea", {"b": True, "sub": True, "pt": 6.0, "c": SLATE[3]}),
                   (" + ", {"b": True}),
                   ("u", {"b": True, "i": True, "c": SAGE[3]}), ("epi", {"b": True, "sub": True, "pt": 6.0, "c": SAGE[3]}),
                   (" + ", {"b": True}),
                   ("C", {"b": True, "i": True, "c": ROSE[3]}), ("JS", {"b": True, "sub": True, "pt": 6.0, "c": ROSE[3]})]],
            font_pt=7.7, text_color=INK_DARK)

    # 3 crisp inline component chips with native subscripts
    chips = [
        ([("H", {"b": True, "i": True}), ("alea", {"b": True, "sub": True, "pt": 6.5})], SLATE),
        ([("u", {"b": True, "i": True}), ("epi",  {"b": True, "sub": True, "pt": 6.5})], SAGE),
        ([("C", {"b": True, "i": True}), ("JS",   {"b": True, "sub": True, "pt": 6.5})], ROSE),
    ]
    for ci, (cruns, cpal) in enumerate(chips):
        cx = 5.58 + ci * 0.74
        add_box(slide, cx, 2.38, 0.68, 0.28, shape_type=MSO_SHAPE.ROUNDED_RECTANGLE,
                fill=cpal[0], border=cpal[2], border_pt=0.85, radius=0.22,
                rich=[cruns], font_pt=8.4, text_color=cpal[3])

    # Arrow JS -> Bayes-LLR
    add_line(slide, 7.78, 2.34, 8.08, 2.34, color=LINE_GRAY, width_pt=1.0, arrow=True)

    # Prior-Subtracted Bayes-LLR Accumulation Block
    add_text(slide, 8.10, 1.76, 2.45, 0.20, "Prior-Subtracted Bayes-LLR (Prop. 2)", font_pt=8.8, bold=True, color=SAGE[3])
    add_box(slide, 8.10, 2.00, 2.14, 0.72, shape_type=MSO_SHAPE.ROUNDED_RECTANGLE,
            fill=SAGE[0], border=SAGE[2], border_pt=1.0, radius=0.10,
            rich=[
                [("log ", {"b": True}), ("π", {"b": True, "i": True}), (" + Σ ", {"b": True}),
                 ("g", {"b": True, "i": True}), ("m", {"b": True, "i": True, "sub": True, "pt": 6.5}),
                 (" · (log ", {"b": True}), ("p", {"b": True, "i": True}), ("m", {"b": True, "i": True, "sub": True, "pt": 6.5}),
                 (" − log ", {"b": True}), ("π", {"b": True, "i": True}), (")", {"b": True})],
                [("Kish √", {"pt": 7.4}), ("M", {"i": True, "pt": 7.4}), ("eff", {"sub": True, "pt": 5.8}),
                 (" + diag. class residual · 0 drift", {"pt": 7.4})],
            ],
            font_pt=8.1, text_color=SAGE[3])

    # Inject imputed LLR from Track 1 straight down into Bayes-LLR
    add_poly_arrow(slide, [(8.62, 1.49), (8.62, 1.98)], color=APRICOT[2], width_pt=1.1, dash=MSO_LINE_DASH_STYLE.DASH, arrow_last=True)

    # Subtle horizontal separator inside Fusion Core
    add_line(slide, 5.56, 2.93, 10.52, 2.93, color=HAIRLINE, width_pt=0.75, dash=MSO_LINE_DASH_STYLE.DASH)

    # ── Track 3 (Bottom): Conflict-Gated Pairwise Synergy MoE ──
    add_text(slide, 5.56, 2.98, 3.60, 0.20, "Conflict-Gated Pairwise Synergy MoE", font_pt=8.8, bold=True, color=WIST[3])

    # Crisp 4x4 upper-triangular pairwise bilinear matrix
    pmx, pmy, pcs = 5.62, 3.25, 0.18
    for r in range(4):
        for c in range(4):
            if c > r:
                fc = WIST[1] if (r + c) % 2 == 1 else SAGE[1]
            elif c == r:
                fc = SLATE[0]
            else:
                fc = WHITE
            add_box(slide, pmx + c * pcs, pmy + r * pcs, pcs, pcs, fill=fc, border=WIST[2], border_pt=0.6)
    add_rich_text(slide, 5.48, 4.00, 1.02, 0.18,
                  [[("Pairwise ", {"i": True}), ("v", {"i": True}), ("i", {"i": True, "sub": True, "pt": 6.0}),
                    (" ⊙ ", {}), ("v", {"i": True}), ("j", {"i": True, "sub": True, "pt": 6.0})]],
                  font_pt=7.4, color=WIST[3], align=PP_ALIGN.CENTER)

    # Arrow Matrix -> Top-2 Router Hexagon
    add_line(slide, 6.38, 3.61, 6.84, 3.61, color=WIST[2], width_pt=1.05, arrow=True)

    # Conflict arrow from C_JS (Track 2) straight down into Router!
    add_poly_arrow(slide, [(7.40, 2.66), (7.40, 3.29)], color=CRIMSON, width_pt=1.15, dash=MSO_LINE_DASH_STYLE.DASH, arrow_last=True)
    add_rich_text(slide, 7.45, 2.72, 0.76, 0.18,
                  [[("Conflict ", {"b": True, "i": True}), ("C", {"b": True, "i": True}), ("JS", {"b": True, "sub": True, "pt": 6.0})]],
                  font_pt=7.2, color=CRIMSON)

    add_box(slide, 6.86, 3.31, 1.08, 0.60, shape_type=MSO_SHAPE.HEXAGON,
            fill=WHITE, border=CRIMSON, border_pt=1.1,
            text="Router\nTop-2 Gate", font_pt=8.0, bold=True, text_color=CRIMSON)

    # 4 Expert Horizontal Bars (Shared + 2 Active + Idle)
    experts = [
        ("Shared Expert", SAGE, True),
        ("Expert 1 (Active)", ICE, True),
        ("Expert 2 (Active)", WIST, True),
        ("Experts 3–4 (Idle)", SLATE, False),
    ]
    for ei, (elbl, epal, act) in enumerate(experts):
        ey = 3.15 + ei * 0.24
        add_box(slide, 8.28, ey, 1.46, 0.20, shape_type=MSO_SHAPE.RECTANGLE,
                fill=epal[0] if act else WHITE, border=epal[2], border_pt=0.9 if act else 0.7,
                dash=None if act else MSO_LINE_DASH_STYLE.DASH,
                text=elbl, font_pt=7.6, bold=act, text_color=epal[3] if act else INK_LIGHT)
        add_line(slide, 7.95, 3.61, 8.26, ey + 0.10, color=epal[2] if act else LINE_SOFT,
                 width_pt=0.95 if act else 0.65, dash=None if act else MSO_LINE_DASH_STYLE.DASH)
        if act:
            add_line(slide, 9.75, ey + 0.10, 10.02, 3.61, color=epal[2], width_pt=0.9)

    add_rich_text(slide, 9.76, 3.87, 0.86, 0.30,
                  [[("(1 + ", {"b": True, "i": True}), ("γ C", {"b": True, "i": True}),
                    ("JS", {"b": True, "sub": True, "pt": 6.0}), (")", {"b": True, "i": True})],
                   [("boost", {"b": True, "i": True})]],
                  font_pt=7.2, color=WIST[3], align=PP_ALIGN.CENTER)

    # Summation Circle ⊕ merging Track 2 (Bayes-LLR) + Track 3 (Synergy MoE) -> Output
    add_box(slide, 10.28, 2.21, 0.30, 0.30, shape_type=MSO_SHAPE.OVAL,
            fill=WHITE, border=INK_DARK, border_pt=1.25, text="+", font_pt=12.5, bold=True, text_color=INK_DARK)
    add_line(slide, 10.24, 2.36, 10.28, 2.36, color=LINE_GRAY, width_pt=1.1)
    add_poly_arrow(slide, [(10.02, 3.61), (10.43, 3.61), (10.43, 2.52)], color=WIST[2], width_pt=1.1, arrow_last=True)
    add_line(slide, 10.60, 2.36, 10.92, 2.36, color=INK_DARK, width_pt=1.25, arrow=True)

    # =========================================================================
    # FAR RIGHT: Calibrated Outputs (x = 10.94 .. 13.18) — Clean Academic Vector Style!
    # =========================================================================
    add_box(slide, 10.94, 2.12, 0.84, 0.48, shape_type=MSO_SHAPE.ROUNDED_RECTANGLE,
            fill=ICE[0], border=ICE[2], border_pt=1.0, radius=0.14,
            rich=[[("MAP Calib.", {"b": True})], [("T", {"b": True, "i": True}), ("final", {"b": True, "sub": True, "pt": 6.4})]],
            font_pt=8.2, text_color=ICE[3])

    # Three clean diverging output branches
    add_poly_arrow(slide, [(11.78, 2.25), (11.98, 2.25), (11.98, 1.24), (12.14, 1.24)], color=ICE[2], width_pt=1.05, arrow_last=True)
    add_line(slide, 11.78, 2.36, 12.14, 2.36, color=ROSE[2], width_pt=1.05, arrow=True)
    add_poly_arrow(slide, [(11.78, 2.47), (11.98, 2.47), (11.98, 3.62), (12.14, 3.62)], color=SAGE[2], width_pt=1.05, arrow_last=True)

    # Output 1: Calibrated Posterior Vector p_final (clean academic mini-bars + rich title)
    add_text(slide, 12.14, 0.59, 1.06, 0.16, "1. Risk & TOO", font_pt=8.0, bold=True, color=ICE[3], align=PP_ALIGN.CENTER)
    add_box(slide, 12.16, 0.77, 1.02, 0.94, shape_type=MSO_SHAPE.ROUNDED_RECTANGLE,
            fill=WHITE, border=ICE[2], border_pt=0.95, radius=0.08)
    add_rich_text(slide, 12.20, 0.81, 0.94, 0.18,
                  [[("Calibrated ", {"b": True}), ("p", {"b": True, "i": True}), ("final", {"b": True, "sub": True, "pt": 6.0})]],
                  font_pt=7.5, color=ICE[3], align=PP_ALIGN.CENTER)
    for pi, (olbl, oval, frac, bcol) in enumerate([("Liver", "0.78", 0.34, ICE[2]), ("CRC", "0.11", 0.10, PERI[1]), ("Lung", "0.06", 0.06, SLATE[1])]):
        py = 1.04 + pi * 0.21
        add_text(slide, 12.21, py, 0.34, 0.16, olbl, font_pt=7.2, bold=(pi == 0), color=INK_DARK)
        add_box(slide, 12.54, py + 0.035, frac, 0.085, fill=bcol, border=None)
        add_text(slide, 12.88, py, 0.27, 0.16, oval, font_pt=7.0, bold=(pi == 0), color=ICE[3] if pi == 0 else INK_MID, align=PP_ALIGN.RIGHT)

    # Output 2: Selective Uncertainty Triage
    add_text(slide, 12.14, 1.81, 1.06, 0.16, "2. Error Triage", font_pt=8.0, bold=True, color=ROSE[3], align=PP_ALIGN.CENTER)
    add_box(slide, 12.16, 1.99, 1.02, 0.90, shape_type=MSO_SHAPE.ROUNDED_RECTANGLE,
            fill=WHITE, border=ROSE[2], border_pt=0.95, radius=0.08)
    add_rich_text(slide, 12.18, 2.04, 0.98, 0.46,
                  [[("Single-Pass Deferral", {"b": True})],
                   [("1 − max(", {}), ("p", {"i": True}), ("), ", {}), ("C", {"i": True}), ("JS", {"sub": True, "pt": 6.0})]],
                  font_pt=7.4, color=ROSE[3], align=PP_ALIGN.CENTER)
    add_box(slide, 12.22, 2.58, 0.43, 0.21, shape_type=MSO_SHAPE.ROUNDED_RECTANGLE,
            fill=SAGE[0], border=SAGE[2], border_pt=0.65, text="Accept", font_pt=6.8, bold=True, text_color=SAGE[3], radius=0.2)
    add_box(slide, 12.69, 2.58, 0.43, 0.21, shape_type=MSO_SHAPE.ROUNDED_RECTANGLE,
            fill=ROSE[0], border=ROSE[2], border_pt=0.65, text="Review", font_pt=6.8, bold=True, text_color=ROSE[3], radius=0.2)

    # Output 3: Sparse Biomarker & Gate Maps
    add_text(slide, 12.14, 3.00, 1.06, 0.16, "3. Biomarkers", font_pt=8.0, bold=True, color=SAGE[3], align=PP_ALIGN.CENTER)
    add_box(slide, 12.16, 3.18, 1.02, 0.92, shape_type=MSO_SHAPE.ROUNDED_RECTANGLE,
            fill=WHITE, border=SAGE[2], border_pt=0.95, radius=0.08,
            rich=[
                [("Adaptive Gates", {"b": True})],
                [("w", {"b": True, "i": True}), ("m", {"b": True, "i": True, "sub": True, "pt": 6.2}), ("(", {"b": True}), ("x", {"b": True, "i": True}), (")", {"b": True})],
                [("Sparse Loci", {})],
                [("ρ", {"i": True}), (" = 0.98–1.00", {"b": True})],
            ],
            font_pt=7.6, text_color=SAGE[3])

    # =========================================================================
    # THIN HORIZONTAL SEPARATOR (Mirroring slide_02.png Panel a -> Panel c!)
    # =========================================================================
    add_line(slide, 0.14, 4.44, 13.18, 4.44, color=HAIRLINE, width_pt=0.9)

    # =========================================================================
    # PANEL B: Downstream Applications & Trustworthy Capabilities (Open White i-iv)
    # =========================================================================
    add_text(slide, 0.14, 4.52, 0.25, 0.26, "b", font_pt=14, bold=True, color=INK_DARK)
    add_text(slide, 0.36, 4.54, 9.20, 0.24, "Cross-regime applications and trustworthy multimodal capabilities (7 cohorts · 12,758 unique patients · 11 tasks)",
             font_pt=10.8, bold=True, color=INK_DARK)

    # Subtle vertical hairlines separating i | ii | iii | iv (open white canvas, ZERO gray boxes!)
    for vx in [3.38, 6.66, 9.94]:
        add_line(slide, vx, 4.88, vx, 6.56, color=HAIRLINE, width_pt=0.75, dash=MSO_LINE_DASH_STYLE.DASH)

    # ── i. Early Pan-Cancer Detection (MCED) (x = 0.18 .. 3.24) ──
    add_text(slide, 0.18, 4.84, 3.05, 0.22, "i   Early pan-cancer detection (MCED)", font_pt=9.2, bold=True, color=INK_DARK)
    rx, ry, rw, rh = 0.44, 5.14, 1.44, 1.05
    add_box(slide, rx, ry, 0.25, rh, fill=SAGE[0], border=None)
    add_line(slide, rx, ry + rh, rx + rw, ry + rh, color=INK_DARK, width_pt=0.9)
    add_line(slide, rx, ry, rx, ry + rh, color=INK_DARK, width_pt=0.9)
    add_line(slide, rx, ry + rh, rx + rw, ry, color=LINE_SOFT, width_pt=0.75, dash=MSO_LINE_DASH_STYLE.DASH)
    # Baseline curve
    add_poly_arrow(slide, [(rx, ry + rh), (rx + 0.32, ry + 0.48), (rx + 0.85, ry + 0.22), (rx + rw, ry)],
                   color=LINE_SOFT, width_pt=1.1, dash=MSO_LINE_DASH_STYLE.DASH, arrow_last=False)
    # ASBF ROC curve
    add_poly_arrow(slide, [(rx, ry + rh), (rx + 0.10, ry + 0.16), (rx + 0.36, ry + 0.05), (rx + rw, ry)],
                   color=PERI[3], width_pt=2.0, arrow_last=False)
    add_box(slide, rx + 0.06, ry + 0.12, 0.08, 0.08, shape_type=MSO_SHAPE.OVAL, fill=CRIMSON, border=WHITE, border_pt=0.6)
    # Clean axis + direct curve labels
    add_text(slide, 0.14, 5.12, 0.28, 0.18, "Sens.", font_pt=7.1, color=INK_MID, align=PP_ALIGN.RIGHT)
    add_text(slide, rx, ry + rh + 0.03, rw, 0.16, "1 − Specificity", font_pt=7.4, color=INK_MID, align=PP_ALIGN.CENTER)
    add_text(slide, rx + 0.34, ry + 0.10, 0.56, 0.16, "ASBF", font_pt=7.3, bold=True, color=PERI[3])
    add_text(slide, rx + 0.62, ry + 0.42, 0.72, 0.16, "Baselines", font_pt=7.0, italic=True, color=INK_LIGHT)
    add_rich_text(slide, 1.98, 5.16, 1.32, 1.06,
                  [[("ASBF ", {"b": True, "c": PERI[3]}), ("(0.97–0.98)", {"b": True})],
                   [("vs 16 baselines", {})],
                   [(" ", {"pt": 4.0})],
                   [("95–98% spec.", {"b": True})],
                   [("locked dev thr.", {})],
                   [("#1/17 × 6 cfDNA", {"b": True, "c": SAGE[3]})]],
                  font_pt=7.9, color=INK_MID)
    add_text(slide, 0.18, 6.40, 3.08, 0.20, "HRA003209 & SPOT-MAS sealed cfDNA", font_pt=7.6, italic=True, color=INK_LIGHT, align=PP_ALIGN.CENTER)

    # ── ii. Tissue-of-Origin & Multi-Omics (x = 3.52 .. 6.52) ──
    add_text(slide, 3.52, 4.84, 3.00, 0.22, "ii  TOO localization & multi-omics", font_pt=9.2, bold=True, color=INK_DARK)
    cx0, cy0, csz = 3.74, 5.14, 0.21
    organs = ["Br", "CR", "Ga", "Li", "Lu"]
    diag_cols = [PERI[2], PERI[2], PERI[1], PERI[2], PERI[2]]
    for r in range(5):
        add_text(slide, cx0 - 0.24, cy0 + r * csz + 0.02, 0.22, 0.16, organs[r], font_pt=7.4, bold=True, color=INK_MID, align=PP_ALIGN.RIGHT)
        add_text(slide, cx0 + r * csz, cy0 + 5 * csz + 0.02, csz, 0.16, organs[r], font_pt=7.4, bold=True, color=INK_MID, align=PP_ALIGN.CENTER)
        for c in range(5):
            fc = diag_cols[r] if r == c else (PERI[0] if abs(r - c) == 1 else WHITE)
            add_box(slide, cx0 + c * csz, cy0 + r * csz, csz, csz, fill=fc, border=HAIRLINE, border_pt=0.5)
    add_rich_text(slide, 4.92, 5.16, 1.62, 1.12,
                  [[("5–32 cancer classes", {"b": True, "c": INK_DARK})],
                   [(" ", {"pt": 4.0})],
                   [("Task rank: ", {}), ("#1.73", {"b": True, "c": PERI[3]})],
                   [("4-source rank: ", {}), ("#1.50", {"b": True, "c": PERI[3]})],
                   [("Lowest ECE: ", {}), ("0.044", {"b": True, "c": SAGE[3]})],
                   [("(", {}), ("p", {"i": True}), (" = 2.24×10", {}), ("−7", {"sup": True, "pt": 6.4}), (")", {})]],
                  font_pt=7.9, color=INK_MID)
    add_text(slide, 3.52, 6.40, 3.02, 0.20, "cfDNA TOO + ROSMAP + MLOmics TCGA", font_pt=7.6, italic=True, color=INK_LIGHT, align=PP_ALIGN.CENTER)

    # ── iii. Missing-Assay Evidential Rescue (x = 6.80 .. 9.80) ──
    add_text(slide, 6.80, 4.84, 3.00, 0.22, "iii Zero-retraining missing rescue", font_pt=9.2, bold=True, color=INK_DARK)
    for ri, (mnum, rpal, rmiss) in enumerate([("1", APRICOT, False), ("2", ROSE, True), ("3", SAGE, False), ("4", PERI, False)]):
        ry_i = 5.18 + ri * 0.25
        add_box(slide, 6.86, ry_i, 0.72, 0.20, fill=WHITE if rmiss else rpal[0],
                border=CRIMSON if rmiss else rpal[2], border_pt=0.85,
                dash=MSO_LINE_DASH_STYLE.DASH if rmiss else None,
                rich=[[("M", {"b": rmiss}), (mnum, {"sub": True, "b": rmiss, "pt": 6.0}),
                       (" (×)" if rmiss else " (✓)", {"b": rmiss})]],
                font_pt=7.5, text_color=CRIMSON if rmiss else rpal[3])
    add_line(slide, 7.62, 5.65, 7.98, 5.65, color=LINE_GRAY, width_pt=1.1, arrow=True)
    add_text(slide, 7.56, 5.42, 0.48, 0.18, "ASBF", font_pt=7.3, bold=True, color=APRICOT[3], align=PP_ALIGN.CENTER)
    for ri, (mnum, rpal, rmiss) in enumerate([("1", APRICOT, False), ("2", ROSE, True), ("3", SAGE, False), ("4", PERI, False)]):
        ry_i = 5.18 + ri * 0.25
        rruns = [("M", {"b": rmiss}), (mnum, {"sub": True, "b": rmiss, "pt": 6.0})]
        if rmiss:
            rruns.append(("*", {"sup": True, "b": True, "pt": 6.8}))
        add_box(slide, 8.02, ry_i, 0.56, 0.20, fill=rpal[1] if rmiss else rpal[0],
                border=rpal[2], border_pt=0.85,
                rich=[rruns], font_pt=7.5, text_color=rpal[3])
    add_rich_text(slide, 8.66, 5.16, 1.24, 1.08,
                  [[("113 / 139 (81.3%)", {"b": True, "c": INK_DARK})],
                   [("NLL wins vs M+T", {})],
                   [(" ", {"pt": 4.0})],
                   [("133 / 139 (95.7%)", {"b": True, "c": SAGE[3]})],
                   [("vs raw Mask-Only", {})],
                   [("11/11 tasks", {"b": True, "c": APRICOT[3]}), (" lower NLL", {})]],
                  font_pt=7.6, color=INK_MID)
    add_text(slide, 6.80, 6.40, 3.02, 0.20, "139 frozen single- & dual-drop patterns", font_pt=7.6, italic=True, color=INK_LIGHT, align=PP_ALIGN.CENTER)

    # ── iv. Adaptive Routing & Biomarker Discovery (x = 10.08 .. 13.18) ──
    add_text(slide, 10.08, 4.84, 3.10, 0.22, "iv Adaptive routing & biomarkers", font_pt=9.2, bold=True, color=INK_DARK)
    add_text(slide, 10.08, 5.08, 0.62, 0.16, "MCED", font_pt=7.4, bold=True, color=INK_MID, align=PP_ALIGN.CENTER)
    add_text(slide, 10.94, 5.08, 0.62, 0.16, "TOO", font_pt=7.4, bold=True, color=INK_MID, align=PP_ALIGN.CENTER)
    route_items = [
        ("Frag.", 0.36, 0.20, PERI),
        ("CNV",   0.24, 0.24, APRICOT),
        ("Methy", 0.22, 0.38, ROSE),
    ]
    yl_r, yr_r = 5.28, 5.28
    for rlbl, hl, hr, rpal in route_items:
        add_box(slide, 10.12, yl_r, 0.54, hl, fill=rpal[0], border=rpal[2], border_pt=0.8, text=rlbl, font_pt=7.3, bold=True, text_color=rpal[3])
        add_box(slide, 10.98, yr_r, 0.54, hr, fill=rpal[1], border=rpal[2], border_pt=0.8, text=rlbl, font_pt=7.3, bold=True, text_color=rpal[3])
        add_line(slide, 10.67, yl_r + hl / 2, 10.97, yr_r + hr / 2, color=rpal[2], width_pt=1.2, arrow=True)
        yl_r += hl + 0.05
        yr_r += hr + 0.05

    # Minimal genomic biomarker pins on the right (x = 11.68 .. 13.16, zero overlap with FDR 0.05!)
    bx0, bbase = 11.68, 6.18
    add_line(slide, bx0, bbase, 13.16, bbase, color=INK_DARK, width_pt=0.9)
    add_line(slide, bx0, 5.78, 13.16, 5.78, color=CRIMSON, width_pt=0.8, dash=MSO_LINE_DASH_STYLE.DASH)
    # Place FDR 0.05 neatly below the dashed line in open whitespace left of the first pin!
    add_text(slide, 11.66, 5.82, 0.42, 0.28, "FDR\n0.05", font_pt=6.5, bold=True, color=CRIMSON, align=PP_ALIGN.LEFT)
    pins = [
        (12.14, 0.56, "EDM",   PERI[2]),
        (12.42, 0.80, "chr8",  CRIMSON),
        (12.72, 0.70, "chr17", APRICOT[2]),
        (13.04, 0.56, "miRNA", SAGE[2]),
    ]
    for px, ph, plbl, col_c in pins:
        add_line(slide, px, bbase, px, bbase - ph, color=col_c, width_pt=1.6)
        add_box(slide, px - 0.045, bbase - ph - 0.045, 0.09, 0.09, shape_type=MSO_SHAPE.OVAL, fill=col_c, border=WHITE, border_pt=0.5)
        add_text(slide, px - 0.20, bbase - ph - 0.21, 0.40, 0.16, plbl, font_pt=7.1, bold=True, color=INK_DARK, align=PP_ALIGN.CENTER)

    add_rich_text(slide, 10.08, 6.40, 3.08, 0.20,
                  [[("Methy +10.2% in TOO · Stability ", {"i": True}), ("ρ", {"i": True}), (" = 0.98–1.00", {"i": True})]],
                  font_pt=7.5, color=INK_LIGHT, align=PP_ALIGN.CENTER)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out_path))
    print(f"Saved native PowerPoint Fig 1: {out_path} ({out_path.stat().st_size:,} bytes)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="Fig1_ASBF_Architecture.pptx")
    args = ap.parse_args()
    build_fig1_pptx(Path(args.out))


if __name__ == "__main__":
    main()

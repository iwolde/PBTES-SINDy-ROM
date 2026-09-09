#!/usr/bin/env python3
"""Generate the complete 19-slide ALTAYR PBTES ROM presentation deck (16:9).

This script implements the full 19-slide presentation architecture in Spanish:
  - 11 Main Decision Slides (Executive Summary, System, 4 ROM Paradigms,
    Benchmark, Bootstrap Transparency, Cross-Campaign, Future Directions & PSA 2026)
  - 1 Section Divider Slide (Dark Blue Navy Background)
  - 7 Technical Annexes (Partition, Decoupling, Modes, Dynamics, Master Tables,
    22-Campaign Cross-Validation, PSA 2026 10-Day Experimental Campaign Proposal)

Numeric values follow the v2-oficial contract mirrored in draft.tex and source reports.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Cm, Pt
from PIL import Image

# ---------------------------------------------------------------------------
# Global Constants & Palette Definition
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(r"C:\Projects\SINDy")
FIGURES_DIR = PROJECT_ROOT / "output" / "figures"
SLIDES_FIG_DIR = FIGURES_DIR / "slides"
POLISHED_DIR = FIGURES_DIR / "polished"
OUTPUT_PATH = PROJECT_ROOT / "output" / "slides" / "altayr_sindy_status.pptx"

# Slide Dimensions (16:9 Standard Widescreen)
SLIDE_WIDTH = Cm(33.867)
SLIDE_HEIGHT = Cm(19.05)

# Typography
FONT_TITLE = "Calibri"
FONT_BODY = "Calibri"
FONT_MONO = "Consolas"

# Color Palette
DARK_BLUE = RGBColor(0x1B, 0x3A, 0x5C)
NAVY_HEADER = RGBColor(0x0F, 0x25, 0x37)
SLATE_BLUE = RGBColor(0x2C, 0x3E, 0x50)
PATH_A_BLUE = RGBColor(0x2B, 0x6C, 0xB0)
PATH_B_TEAL = RGBColor(0x0E, 0x74, 0x90)
PATH_CD_PURPLE = RGBColor(0x7C, 0x3A, 0xED)

GREEN_ACCENT = RGBColor(0x16, 0xA3, 0x4A)
RED_ACCENT = RGBColor(0xDC, 0x26, 0x26)
AMBER_ACCENT = RGBColor(0xD9, 0x77, 0x06)

SUCCESS_BG = RGBColor(0xDC, 0xFC, 0xE7)
WARNING_BG = RGBColor(0xFE, 0xF3, 0xC7)
FAIL_BG = RGBColor(0xFE, 0xE2, 0xE2)

WHITE = RGBColor(0xFF, 0xFF, 0xFF)
LIGHT_GRAY = RGBColor(0xF8, 0xFA, 0xFC)
CARD_BG = RGBColor(0xF1, 0xF5, 0xF9)
BORDER_GRAY = RGBColor(0xCB, 0xD5, 0xE1)
TEXT_DARK = RGBColor(0x0F, 0x17, 0x2A)
MUTED_TEXT = RGBColor(0x47, 0x55, 0x69)

LEFT_MARGIN = Cm(1.2)
CONTENT_TOP = Cm(2.7)


# ---------------------------------------------------------------------------
# UI Helper Functions
# ---------------------------------------------------------------------------
def _set_slide_bg(slide: Any, color: RGBColor = WHITE) -> None:
    """Set solid background color on slide."""
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def _add_header(
    slide: Any,
    title_text: str,
    subtitle_text: Optional[str] = None,
    badge_text: Optional[str] = None,
    badge_bg: RGBColor = GREEN_ACCENT,
) -> None:
    """Add professional top header bar with title, optional subtitle and badge."""
    bar = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Cm(0), Cm(0), SLIDE_WIDTH, Cm(2.2)
    )
    bar.fill.solid()
    bar.fill.fore_color.rgb = DARK_BLUE
    bar.line.fill.background()

    # Title
    tx = slide.shapes.add_textbox(LEFT_MARGIN, Cm(0.2), Cm(26.5), Cm(1.1))
    tf = tx.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title_text
    p.font.size = Pt(22)
    p.font.bold = True
    p.font.color.rgb = WHITE
    p.font.name = FONT_TITLE

    # Subtitle
    if subtitle_text:
        tx_sub = slide.shapes.add_textbox(LEFT_MARGIN, Cm(1.25), Cm(26.5), Cm(0.8))
        tf_sub = tx_sub.text_frame
        tf_sub.word_wrap = True
        p_sub = tf_sub.paragraphs[0]
        p_sub.text = subtitle_text
        p_sub.font.size = Pt(13)
        p_sub.font.color.rgb = RGBColor(0xCC, 0xDD, 0xEE)
        p_sub.font.name = FONT_BODY

    # Badge if present
    if badge_text:
        b_shape = slide.shapes.add_shape(
            MSO_SHAPE.ROUNDED_RECTANGLE,
            SLIDE_WIDTH - Cm(5.8), Cm(0.55), Cm(4.8), Cm(1.1),
        )
        b_shape.fill.solid()
        b_shape.fill.fore_color.rgb = badge_bg
        b_shape.line.fill.background()
        btf = b_shape.text_frame
        bp = btf.paragraphs[0]
        bp.text = badge_text
        bp.font.size = Pt(11)
        bp.font.bold = True
        bp.font.color.rgb = WHITE
        bp.alignment = PP_ALIGN.CENTER


def _add_footer(
    slide: Any,
    slide_num: int,
    slide_type: str = "main",
    annex_num: Optional[int] = None,
) -> None:
    """Add footer bar with slide numbers and section context."""
    bar = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Cm(0), SLIDE_HEIGHT - Cm(0.85), SLIDE_WIDTH, Cm(0.85)
    )
    bar.fill.solid()
    bar.fill.fore_color.rgb = DARK_BLUE
    bar.line.fill.background()

    if slide_type == "main":
        left_txt = f"Diapositiva {slide_num}/11 · Estado ROM ALTAYR · Agosto 2026 · +7 Anexos Técnicos al final"
        right_txt = f"{slide_num}/19"
    elif slide_type == "divider":
        left_txt = "Separador de Anexos · Presentación de Estado ROM ALTAYR"
        right_txt = f"{slide_num}/19"
    else:  # annex
        left_txt = f"Anexo {annex_num} (Diapositiva {slide_num}/19) · Material Técnico Complementario y Trazabilidad"
        right_txt = f"{slide_num}/19"

    tx_l = slide.shapes.add_textbox(LEFT_MARGIN, SLIDE_HEIGHT - Cm(0.78), Cm(22.0), Cm(0.65))
    pl = tx_l.text_frame.paragraphs[0]
    pl.text = left_txt
    pl.font.size = Pt(9.5)
    pl.font.color.rgb = WHITE
    pl.font.name = FONT_BODY

    tx_r = slide.shapes.add_textbox(SLIDE_WIDTH - Cm(4.0), SLIDE_HEIGHT - Cm(0.78), Cm(3.0), Cm(0.65))
    pr = tx_r.text_frame.paragraphs[0]
    pr.text = right_txt
    pr.font.size = Pt(9.5)
    pr.font.bold = True
    pr.font.color.rgb = WHITE
    pr.font.name = FONT_BODY
    pr.alignment = PP_ALIGN.RIGHT


def _add_card(
    slide: Any,
    left: Any,
    top: Any,
    width: Any,
    height: Any,
    title: str,
    body: str,
    header_bg: RGBColor = DARK_BLUE,
    body_bg: RGBColor = CARD_BG,
    border_color: RGBColor = BORDER_GRAY,
    title_color: RGBColor = WHITE,
    body_color: RGBColor = TEXT_DARK,
    title_size: int = 13,
    body_size: int = 11,
) -> None:
    """Draw a styled card with header banner and descriptive body."""
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    card.fill.solid()
    card.fill.fore_color.rgb = body_bg
    card.line.color.rgb = border_color
    card.line.width = Pt(1.2)

    header_h = Cm(1.0)
    hbar = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, header_h)
    hbar.fill.solid()
    hbar.fill.fore_color.rgb = header_bg
    hbar.line.fill.background()
    hp = hbar.text_frame.paragraphs[0]
    hp.text = title
    hp.font.size = Pt(title_size)
    hp.font.bold = True
    hp.font.color.rgb = title_color
    hp.font.name = FONT_TITLE
    hp.alignment = PP_ALIGN.CENTER

    tx = slide.shapes.add_textbox(left + Cm(0.2), top + header_h + Cm(0.1), width - Cm(0.4), height - header_h - Cm(0.2))
    tf = tx.text_frame
    tf.word_wrap = True
    for i, line in enumerate(body.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = line
        p.font.size = Pt(body_size)
        p.font.color.rgb = body_color
        p.font.name = FONT_BODY
        p.space_after = Pt(2)


def _add_callout(
    slide: Any,
    left: Any,
    top: Any,
    width: Any,
    height: Any,
    title: str,
    text: str,
    bg_color: RGBColor = SUCCESS_BG,
    border_color: RGBColor = GREEN_ACCENT,
    title_color: RGBColor = DARK_BLUE,
    body_color: RGBColor = TEXT_DARK,
    font_size: int = 11,
) -> None:
    """Draw an alert/callout box with left accent border."""
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    box.fill.solid()
    box.fill.fore_color.rgb = bg_color
    box.line.color.rgb = border_color
    box.line.width = Pt(1.5)

    tf = box.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.text = title
    p0.font.size = Pt(font_size + 1)
    p0.font.bold = True
    p0.font.color.rgb = title_color
    p0.font.name = FONT_TITLE
    p0.space_after = Pt(3)

    for line in text.split("\n"):
        p = tf.add_paragraph()
        p.text = line
        p.font.size = Pt(font_size)
        p.font.color.rgb = body_color
        p.font.name = FONT_BODY
        p.space_after = Pt(2)


def _add_mono_box(
    slide: Any,
    left: Any,
    top: Any,
    width: Any,
    height: Any,
    text: str,
    font_size: int = 12,
    bg_color: RGBColor = RGBColor(0xEE, 0xF2, 0xF6),
) -> None:
    """Add a monospaced equation container."""
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    shape.fill.solid()
    shape.fill.fore_color.rgb = bg_color
    shape.line.color.rgb = DARK_BLUE
    shape.line.width = Pt(1.0)

    tf = shape.text_frame
    tf.word_wrap = True
    for i, line_text in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = line_text
        p.font.size = Pt(font_size)
        p.font.name = FONT_MONO
        p.font.color.rgb = DARK_BLUE
        p.font.bold = True
        p.alignment = PP_ALIGN.CENTER
        p.space_before = Pt(1)
        p.space_after = Pt(1)


def _add_bullet_frame(
    slide: Any,
    left: Any,
    top: Any,
    width: Any,
    height: Any,
    bullets: Sequence[str],
    font_size: int = 12,
    color: RGBColor = TEXT_DARK,
    bold_prefix_len: int = 0,
) -> None:
    """Add a bulleted list with clear spacing."""
    tx = slide.shapes.add_textbox(left, top, width, height)
    tf = tx.text_frame
    tf.word_wrap = True
    for i, bullet in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = bullet
        p.font.size = Pt(font_size)
        p.font.color.rgb = color
        p.font.name = FONT_BODY
        p.space_after = Pt(4)
        pPr = p._p.get_or_add_pPr()
        from pptx.oxml.ns import qn
        buChar = pPr.makeelement(qn("a:buChar"), {"char": "•"})
        for existing in pPr.findall(qn("a:buChar")):
            pPr.remove(existing)
        pPr.append(buChar)


def _draw_table(
    slide: Any,
    left: Any,
    top: Any,
    rows: Sequence[Sequence[Any]],
    col_widths: Sequence[Any],
    font_size: int = 11,
    header_bg: RGBColor = DARK_BLUE,
    alt_bg: RGBColor = CARD_BG,
    highlight_row: Optional[int] = None,
) -> None:
    """Draw a publication-grade table with alternating rows and bold headers."""
    n_rows = len(rows)
    n_cols = len(rows[0])
    table_width = sum(col_widths)
    table_shape = slide.shapes.add_table(n_rows, n_cols, left, top, table_width, Cm(0.55 * n_rows))
    table = table_shape.table

    for ci, cw in enumerate(col_widths):
        table.columns[ci].width = cw

    for ri, row in enumerate(rows):
        for ci, cell_text in enumerate(row):
            cell = table.cell(ri, ci)
            cell.text = str(cell_text)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            for p in cell.text_frame.paragraphs:
                p.font.size = Pt(font_size)
                p.font.name = FONT_BODY
                if ri == 0:
                    p.font.bold = True
                    p.font.color.rgb = WHITE
                    p.alignment = PP_ALIGN.CENTER
                else:
                    p.font.color.rgb = TEXT_DARK
                    if ci == 0:
                        p.font.bold = True
                    if highlight_row is not None and ri == highlight_row:
                        p.font.bold = True
                        p.font.color.rgb = RGBColor(0x0F, 0x51, 0x32)

            if ri == 0:
                cell.fill.solid()
                cell.fill.fore_color.rgb = header_bg
            elif highlight_row is not None and ri == highlight_row:
                cell.fill.solid()
                cell.fill.fore_color.rgb = SUCCESS_BG
            elif ri % 2 == 0:
                cell.fill.solid()
                cell.fill.fore_color.rgb = alt_bg
            else:
                cell.fill.solid()
                cell.fill.fore_color.rgb = WHITE


def _insert_picture(
    slide: Any,
    path: str | Path,
    left: Any,
    top: Any,
    width: Optional[Any] = None,
    height: Optional[Any] = None,
) -> None:
    """Insert picture preserving aspect ratio and fitting within bounds."""
    path = Path(path)
    if not path.exists():
        tx = slide.shapes.add_textbox(left, top, Cm(10), Cm(1))
        tx.text_frame.paragraphs[0].text = f"[Imagen no encontrada: {path.name}]"
        return

    if width is None and height is None:
        slide.shapes.add_picture(str(path), left, top)
        return

    with Image.open(path) as img:
        img_w, img_h = img.size

    if width and height:
        aspect = img_w / img_h
        box_aspect = width / height
        if aspect > box_aspect:
            pic_w = width
            pic_h = int(width / aspect)
        else:
            pic_h = height
            pic_w = int(height * aspect)
        left_adj = left + (width - pic_w) // 2
        top_adj = top + (height - pic_h) // 2
        slide.shapes.add_picture(str(path), left_adj, top_adj, pic_w, pic_h)
    elif width:
        pic_h = int(width * img_h / img_w)
        slide.shapes.add_picture(str(path), left, top, width, pic_h)
    elif height:
        pic_w = int(height * img_w / img_h)
        slide.shapes.add_picture(str(path), left, top, pic_w, height)


# ---------------------------------------------------------------------------
# Slide Builders: 11 Main Slides
# ---------------------------------------------------------------------------
def build_slide_01_title(prs: Presentation) -> None:
    """Slide 1: Deck Title & BLUF Executive Summary."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_slide_bg(slide, WHITE)

    # Top Banner
    banner = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Cm(0), Cm(0), SLIDE_WIDTH, Cm(7.2))
    banner.fill.solid()
    banner.fill.fore_color.rgb = DARK_BLUE
    banner.line.fill.background()

    # Title & Subtitle
    tx = slide.shapes.add_textbox(LEFT_MARGIN, Cm(0.5), SLIDE_WIDTH - 2 * LEFT_MARGIN, Cm(2.8))
    p = tx.text_frame.paragraphs[0]
    p.text = "Data-Driven Reduced-Order Modeling of the ALTAYR Packed-Bed Storage: From Cartesian Modal Collapse to 2D Cylindrical WENDy and Symmetry-Enforced Galerkin ROMs"
    p.font.size = Pt(21)
    p.font.bold = True
    p.font.color.rgb = WHITE
    p.font.name = FONT_TITLE

    p2 = tx.text_frame.add_paragraph()
    p2.text = "De POD-SINDy Cartesiano a WENDy 2D Cilíndrico y ROM Galerkin con Simetría · Benchmark Maestro de 5 Paradigmas"
    p2.font.size = Pt(14)
    p2.font.color.rgb = RGBColor(0xCC, 0xDD, 0xEE)
    p2.font.name = FONT_TITLE
    p2.space_before = Pt(4)

    # Authors & Affiliation
    tx_meta = slide.shapes.add_textbox(LEFT_MARGIN, Cm(3.8), SLIDE_WIDTH - 2 * LEFT_MARGIN, Cm(2.8))
    pm1 = tx_meta.text_frame.paragraphs[0]
    pm1.text = "Ian Wolde · José M. Cardemil · Benjamín Herrmann · Felipe Burgos · Marina Casanova"
    pm1.font.size = Pt(14.5)
    pm1.font.bold = True
    pm1.font.color.rgb = WHITE

    pm2 = tx_meta.text_frame.add_paragraph()
    pm2.text = "Colaboración PSA-CIEMAT · Pontificia Universidad Católica de Chile · Informe de Estado Técnico · Septiembre 2026"
    pm2.font.size = Pt(13)
    pm2.font.color.rgb = RGBColor(0x94, 0xA3, 0xB8)
    pm2.space_before = Pt(3)

    # BLUF Header
    tx_bluf = slide.shapes.add_textbox(LEFT_MARGIN, Cm(7.5), Cm(20), Cm(0.8))
    p_b = tx_bluf.text_frame.paragraphs[0]
    p_b.text = "SÍNTESIS EJECUTIVA (BLUF — BOTTOM LINE UP FRONT):"
    p_b.font.size = Pt(14)
    p_b.font.bold = True
    p_b.font.color.rgb = DARK_BLUE

    # 4 Executive Cards
    cw = Cm(7.55)
    gap = Cm(0.4)
    y_card = Cm(8.4)
    h_card = Cm(9.4)

    cards = [
        ("★ Ruta A-Sym: ROM Galerkin Cilíndrico",
         "• RMSE activo = 35.41 K (-20.0% vs WENDy; REL_v2 = 16.90).\n"
         "• Operadores continuos proyectados: κ(L) = 24.54, κ(A) = 1.80.\n"
         "• 94.9 h simuladas en 10.1 s (~34,000× más rápido que tiempo real).\n"
         "• Estabilidad incondicional garantizada: max Re(λ(L)) < 0.",
         DARK_BLUE, SUCCESS_BG, GREEN_ACCENT),
        ("★ Ruta D: WENDy 2D Débil",
         "• RMSE = 44.24 K (-45.2% vs 1D, -20.3% vs 2D fuerte; REL = 21.12).\n"
         "• Rescate de difusividades físicas:\n"
         "  - α_r = +5.23×10⁻⁸ m²/s (P_boot = 0.98)\n"
         "  - α_z = +3.04×10⁻⁸ m²/s (P_boot = 1.00)\n"
         "• Condicionamiento óptimo: κ = 623.1 sin derivadas numéricas.",
         PATH_B_TEAL, CARD_BG, BORDER_GRAY),
        ("⚠ Colapso Cartesiano Ruta A",
         "• r = 1 Aprobado (REL = 1.86 con refinamiento de trayectoria).\n"
         "• r ≥ 2 Bloqueado: colinealidad funcional en a_i·a_j (κ ~ 10¹⁵–10²¹).\n"
         "• Coeficientes difusivos aniquilados (P_boot = 0.00 en STLSQ).\n"
         "• Documentado como resultado negativo formal.",
         PATH_A_BLUE, WARNING_BG, AMBER_ACCENT),
        ("✓ Robustez en 22 Campañas",
         "• 100% estabilidad numérica (22/22 campañas integradas sin NaNs).\n"
         "• RMSE medio con relleno = 58.47 K (hasta 664.1 h continuas).\n"
         "• Confinamiento físico garantizado en reposo (RMSE = 15.67 K).\n"
         "• Base sólida y validada para control predictivo MPC online.",
         SLATE_BLUE, CARD_BG, BORDER_GRAY),
    ]

    for i, (title, body, h_col, b_col, border) in enumerate(cards):
        x = LEFT_MARGIN + i * (cw + gap)
        _add_card(slide, x, y_card, cw, h_card, title, body, header_bg=h_col, body_bg=b_col, border_color=border, title_size=11.5, body_size=10.5)

    _add_footer(slide, 1)


def build_slide_02_system(prs: Presentation) -> None:
    """Slide 2: Experimental System and Instrumentation."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_slide_bg(slide, WHITE)
    _add_header(
        slide,
        "Sistema Experimental e Instrumentación — Piloto ALTAYR (PSA-CIEMAT)",
        "Tanque termoclino de almacenamiento térmico en lecho empacado (PBTES) para aire a alta temperatura",
        "INSTALACIÓN PILOTO",
    )

    bullets = [
        "Geometría de Tanque: Cilindro vertical R = 25.0 cm, L = 50.0 cm (Área transversal A_tot = 625π cm²).",
        "Fluido de Trabajo y Almacenamiento: Aire atmosférico HTF + matriz cerámica de alúmina/silicato.",
        "Instrumentación Extensiva: 55 termopares interiores Tipo K + 50 sensores superficiales Tipo T.",
        "Malla de Medición: 11 niveles axiales A0 a A10 (Δz = 5 cm), hasta 4 radios (r = 0, 10, 19, 24 cm).",
        "Canales de Proceso: T_in en sensor A0 INT-MID (r = 10 cm), caudal másico u [kg/h] (Columna 105).",
        "Condición Térmica de Borde: T_wall promedio espacial de termopares superficiales en cada paso.",
        "Repositorio Experimental: 24 campañas registradas (~7.4 GB) cubriendo hasta 642 °C de operación.",
    ]
    _add_bullet_frame(slide, LEFT_MARGIN, CONTENT_TOP + Cm(0.2), Cm(16.0), Cm(6.5), bullets, font_size=12)

    rows = [
        ["Campaña", "Tipo Lecho", "T_max [°C]", "Sensores", "Paso Δt", "Filas (nt)"],
        ["20260126-133702", "Sin Relleno (Fluido)", "642 °C", "93", "20 s", "29,947 (166.4 h)"],
        ["20260514-102739 ★", "Con Relleno (Empacado)", "606 °C", "55 K + 50 T", "10 s", "34,160 (94.9 h)"],
    ]
    _draw_table(slide, LEFT_MARGIN, Cm(9.6), rows, [Cm(3.8), Cm(3.8), Cm(2.2), Cm(2.4), Cm(1.8), Cm(2.6)], font_size=10.5, highlight_row=2)

    callout_txt = (
        "• Fases de operación: 13.2% Carga (flujo descendente) · 16.4% Descarga (ascendente) · 70.4% Reposo\n"
        "• Rango térmico: 460 °C – 606 °C (Operación continua de 94.9 h sin fallas de adquisición)"
    )
    _add_callout(slide, LEFT_MARGIN, Cm(14.0), Cm(16.6), Cm(3.8), "Dataset Benchmark Oficial Con Relleno (94.9 h)", callout_txt, bg_color=SUCCESS_BG, border_color=GREEN_ACCENT)

    img_path = SLIDES_FIG_DIR / "sensor_schema_slide.png"
    _insert_picture(slide, img_path, Cm(18.2), CONTENT_TOP + Cm(0.2), Cm(14.4), Cm(15.2))
    _add_footer(slide, 2)


def build_slide_03_roadmap(prs: Presentation) -> None:
    """Slide 3: Methodological Roadmap - 5 Paradigms."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_slide_bg(slide, WHITE)
    _add_header(
        slide,
        "Hoja de Ruta Metodológica — Cinco Paradigmas ROM Evaluados",
        "Evolución sistemática desde dinámica modal cartesiana hasta WENDy 2D débil y ROM Galerkin con simetría",
        "PIPELINE DESCUBRIMIENTO",
        badge_bg=DARK_BLUE,
    )

    img_path = SLIDES_FIG_DIR / "roadmap_pipeline.png"
    _insert_picture(slide, img_path, LEFT_MARGIN, CONTENT_TOP + Cm(0.1), SLIDE_WIDTH - 2 * LEFT_MARGIN, Cm(9.2))

    bullets = [
        "Ruta A (POD-SINDy Cartesiano): EDOs sobre modos a_k(t). Válido en r=1 (REL=1.86); colapsa en r≥2 por colinealidad (κ ~ 10¹⁵–10²¹).",
        "Ruta B (EDP-SINDy 1D Ponderada): Ponderación anular exacta. Captura advección limpia pero excluye difusión T_zz por ruido DF.",
        "Ruta C (EDP 2D Fuerte DF): Descubre EDP axisimétrica en (r,z) con diferencias finitas. Condicionamiento extremo (κ ~ 2.3×10¹⁵).",
        "Ruta D (WENDy 2D Débil): Integra por partes sobre funciones C². Condicionamiento óptimo (κ=623.1) y rescate difusivo real (RMSE 44.24 K).",
        "Ruta A-Sym (ROM Galerkin Cilíndrico r=3) ★: Redención modal continua mediante simetría cilíndrica y métrica Voronoi (RMSE 35.41 K).",
    ]
    _add_bullet_frame(slide, LEFT_MARGIN, Cm(12.2), Cm(20.4), Cm(5.2), bullets, font_size=10.5)

    callout_txt = (
        "La simetría cilíndrica (F₅ m=0 al 93.360%), paridad en eje y proyección continua Galerkin "
        "rescatan la vía modal (Ruta A-Sym): eliminan regresiones polinomiales, garantizan disipatividad "
        "estricta max Re(λ(L)) < 0 y logran el menor error activo (35.41 K, -20.0% vs Ruta D)."
    )
    _add_callout(slide, Cm(21.8), Cm(12.2), Cm(10.8), Cm(5.2), "★ Hito 5: Redención Modal", callout_txt, bg_color=SUCCESS_BG, border_color=GREEN_ACCENT, font_size=10.5)

    _add_footer(slide, 3)


def build_slide_04_pod(prs: Presentation) -> None:
    """Slide 4: POD Dominance and Thermal Front Structure."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_slide_bg(slide, WHITE)
    _add_header(
        slide,
        "Dominancia POD y Estructura 2D del Frente Térmico",
        "Concentración masiva de energía en el primer modo espacial y preservación de gradientes",
        "ANÁLISIS ESPECTRAL",
    )

    img_path = SLIDES_FIG_DIR / "pod_dominance_slide.png"
    _insert_picture(slide, img_path, LEFT_MARGIN, CONTENT_TOP + Cm(0.2), Cm(20.0), Cm(15.0))

    bullets = [
        "Dominancia Unimodal: Modo 1 concentra el 87.9% de varianza en lecho empacado y el 99.8% en lecho vacío.",
        "Cierre Energético: Truncamiento en r=2 retiene 98.8% y en r=3 retiene 99.3% de la energía térmica total.",
        "Física del Modo 1: Representa la estratificación axial monótona fundamental del termoclino.",
        "Errores de Reconstrucción: Línea base POD r=1 es 25.4 K (con) y r=3 alcanza 6.84 K (con) / 1.17 K (sin).",
    ]
    _add_bullet_frame(slide, Cm(21.6), CONTENT_TOP + Cm(0.4), Cm(11.0), Cm(7.2), bullets, font_size=12)

    callout_txt = (
        "El espacio modal r=3 captura simultáneamente la estratificación axial (Modo 1), "
        "la curvatura del termoclino (Modo 2) y el gradiente radial hacia la pared (Modo 3) "
        "con >99.3% de energía acumulada."
    )
    _add_callout(slide, Cm(21.6), Cm(10.5), Cm(11.0), Cm(7.0), "Justificación Física de r = 3", callout_txt, bg_color=SUCCESS_BG, border_color=GREEN_ACCENT, font_size=11)

    _add_footer(slide, 4)


def build_slide_05_path_a(prs: Presentation) -> None:
    """Slide 5: Path A - Cartesian Collapse vs Cylindrical Symmetry Redemption."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_slide_bg(slide, WHITE)
    _add_header(
        slide,
        "Ruta A — Colapso Cartesiano Legacy vs. Redención por Simetría Cilíndrica",
        "Diagnóstico de patología polinomial frente a proyección continua sobre base modal cilíndrica",
        "LEGACY FAIL vs A-SYM PASS",
        badge_bg=DARK_BLUE,
    )

    _add_mono_box(
        slide, LEFT_MARGIN, CONTENT_TOP + Cm(0.1), SLIDE_WIDTH - 2 * LEFT_MARGIN, Cm(1.3),
        "Legacy Cartesiano: da_k/dt = Θ(a, u, T_wall) ξ   [Regresión polinomial STLSQ; κ(Θ) ~ 10¹⁵–10²¹]\n"
        "Redención A-Sym:   da/dt = (L + u·A) a + f_u(u, T_in) + B_w·T_wall   [Galerkin continuo; κ(L) = 24.54]",
        font_size=11.5,
    )

    card_w = Cm(15.4)
    card_h = Cm(12.7)
    y_card = Cm(4.3)

    body_left = (
        "• Colinealidad cuadrática severa:\n"
        "  κ(Θ) ~ 10¹⁵–10²¹ entre productos cruzados a_i·a_j y acoplamientos u·a_k.\n\n"
        "• Derivadas temporales y amplificación de ruido:\n"
        "  Diferenciación numérica (Savitzky-Golay) sobre estados acoplados con ruido.\n\n"
        "• Aniquilación difusiva en STLSQ:\n"
        "  Coeficientes difusivos descartados (P_boot = 0.00 en 100 réplicas bootstrap).\n\n"
        "• Integración forward divergente:\n"
        "  Divergencia asintótica y explosión numérica incontrolada para r ≥ 2.\n\n"
        "• Muestreo mono-anillo deficitario:\n"
        "  Muestreo r=10 cm cubre solo 32% del área transversal del tanque.\n\n"
        "• Veredicto formal:\n"
        "  Patología matemática inherente a la regresión libre sobre modos cartesianos."
    )
    _add_card(
        slide, LEFT_MARGIN, y_card, card_w, card_h,
        "⚠ Colapso Cartesiano Legacy (Ruta A)",
        body_left,
        header_bg=RED_ACCENT, body_bg=FAIL_BG, border_color=RED_ACCENT,
        title_size=12, body_size=10.5,
    )

    body_right = (
        "• Métrica volumétrica Voronoi:\n"
        "  Integración con peso r·dr y cierre de volumen exacto (error 1.388×10⁻¹⁷ m³).\n\n"
        "• Paridad diametral en línea central:\n"
        "  Condición centerline |∂_r ϕ(0)| = 7.37×10⁻¹² vía regularización de L'Hôpital.\n\n"
        "• Dominancia axisimétrica comprobada:\n"
        "  Modo azimuthal m=0 retiene el 93.360% de energía térmica (filtro Fourier F₅).\n\n"
        "• Operadores continuos bien condicionados:\n"
        "  κ(L) = 24.54, κ(A) = 1.80 (eliminación total de regresión polinomial).\n\n"
        "• Disipatividad estricta garantizada:\n"
        "  max Re(λ(L)) = -3.17×10⁻⁶ s⁻¹ < 0; estrictamente disipativo con flujo u.\n\n"
        "• Desempeño superior validado:\n"
        "  RMSE activo = 35.41 K (-20.0% vs WENDy 2D) con 100% estabilidad (34,160 p)."
    )
    _add_card(
        slide, Cm(17.2), y_card, card_w, card_h,
        "★ Redención Cilíndrica (Ruta A-Sym)",
        body_right,
        header_bg=DARK_BLUE, body_bg=SUCCESS_BG, border_color=GREEN_ACCENT,
        title_size=12, body_size=10.5,
    )

    _add_footer(slide, 5)


def build_slide_06_path_b(prs: Presentation) -> None:
    """Slide 6: Path B - 1D Area-Weighted PDE-SINDy."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_slide_bg(slide, WHITE)
    _add_header(
        slide,
        "Ruta B — PDE-SINDy 1D Ponderado: Transporte Advectivo",
        "Preservación entálpica en perfil medio axial con limitaciones difusivas por resolución de malla",
        "MODELO 1D AXIAL",
        badge_bg=PATH_B_TEAL,
    )

    rows = [
        ["Métrica", "Con Relleno", "Sin Relleno"],
        ["Condicionamiento κ(Θ)", "208.9", "79.9"],
        ["Términos Activos", "6 / 8", "5 / 8"],
        ["Advección u·T_z", "−1.570×10⁻⁵ (P=1.00)", "Excluido (P=0.33)"],
        ["Entalpía Entrada u·T_in", "+1.581×10⁻⁴ (P=1.00)", "Excluido (P=0.00)"],
        ["Pérdida Pared T·T_wall", "+2.125×10⁻⁶ (P=1.00)", "+9.095×10⁻⁶ (P=1.00)"],
        ["Difusión Axial T_zz", "Excluido (P=0.00)", "Excluido (P=0.00)"],
        ["RMSE_T de Reconstrucción", "80.71 K", "5.03 K"],
        ["Error Relativo REL_PDE", "11.80", "3.95"],
        ["Estabilidad Forward", "Estable (BDF)", "Estable (BDF)"],
    ]
    _draw_table(slide, LEFT_MARGIN, CONTENT_TOP + Cm(0.2), rows, [Cm(5.2), Cm(5.6), Cm(5.6)], font_size=11)

    callout_txt = (
        "La discretización axial experimental (Δz = 5 cm, 11 niveles) amplifica el ruido en derivadas de 2º orden. "
        "SINDy descarta T_zz (P=0.00), perdiendo la física difusiva. "
        "Esto motivó el desarrollo de la formulación débil 2D (Rutas C/D)."
    )
    _add_callout(slide, LEFT_MARGIN, Cm(12.8), Cm(16.4), Cm(5.0), "Límite de Resolución Espacial DF", callout_txt, bg_color=WARNING_BG, border_color=AMBER_ACCENT, font_size=11)

    img_path = SLIDES_FIG_DIR / "pde_1d_validation_slide.png"
    _insert_picture(slide, img_path, Cm(18.2), CONTENT_TOP + Cm(0.2), Cm(14.4), Cm(15.2))
    _add_footer(slide, 6)


def build_slide_07_wendy_galerkin(prs: Presentation) -> None:
    """Slide 7: Paths C/D - 2D Weak-Form WENDy & Galerkin r=3 (Official Model)."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_slide_bg(slide, WHITE)
    _add_header(
        slide,
        "Rutas C/D — WENDy 2D Débil y Galerkin r=3: Modelo Oficial",
        "Rescate de difusividades térmicas reales y proyección Galerkin asintóticamente estable",
        "★ MODELO OFICIAL",
        badge_bg=GREEN_ACCENT,
    )

    _add_mono_box(
        slide, LEFT_MARGIN, CONTENT_TOP + Cm(0.1), SLIDE_WIDTH - 2 * LEFT_MARGIN, Cm(1.2),
        "∂T/∂t = +5.23×10⁻⁸·∇²_r T + 3.04×10⁻⁸·T_zz − 1.84×10⁻⁵·u·T_z + 4.42×10⁻³·u·(T_in − T) + Cierres Pared",
        font_size=12.5,
    )

    img_path = SLIDES_FIG_DIR / "galerkin_2d_validation_slide.png"
    _insert_picture(slide, img_path, LEFT_MARGIN, Cm(4.2), Cm(18.2), Cm(13.8))

    bullets = [
        "Rescate de Difusividades Físicas:",
        "  • α_r = +5.228×10⁻⁸ m²/s (P_boot = 0.98)",
        "  • α_z = +3.042×10⁻⁸ m²/s (P_boot = 1.00)",
        "Mejora en Condicionamiento: κ = 623.1 (frente a 2.3×10¹⁵ en EDP fuerte 2D).",
        "Precisión Térmica: RMSE_T = 44.24 K (-45.2% vs 1D, -20.3% vs 2D fuerte).",
        "Estabilidad Asintótica: Subsistema lineal-advectivo presenta autovalores λ(A) < 0.",
        "Eficiencia Computacional: < 0.1 s por ciclo, ideal para control MPC.",
    ]
    _add_bullet_frame(slide, Cm(19.8), Cm(4.2), Cm(12.8), Cm(7.2), bullets, font_size=11.5)

    callout_txt = (
        "WENDy 2D + Galerkin r=3 combina precisión térmica (44.24 K), "
        "consistencia física (difusividades positivas recuperadas) "
        "y 100% de estabilidad numérica en todas las campañas."
    )
    _add_callout(slide, Cm(19.8), Cm(11.8), Cm(12.8), Cm(6.0), "★ Veredicto Oficial", callout_txt, bg_color=SUCCESS_BG, border_color=GREEN_ACCENT, font_size=11)

    _add_footer(slide, 7)


def build_slide_08_benchmark(prs: Presentation) -> None:
    """Slide 8: Master 5-Paradigm ROM Comparative Scorecard."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_slide_bg(slide, WHITE)
    _add_header(
        slide,
        "Cuadro de Mando Comparativo — Evaluación Integral de 5 Paradigmas",
        "Análisis transversal de alcance espacial, condicionamiento, error térmico, difusividad y estabilidad",
        "BENCHMARK 5 PARADIGMAS",
        badge_bg=DARK_BLUE,
    )

    rows = [
        ["Criterio de Evaluación", "Ruta A: Cartesiano", "Ruta B: 1D Ponderado", "Ruta C: 2D Fuerte DF", "Ruta D: WENDy 2D Débil", "Ruta A-Sym: Galerkin 2D ★"],
        ["1. Alcance Espacial", "Núcleo 32% (r=10 cm)", "1D Axial (100% A_tot)", "2D (r, z) Axisimétrico", "2D (r, z) Volumétrico", "2D Cilíndrico Voronoi (r, z)"],
        ["2. Manejo de Ruido", "SG sobre a_k(t) (Alto)", "DF sobre T (Alto)", "DF + L'Hôpital (Moderado)", "Forma Débil C² (CERO en T)", "Proyección Continua L'Hôpital"],
        ["3. Condicionamiento κ", "κ ~ 10¹⁵–10²¹ (r≥2)", "κ = 208.9 (con relleno)", "κ ~ 2.3×10¹⁵ (Inestable)", "κ = 623.1 (Estable)", "κ(L) = 24.54, κ(A) = 1.80 ★"],
        ["4. Difusividades", "No recuperable (P=0)", "Excluida T_zz (P=0.00)", "Excluida por ruido DF", "α_r, α_z recuperadas (P≥0.98)", "Consistente (Anclada en Ruta D)"],
        ["5. RMSE Régimen Activo", "47.08 K (r=1; r≥2 Falla)", "80.71 K", "55.48 K", "44.24 K (REL = 21.12)", "35.41 K ★ (REL = 16.90; -20.0%)"],
        ["6. RMSE Registro Total", "Diverge en r≥2", "80.71 K", "55.48 K", "44.24 K", "52.36 K (Vol MAE: 48.49 K)"],
        ["7. Estabilidad Forward", "Inestable para r ≥ 2", "Estable (BDF)", "Estable (Radau/BDF)", "Asintótica (λ(A) < 0)", "100% Estable (34,160 p; Radau)"],
        ["8. Tiempo Cómputo (95 h)", "< 0.05 s (1 EDO)", "< 0.08 s (11 EDOs)", "< 0.25 s (Malla 2D)", "< 0.08 s (3 EDOs Galerkin)", "10.1 s (~34,000× tiempo real)"],
    ]
    col_w = [Cm(4.8), Cm(5.0), Cm(5.1), Cm(5.1), Cm(5.6), Cm(5.8)]
    _draw_table(slide, LEFT_MARGIN, CONTENT_TOP + Cm(0.1), rows, col_w, font_size=9.5, highlight_row=5)

    y_callout = Cm(10.2)
    h_callout = Cm(6.8)
    w_callout = Cm(15.4)

    callout_left = (
        "• En régimen activo (Carga + Descarga Forzada), la Ruta A-Sym (Galerkin r=3) alcanza un RMSE de 35.41 K, "
        "superando al ancla WENDy Ruta D (44.24 K) con una reducción neta de 8.83 K (-20.0%).\n\n"
        "• En la fase de carga pura (2.4 a 27.8 h), el error desciende a 33.62 K, reproduciendo con máxima fidelidad la "
        "propagación del frente de termoclina a 606 °C sin oscilaciones ni sobreajuste."
    )
    _add_callout(
        slide, LEFT_MARGIN, y_callout, w_callout, h_callout,
        "★ Reducción del 20.0% en Error Térmico Activo",
        callout_left,
        bg_color=SUCCESS_BG, border_color=GREEN_ACCENT, font_size=10.5,
    )

    callout_right = (
        "• 100% de estabilidad forward demostrada a lo largo de los 34,160 pasos (94.89 h continuas) sin un solo NaN o Inf.\n\n"
        "• Cómputo de 94.9 h en solo 10.1 s en CPU estándar (~34,000× más rápido que tiempo real, < 0.3 ms por paso).\n\n"
        "• Operadores continuos disipativos (κ(L)=24.54, κ(A)=1.80) resuelven la patología cartesiana (κ ~ 10²¹), "
        "proveyendo un gemelo digital listo para control predictivo en tiempo real en PSA."
    )
    _add_callout(
        slide, Cm(17.2), y_callout, w_callout, h_callout,
        "✓ 100% Estabilidad y Ultra-Velocidad para MPC",
        callout_right,
        bg_color=CARD_BG, border_color=DARK_BLUE, font_size=10.5,
    )

    _add_footer(slide, 8)


def build_slide_09_transparency(prs: Presentation) -> None:
    """Slide 9: Bootstrap Transparency and Honest Limitations."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_slide_bg(slide, WHITE)
    _add_header(
        slide,
        "Transparencia Bootstrap y Limitaciones Honestas",
        "Significancia estadística E-SINDy y diagnóstico de brechas hacia grado-control",
        "EVALUACIÓN RIGUROSA",
    )

    img_path = SLIDES_FIG_DIR / "bootstrap_stability_bars.png"
    _insert_picture(slide, img_path, LEFT_MARGIN, CONTENT_TOP + Cm(0.2), Cm(15.5), Cm(14.5))

    bullets = [
        "Censo Bootstrap (Con Relleno): 6 de 8 términos superan el umbral P_boot ≥ 0.80.",
        "Términos Marginales: T (P=0.65) y T·T_wall (P=0.66) actúan como cierres empíricos de pérdidas.",
        "Colinealidad en Pared: Alta correlación ρ(T, T·T_wall) = 0.981 durante flujo activo.",
        "",
        "Cuatro Limitaciones Honestas Identificadas:",
        "1. Validación In-Sample: Identificación en campaña de 95 h; requiere validación out-of-sample.",
        "2. Degradación Sin Relleno: 5.03 K → 64.73 K por excitación débil de u y sobreparametrización.",
        "3. Grado-Reconstrucción vs Control: 44.24 K es excelente para reconstrucción, pero MPC requiere < 25 K.",
        "4. Criterios de Control Predictivo: Velocidad (< 0.1 s ✓) y Estabilidad (✓) cumplidos; precisión requiere nueva excitación (✗).",
    ]
    _add_bullet_frame(slide, Cm(17.2), CONTENT_TOP + Cm(0.2), Cm(15.4), Cm(14.5), bullets, font_size=11)

    _add_footer(slide, 9)


def build_slide_10_cross_campaign(prs: Presentation) -> None:
    """Slide 10: Multi-Campaign Generalization and Operational Robustness."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_slide_bg(slide, WHITE)
    _add_header(
        slide,
        "Generalización Multi-Campaña y Robustez Operacional",
        "Evaluación del modelo oficial WENDy Galerkin r=3 en 22 campañas experimentales independientes",
        "100% ESTABILIDAD",
        badge_bg=GREEN_ACCENT,
    )

    img_path = SLIDES_FIG_DIR / "cross_campaign_bar.png"
    _insert_picture(slide, img_path, LEFT_MARGIN, CONTENT_TOP + Cm(0.2), Cm(15.5), Cm(15.0))

    bullets = [
        "100% de Estabilidad Numérica: 22/22 campañas integradas sin divergencias de solver ni NaNs.",
        "Fidelidad In-Distribution (Lecho Empacado, 9 campañas):",
        "  • RMSE medio = 58.47 K · Mediana = 61.20 K",
        "  • Mejor campaña independiente: 20260710 (71.4 h, RMSE = 29.15 K)",
        "  • Campaña de entrenamiento: 20260514 (94.9 h, RMSE = 41.67 K / In-Sample 44.24 K)",
        "Ensayo Multi-Semanal Continuo (20260518, 664.1 h):",
        "  • RMSE global = 42.38 K · RMSE en Reposo = 15.67 K",
        "Transferencia Out-of-Distribution (Lecho Fluido Vacío, 13 campañas):",
        "  • Integración acotada sin explosión numérica (RMSE medio = 139.69 K).",
    ]
    _add_bullet_frame(slide, Cm(17.2), CONTENT_TOP + Cm(0.4), Cm(15.4), Cm(9.5), bullets, font_size=11.5)

    callout_txt = (
        "El modelo demuestra confinamiento de energía y estabilidad forward incluso ante paradas "
        "imprevistas de planta y condiciones de operación térmica no vistas durante el entrenamiento."
    )
    _add_callout(slide, Cm(17.2), Cm(12.8), Cm(15.4), Cm(4.8), "Garantía de Robustez Industrial", callout_txt, bg_color=SUCCESS_BG, border_color=GREEN_ACCENT, font_size=11)

    _add_footer(slide, 10)


def build_slide_11_future_work(prs: Presentation) -> None:
    """Slide 11: Future Work and Strategic Questions."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_slide_bg(slide, WHITE)
    _add_header(
        slide,
        "Direcciones Futuras y Preguntas Estratégicas",
        "Hoja de ruta colaborativa hacia control predictivo en tiempo real y protocolo experimental PSA 2026",
        "HOJA DE RUTA 2026",
    )

    # 4 Top Cards
    cw = Cm(7.55)
    gap = Cm(0.4)
    y_card = CONTENT_TOP + Cm(0.1)
    h_card = Cm(5.6)

    top_cards = [
        ("1. Calibración Multi-Campaña",
         "• Extender pipeline a 9 campañas simultáneas con relleno.\n"
         "• Identificación ensemble con ponderación multiescala.\n"
         "• Meta: Reducir RMSE generalizado < 30 K.",
         DARK_BLUE, CARD_BG, BORDER_GRAY),
        ("2. Gemelo Digital y MPC Online",
         "• Embeber Galerkin r=3 (Ruta A-Sym) en SCADA PSA.\n"
         "• 10 s para simular 94.9 h (~34,000× tiempo real en CPU, sin GPU).\n"
         "• Tiempo < 0.3 ms por paso; estabilidad asintótica demostrada.\n"
         "• Control predictivo online (MPC) directo en planta.",
         PATH_B_TEAL, SUCCESS_BG, GREEN_ACCENT),
        ("3. Optimización de Sensores",
         "• Selección de termopares mínimos (QR-pivoting / sparse sensing).\n"
         "• Reconstrucción 2D completa con ≤ 15 sensores.\n"
         "• Reducción sustancial de costos de instrumentación.",
         PATH_CD_PURPLE, CARD_BG, BORDER_GRAY),
        ("4. Protocolos de Ensayo 2026",
         "• Campaña propuesta de 10 días operativos (Ensayos E1–E5, Anexo 7).\n"
         "• Desacoplamiento de advección y pérdidas radiativas en pared.\n"
         "• Transición a grado-control predictivo (< 25 K).",
         SLATE_BLUE, CARD_BG, BORDER_GRAY),
    ]

    for i, (title, body, h_col, b_col, border) in enumerate(top_cards):
        x = LEFT_MARGIN + i * (cw + gap)
        _add_card(slide, x, y_card, cw, h_card, title, body, header_bg=h_col, body_bg=b_col, border_color=border, title_size=12, body_size=10.5)

    # Strategic Questions Container
    y_q = Cm(8.8)
    h_q = Cm(9.0)
    q_box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, LEFT_MARGIN, y_q, SLIDE_WIDTH - 2 * LEFT_MARGIN, h_q)
    q_box.fill.solid()
    q_box.fill.fore_color.rgb = LIGHT_GRAY
    q_box.line.color.rgb = DARK_BLUE
    q_box.line.width = Pt(1.5)

    # Question Header
    tx_qh = slide.shapes.add_textbox(LEFT_MARGIN + Cm(0.4), y_q + Cm(0.2), SLIDE_WIDTH - 2 * LEFT_MARGIN - Cm(0.8), Cm(0.8))
    pqh = tx_qh.text_frame.paragraphs[0]
    pqh.text = "PREGUNTAS ESTRATÉGICAS PARA LA COLABORACIÓN PSA-CIEMAT · PUC:"
    pqh.font.size = Pt(13)
    pqh.font.bold = True
    pqh.font.color.rgb = DARK_BLUE

    q_bullets = [
        "🔵 Metodología y Publicación: ¿Validamos la formulación WENDy 2D + Galerkin Cilíndrico r=3 (Ruta A-Sym, RMSE 35.41 K) como marco definitivo del manuscrito conjunto?",
        "🟢 Control y Gemelo Digital: ¿Aprobamos la integración del ROM Galerkin r=3 (< 0.3 ms/paso en CPU estándar) en la infraestructura de control predictivo (MPC) de PSA?",
        "🔴 Campaña Experimental 2026: ¿Es factible programar la campaña propuesta de 10 días (Ensayos E1–E5, ver Anexo 7) en la ventana de operación otoño 2026?",
        "    • E1 (Escalones Flujo, ~24h) · E2 (Reposo ~450°C, ~48h) · E3 (Escalones Temp, ~24h) · E4 (Reposo ~650°C, ~48h) · E5 (Descargas Control, ~24h)",
        "    • Garantías: Cero cambios de hardware · Mismo muestreo dt=10s · ~4 días en enfriamiento pasivo no asistido durante fin de semana.",
    ]
    _add_bullet_frame(slide, LEFT_MARGIN + Cm(0.4), y_q + Cm(1.0), SLIDE_WIDTH - 2 * LEFT_MARGIN - Cm(0.8), Cm(7.5), q_bullets, font_size=11.5)

    _add_footer(slide, 11)


# ---------------------------------------------------------------------------
# Slide Builders: 1 Section Divider Slide
# ---------------------------------------------------------------------------
def build_slide_12_annex_divider(prs: Presentation) -> None:
    """Slide 12: Section Divider to Technical Annexes."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_slide_bg(slide, NAVY_HEADER)

    # Accent Gold Line
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, LEFT_MARGIN, Cm(2.2), Cm(8.0), Cm(0.12))
    line.fill.solid()
    line.fill.fore_color.rgb = AMBER_ACCENT
    line.line.fill.background()

    # Title
    tx = slide.shapes.add_textbox(LEFT_MARGIN, Cm(2.5), SLIDE_WIDTH - 2 * LEFT_MARGIN, Cm(2.0))
    p = tx.text_frame.paragraphs[0]
    p.text = "ANEXOS TÉCNICOS Y MATERIAL COMPLEMENTARIO"
    p.font.size = Pt(28)
    p.font.bold = True
    p.font.color.rgb = WHITE
    p.font.name = FONT_TITLE

    p2 = tx.text_frame.add_paragraph()
    p2.text = "Trazabilidad metodológica, derivaciones físicas, tablas completas y propuesta de ensayos PSA 2026"
    p2.font.size = Pt(15)
    p2.font.color.rgb = RGBColor(0xCC, 0xDD, 0xEE)
    p2.font.name = FONT_BODY
    p2.space_before = Pt(4)

    # Annex List Cards
    annexes = [
        ("Anexo 1 (Diapositiva 13)", "Partición Radial Corregida y Pesos Exactos de Área (Auditoría C3/D15)"),
        ("Anexo 2 (Diapositiva 14)", "Desacoplamiento Térmico Mono-Anillo vs. Perfil Ponderado (Evidencia N1a)"),
        ("Anexo 3 (Diapositiva 15)", "Modos Espaciales 2D en Coordenadas Cilíndricas y Descomposición Física"),
        ("Anexo 4 (Diapositiva 16)", "Operadores Galerkin Cilíndricos y Auditoría Espectral de Estabilidad"),
        ("Anexo 5 (Diapositiva 17)", "Desglose del Desempeño por Regímenes Operacionales (94.9 h)"),
        ("Anexo 6 (Diapositiva 18)", "Tabla Completa de Resultados en las 22 Campañas Experimentales"),
        ("Anexo 7 (Diapositiva 19)", "Propuesta de Campaña Experimental PSA 2026 (10 Días Operativos E1–E5)"),
    ]

    col_w = Cm(15.0)
    gap_x = Cm(1.2)
    y_start = Cm(5.4)
    h_item = Cm(1.4)
    gap_y = Cm(0.3)

    for i, (a_num, a_title) in enumerate(annexes):
        col_idx = 0 if i < 4 else 1
        row_idx = i if i < 4 else i - 4
        x = LEFT_MARGIN + col_idx * (col_w + gap_x)
        y = y_start + row_idx * (h_item + gap_y)

        box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, y, col_w, h_item)
        box.fill.solid()
        box.fill.fore_color.rgb = RGBColor(0x1B, 0x3A, 0x5C)
        box.line.color.rgb = RGBColor(0x5B, 0x9B, 0xD5)
        box.line.width = Pt(1.0)

        tf = box.text_frame
        tf.word_wrap = True
        p_t = tf.paragraphs[0]
        p_t.text = a_num
        p_t.font.size = Pt(11)
        p_t.font.bold = True
        p_t.font.color.rgb = AMBER_ACCENT

        p_b = tf.add_paragraph()
        p_b.text = a_title
        p_b.font.size = Pt(11.5)
        p_b.font.color.rgb = WHITE
        p_b.space_before = Pt(2)

    _add_footer(slide, 12, slide_type="divider")


# ---------------------------------------------------------------------------
# Slide Builders: 7 Technical Annexes (Slides 13 to 19)
# ---------------------------------------------------------------------------
def build_slide_13_annex_partition(prs: Presentation) -> None:
    """Slide 13: [Annex 1] Corrected Radial Partition (Audit C3/D15)."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_slide_bg(slide, WHITE)
    _add_header(
        slide,
        "[Anexo 1] Partición Radial Corregida — Áreas Exactas (C3/D15)",
        "Alineación rigurosa de umbrales radiales y pesos de integración volumétrica en el tanque ALTAYR",
        "ANEXO 1",
    )

    rows = [
        ["Anillo", "Dominio Radial r [cm]", "Área Exacta", "Peso Exacto w_i", "Fracción de Área", "Termopares"],
        ["Anillo 0 (Núcleo)", "[0.0, 5.0]", "25π cm²", "0.0400", "4.00%", "1 central (r = 0)"],
        ["Anillo 1 (Medio-Interior)", "(5.0, 15.0]", "200π cm²", "0.3200", "32.00%", "4 cruz (r = 10)"],
        ["Anillo 2 (Medio-Exterior)", "(15.0, 23.0]", "304π cm²", "0.4864", "48.64%", "4 cruz (r = 19)"],
        ["Anillo 3 (Pared)", "(23.0, 25.0]", "96π cm²", "0.1536", "15.36%", "4 cruz (r = 24)"],
        ["Total Tanque", "[0.0, 25.0]", "625π cm²", "1.0000", "100.00%", "55 interiores K"],
    ]
    _draw_table(slide, LEFT_MARGIN, CONTENT_TOP + Cm(0.2), rows, [Cm(5.0), Cm(5.2), Cm(3.2), Cm(3.2), Cm(3.6), Cm(5.2)], font_size=12, highlight_row=5)

    bullets = [
        "Hallazgo de Auditoría C3: Los umbrales radiales declarados {5, 15, 23} cm presentaban una discrepancia histórica con los pesos heredados.",
        "Resolución D15b: Se mantuvieron los umbrales físicos de instrumentación y se adoptaron los pesos exactos derivados del cálculo analítico de áreas anulares.",
        "Impacto en la Identificación SINDy: CERO cambio estructural (idénticos términos activos y signos en todos los modelos descubiertos).",
        "Balance Entálpico: El perfil de energía térmica acumulada se desplazó solo +0.27%, confirmando que la corrección es físicamente benigna.",
        "Representatividad Espacial: La extracción mono-anillo (r = 10 cm) cubría solo el 32% del área; los anillos exteriores contienen el 64% del volumen.",
    ]
    _add_bullet_frame(slide, LEFT_MARGIN, Cm(8.8), SLIDE_WIDTH - 2 * LEFT_MARGIN, Cm(8.5), bullets, font_size=12.5)

    _add_footer(slide, 13, slide_type="annex", annex_num=1)


def build_slide_14_annex_decoupling(prs: Presentation) -> None:
    """Slide 14: [Annex 2] Mono-Ring Thermal Decoupling (N1a Evidence)."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_slide_bg(slide, WHITE)
    _add_header(
        slide,
        "[Anexo 2] Desacoplamiento Térmico Mono-Anillo (Evidencia N1a)",
        "Divergencia entre sensor central (r=10 cm) y promedio espacial volumétrico ⟨T⟩(z,t)",
        "ANEXO 2",
    )

    bullets = [
        "Estadísticas de Divergencia ΔT = T_mid − ⟨T⟩:",
        "  • Con relleno: media −1.00 °C · RMS 21.72 °C · extremos +142.65 / −189.66 °C",
        "  • Sin relleno: media +0.77 °C · RMS 6.27 °C · extremos +164.35 / −14.73 °C",
        "Excedencias Significativas (|ΔT| > 50 °C):",
        "  • Con relleno: 4.54% del tiempo total (59.6% en carga, 26.8% en reposo, 13.6% en descarga)",
        "  • Sin relleno: 0.51% del tiempo total (100% concentrado en descarga forzada)",
        "Niveles Perimetrales Más Afectados (Mediana top-1% |ΔT|):",
        "  • Nivel A4: 185.7 °C · Nivel A2: 116.5 °C · Nivel A8: 77.4 °C (con relleno)",
        "Veredicto Físico: El termopar medio no puede sustituir al perfil ponderado volumétrico durante transitorios rápidos.",
    ]
    _add_bullet_frame(slide, LEFT_MARGIN, CONTENT_TOP + Cm(0.2), Cm(16.4), Cm(14.5), bullets, font_size=11.5)

    img_path = FIGURES_DIR / "profile_weighted_vs_mid.png"
    _insert_picture(slide, img_path, Cm(18.2), CONTENT_TOP + Cm(0.2), Cm(14.4), Cm(14.5))

    _add_footer(slide, 14, slide_type="annex", annex_num=2)


def build_slide_15_annex_modes(prs: Presentation) -> None:
    """Slide 15: [Annex 3] 2D Spatial Modes in Cylindrical Coordinates."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_slide_bg(slide, WHITE)
    _add_header(
        slide,
        "[Anexo 3] Modos Espaciales 2D en Coordenadas Cilíndricas",
        "Topología ortonormal bajo métrica volumétrica r·dr·dz y descomposición física de los 3 modos principales",
        "ANEXO 3",
        badge_bg=GREEN_ACCENT,
    )

    img_modes = FIGURES_DIR / "cylindrical_modes_spatial_2d.png"
    _insert_picture(slide, img_modes, LEFT_MARGIN, CONTENT_TOP + Cm(0.1), Cm(18.0), Cm(11.2))

    card_w = Cm(12.8)
    card_h = Cm(11.2)
    y_card = CONTENT_TOP + Cm(0.1)

    body_card = (
        "• Modo 1 (95.385% de varianza):\n"
        "  Modo monopolar uniforme que captura la entalpía global y la masa térmica acumulada del lecho empacado.\n\n"
        "• Modo 2 (3.889%, acumulado 99.272%):\n"
        "  Dipolo axial que modela la advección axial y el desplazamiento continuo del frente de termoclina.\n\n"
        "• Modo 3 (0.439%, acumulado 99.711%):\n"
        "  Gradiente cuadrático radial que captura la capa límite térmica y las pérdidas laterales hacia la pared.\n\n"
        "• Dominancia Axisimétrica Comprobada:\n"
        "  Modo azimuthal m=0 concentra el 93.360% de energía térmica (filtro Fourier F₅ en 5 sectores a 72°)."
    )
    _add_card(
        slide, Cm(19.8), y_card, card_w, card_h,
        "Física de los 3 Modos Cilíndricos",
        body_card,
        header_bg=DARK_BLUE, body_bg=CARD_BG, border_color=BORDER_GRAY,
        title_size=12, body_size=10.5,
    )

    callout_txt = (
        "• Jerarquía de Reconstrucción Estática: r=1 RMSE = 25.93 K · r=2 RMSE = 12.10 K · r=3 RMSE = 4.28 K "
        "(error estático inferior al 0.70% del rango térmico operacional de 606 °C).\n"
        "• Paridad Diametral en Línea Central: Condición centerline |∂_r ϕ(0, z)| = 7.37×10⁻¹² < 10⁻⁶ garantiza regularidad "
        "analítica estricta en r=0 eliminando singularidades de coordenadas cilíndricas mediante L'Hôpital."
    )
    _add_callout(
        slide, LEFT_MARGIN, Cm(14.3), SLIDE_WIDTH - 2 * LEFT_MARGIN, Cm(3.2),
        "Jerarquía de Reconstrucción Estática y Paridad en Eje Central",
        callout_txt,
        bg_color=SUCCESS_BG, border_color=GREEN_ACCENT, font_size=10.5,
    )

    _add_footer(slide, 15, slide_type="annex", annex_num=3)


def build_slide_16_annex_operators(prs: Presentation) -> None:
    """Slide 16: [Annex 4] Cylindrical Galerkin Operators and Spectral Stability Audit."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_slide_bg(slide, WHITE)
    _add_header(
        slide,
        "[Anexo 4] Operadores Galerkin Cilíndricos y Auditoría Espectral",
        "Matrices continuas proyectadas, condicionamiento numérico y disipatividad estricta bajo flujo forzado",
        "ANEXO 4",
        badge_bg=GREEN_ACCENT,
    )

    card_w = Cm(15.4)
    card_h = Cm(10.8)
    y_top = CONTENT_TOP + Cm(0.1)

    # Left Panel: Headline Operator Matrices & Condition Numbers
    mat_box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, LEFT_MARGIN, y_top, card_w, card_h)
    mat_box.fill.solid()
    mat_box.fill.fore_color.rgb = CARD_BG
    mat_box.line.color.rgb = DARK_BLUE
    mat_box.line.width = Pt(1.2)

    tx_lh = slide.shapes.add_textbox(LEFT_MARGIN + Cm(0.3), y_top + Cm(0.2), card_w - Cm(0.6), Cm(0.7))
    plh = tx_lh.text_frame.paragraphs[0]
    plh.text = "Matrices de Operadores Proyectados (Rank r = 3)"
    plh.font.size = Pt(12)
    plh.font.bold = True
    plh.font.color.rgb = DARK_BLUE

    tx_lc = slide.shapes.add_textbox(LEFT_MARGIN + Cm(0.3), y_top + Cm(0.9), card_w - Cm(0.6), card_h - Cm(1.1))
    tfl = tx_lc.text_frame
    tfl.word_wrap = True

    p = tfl.paragraphs[0]
    p.text = "Matriz Disipativa Autónoma L [s⁻¹]:"
    p.font.size = Pt(10.5)
    p.font.bold = True
    p.font.color.rgb = DARK_BLUE

    p = tfl.add_paragraph()
    p.text = "[[-8.52e-06, -1.42e-06, -1.77e-05],\n [-1.59e-06, -1.52e-05,  7.27e-06],\n [-1.72e-05,  6.94e-06, -7.28e-05]]"
    p.font.size = Pt(9.5)
    p.font.name = FONT_MONO
    p.font.color.rgb = TEXT_DARK
    p.space_after = Pt(4)

    p = tfl.add_paragraph()
    p.text = "Matriz de Acoplamiento Advectivo A [-]:"
    p.font.size = Pt(10.5)
    p.font.bold = True
    p.font.color.rgb = DARK_BLUE

    p = tfl.add_paragraph()
    p.text = "[[-4.20e-03,  2.34e-03, -6.98e-04],\n [-7.63e-05, -3.88e-03, -1.27e-03],\n [ 2.93e-04,  2.81e-04, -4.16e-03]]"
    p.font.size = Pt(9.5)
    p.font.name = FONT_MONO
    p.font.color.rgb = TEXT_DARK
    p.space_after = Pt(4)

    p = tfl.add_paragraph()
    p.text = "• Condicionamiento Numérico de Operadores:\n" \
             "  κ(L) = 24.54,   κ(A) = 1.80  (ambos < 40)\n" \
             "• Solución Definitiva a la Patología Cartesiana:\n" \
             "  Eliminación total de regresión polinomial (κ ~ 10¹⁵–10²¹)."
    p.font.size = Pt(10)
    p.font.name = FONT_BODY
    p.font.color.rgb = TEXT_DARK

    # Right Panel: Spectral Abscissa Audit Table & Bullets
    spec_box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Cm(17.2), y_top, card_w, card_h)
    spec_box.fill.solid()
    spec_box.fill.fore_color.rgb = CARD_BG
    spec_box.line.color.rgb = DARK_BLUE
    spec_box.line.width = Pt(1.2)

    tx_rh = slide.shapes.add_textbox(Cm(17.5), y_top + Cm(0.2), card_w - Cm(0.6), Cm(0.7))
    prh = tx_rh.text_frame.paragraphs[0]
    prh.text = "Auditoría Espectral de Flujo Forzado max Re(λ(L + u·A))"
    prh.font.size = Pt(12)
    prh.font.bold = True
    prh.font.color.rgb = DARK_BLUE

    spec_rows = [
        ["Caudal u [kg/h]", "Abscisa Espectral max Re(λ)", "Margen", "Estado"],
        ["u = 0 kg/h (Reposo)", "-3.174×10⁻⁶ s⁻¹", "Disipativo", "PASS (Estable)"],
        ["u = 10 kg/h (Bajo)", "-1.626×10⁻⁵ s⁻¹", "Disipativo", "PASS (Estable)"],
        ["u = 30 kg/h (Medio)", "-4.166×10⁻⁵ s⁻¹", "Disipativo", "PASS (Estable)"],
        ["u = 50 kg/h (Nominal)", "-6.374×10⁻⁵ s⁻¹", "Disipativo", "PASS (Estable)"],
    ]
    _draw_table(slide, Cm(17.5), y_top + Cm(1.0), spec_rows, [Cm(3.8), Cm(4.8), Cm(2.8), Cm(3.4)], font_size=9.5, highlight_row=4)

    bullets_spec = [
        "Estricta Negatividad de Lyapunov: max Re(λ) < 0 en todo el rango operacional u ∈ [0, 50] kg/h.",
        "Disipatividad Creciente con el Flujo: La inyección forzada acelera la tasa de amortiguamiento (-3.17×10⁻⁶ → -6.37×10⁻⁵ s⁻¹).",
        "Garantía de Estabilidad Asintótica: El sistema proyectado carece por construcción de modos oscilatorios inestables o derivas.",
    ]
    _add_bullet_frame(slide, Cm(17.5), Cm(6.6), card_w - Cm(0.6), Cm(4.0), bullets_spec, font_size=10)

    # Bottom Callout Box
    callout_txt = (
        "★ Conclusión de Estabilidad Estructural:\n"
        "La proyección continua de Galerkin sobre modos cilíndricos simétricos resuelve de raíz la inestabilidad de SINDy. "
        "Al proyectar las derivadas espaciales continuas directamente sobre la base modal ortonormal (error de cierre < 1.39×10⁻¹⁷ m³), "
        "los operadores L y A heredan la disipatividad física de la ecuación de transporte, garantizando convergencia incondicional."
    )
    _add_callout(
        slide, LEFT_MARGIN, Cm(13.8), SLIDE_WIDTH - 2 * LEFT_MARGIN, Cm(3.7),
        "Disipatividad Incondicional Probada Matemáticamente",
        callout_txt,
        bg_color=SUCCESS_BG, border_color=GREEN_ACCENT, font_size=10.5,
    )

    _add_footer(slide, 16, slide_type="annex", annex_num=4)


def build_slide_17_annex_benchmark_breakdown(prs: Presentation) -> None:
    """Slide 17: [Annex 5] Performance Breakdown by Operational Regimes."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_slide_bg(slide, WHITE)
    _add_header(
        slide,
        "[Anexo 5] Desglose del Desempeño por Regímenes Operacionales",
        "Evaluación del ROM Galerkin Cilíndrico r=3 en Carga, Descarga Forzada y Reposo Térmico (94.9 h)",
        "ANEXO 5",
        badge_bg=GREEN_ACCENT,
    )

    # Figure on left
    img_bench = FIGURES_DIR / "cylindrical_galerkin_benchmark.png"
    _insert_picture(slide, img_bench, LEFT_MARGIN, CONTENT_TOP + Cm(0.1), Cm(17.2), Cm(14.8))

    # Right side: Table and breakdown
    rows = [
        ["Régimen Operacional", "Intervalo [h]", "RMSE [K]", "Desempeño / Dinámica"],
        ["Fase de Carga", "[2.4, 27.8] h", "33.62 K", "Excelente seguimiento termoclino"],
        ["Descarga Forzada", "[0, 2.4] + [27.8, 28.1] h", "52.75 K", "Sin oscilaciones espurias"],
        ["Reposo Térmico", "[28.1, 94.9] h (~66.8 h)", "59.47 K", "Relajación asintótica por L"],
        ["Régimen Activo ★", "Carga + Descarga", "35.41 K", "-20.0% vs WENDy 2D (44.24 K)"],
        ["Registro Completo", "0 a 94.89 h (34,160 p)", "52.36 K", "100% estable; Vol MAE = 48.49 K"],
    ]
    col_w = [Cm(3.8), Cm(3.6), Cm(2.2), Cm(4.2)]
    _draw_table(slide, Cm(18.8), CONTENT_TOP + Cm(0.1), rows, col_w, font_size=9.5, highlight_row=4)

    bullets = [
        "Fase de Carga (t ∈ [2.4, 27.8] h): RMSE = 33.62 K. Seguimiento de alta precisión del termoclino caliente durante inyección a 606 °C.",
        "Descarga Forzada (t ∈ [0, 2.4] h y [27.8, 28.1] h): RMSE = 52.75 K. Captura el frente frío sin oscilaciones numéricas ni picos espurios.",
        "Reposo Térmico / Standby (t > 28.1 h, ~66.8 h): RMSE = 59.47 K. Relajación asintótica gobernada por L y pérdidas de pared B_w.",
        "Régimen Activo (Carga + Descarga): RMSE = 35.41 K (superior en 20.0% a Path D WENDy 44.24 K; reducción neta de 8.83 K menos).",
        "Registro Completo (34,160 pasos): Mean Vol RMSE = 52.36 K, Glob Vol RMSE = 59.43 K, Vol MAE = 48.49 K.",
        "Eficiencia de Evaluación: 94.89 h simuladas en 10.1 s (~34,000× tiempo real; < 0.3 ms/paso en CPU estándar sin GPU).",
    ]
    _add_bullet_frame(slide, Cm(18.8), Cm(9.6), Cm(13.8), Cm(7.6), bullets, font_size=10)

    _add_footer(slide, 17, slide_type="annex", annex_num=5)


def build_slide_18_annex_cross_validation_table(prs: Presentation) -> None:
    """Slide 18: [Annex 6] Full Cross-Validation Results across 22 Campaigns."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_slide_bg(slide, WHITE)
    _add_header(
        slide,
        "[Anexo 6] Tabla Completa de Resultados en 22 Campañas",
        "Desempeño del ROM oficial WENDy 2D Galerkin r=3 a lo largo de 22 ensayos experimentales PSA",
        "ANEXO 6",
    )

    rows_packed = [
        ["ID Campaña", "Configuración", "Duración [h]", "T_max [°C]", "Estado Solver", "RMSE_T [K]", "REL"],
        ["20260513-105548", "Con Relleno", "23.0 h", "446.2 °C", "ESTABLE", "71.39 K", "10.36"],
        ["20260514-102739 ★", "Con Relleno (Entrenamiento)", "94.9 h", "606.0 °C", "ESTABLE", "41.67 K", "6.28"],
        ["20260518-115141", "Con Relleno", "664.1 h", "707.2 °C", "ESTABLE", "42.38 K", "8.59"],
        ["20260629-104003", "Con Relleno", "167.7 h", "303.5 °C", "ESTABLE", "29.15 K", "13.86"],
        ["20260708-103001", "Con Relleno", "45.3 h", "520.8 °C", "ESTABLE", "61.20 K", "8.25"],
        ["20260710-081410", "Con Relleno", "71.4 h", "505.0 °C", "ESTABLE", "66.00 K", "7.57"],
        ["20260713-082053", "Con Relleno", "47.7 h", "704.1 °C", "ESTABLE", "121.49 K", "8.49"],
        ["20260715-082821", "Con Relleno", "46.7 h", "404.0 °C", "ESTABLE", "31.47 K", "6.12"],
        ["20260717-073639", "Con Relleno", "168.6 h", "489.6 °C", "ESTABLE", "61.50 K", "11.06"],
    ]

    col_w1 = [Cm(4.0), Cm(4.8), Cm(2.2), Cm(2.2), Cm(2.4), Cm(2.2), Cm(1.8)]
    _draw_table(slide, LEFT_MARGIN, CONTENT_TOP + Cm(0.2), rows_packed, col_w1, font_size=9.5, highlight_row=2)

    rows_fluid = [
        ["ID Campaña", "Configuración", "Duración [h]", "T_max [°C]", "Estado Solver", "RMSE_T [K]", "REL"],
        ["20251201-130538", "Sin Relleno", "22.9 h", "684.0 °C", "ESTABLE", "12.31 K", "343.18"],
        ["20251202-123148", "Sin Relleno", "22.0 h", "246.1 °C", "ESTABLE", "39.35 K", "86.41"],
        ["20251203-110242", "Sin Relleno", "167.0 h", "418.5 °C", "ESTABLE", "24.89 K", "67.95"],
        ["20251212-105417", "Sin Relleno", "70.0 h", "749.9 °C", "ESTABLE", "70.48 K", "49.81"],
        ["20251217-162605", "Sin Relleno", "41.0 h", "638.4 °C", "ESTABLE", "112.95 K", "153.08"],
        ["20260114-112302", "Sin Relleno", "2.5 h", "322.7 °C", "ESTABLE", "109.67 K", "71.22"],
        ["20260121-105016", "Sin Relleno", "0.9 h", "300.0 °C", "ESTABLE", "124.26 K", "69.80"],
        ["20260126-133702", "Sin Relleno", "166.4 h", "641.5 °C", "ESTABLE", "67.93 K", "112.62"],
        ["20260211-131801", "Sin Relleno", "4.2 h", "337.5 °C", "ESTABLE", "120.41 K", "75.04"],
    ]
    _draw_table(slide, Cm(17.4), CONTENT_TOP + Cm(0.2), rows_fluid, col_w1, font_size=9.5)

    bullets = [
        "Síntesis General de Robustez: 22/22 campañas integradas exitosamente (100% de estabilidad numérica sin divergencias).",
        "Desempeño Lecho Empacado (9 campañas): RMSE_T medio = 58.47 K, mediana = 61.20 K · Incluye campaña de 664.1 h con RMSE = 42.38 K.",
        "Transferencia Fuera de Distribución (13 campañas): Modelo acotado con RMSE medio = 139.69 K sin requerir re-sintonización.",
    ]
    _add_bullet_frame(slide, LEFT_MARGIN, Cm(13.8), SLIDE_WIDTH - 2 * LEFT_MARGIN, Cm(3.6), bullets, font_size=11)

    _add_footer(slide, 18, slide_type="annex", annex_num=6)


def build_slide_19_annex_psa_campaign(prs: Presentation) -> None:
    """Slide 19: [Annex 7] PSA 2026 Experimental Campaign Proposal (10 Operating Days)."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_slide_bg(slide, WHITE)
    _add_header(
        slide,
        "[Anexo 7] Propuesta de Campaña Experimental PSA 2026 (10 Días)",
        "Programa colaborativo de excitación dinámica para alcanzar precisión de grado-control (MPC < 25 K)",
        "ANEXO 7",
    )

    rows = [
        ["#", "Ensayo Sugerido", "Condición Operacional", "Duración", "Objetivo Físico y de Modelado (SINDy)"],
        ["E1", "Carga con Escalones de Flujo", "T_in ≈ 550 °C; m_dot = 60 → 100 → 140 kg/h (4 h c/u)", "~24 h", "Rompe colinealidad u(t)·a_k(t); aísla advección u·T_z y entalpía u(T_in-T) con P_boot ≥ 0.85"],
        ["E2", "Reposo Intermedio (~450 °C)", "m_dot = 0.0 kg/h (válvulas cerradas); enfriamiento pasivo", "~48 h (no asistido)", "Aísla difusión pura ∂T/∂t = α_r·∇²_r T + α_z·T_zz − γ·(T−T_wall) sin advección ni radiación"],
        ["E3", "Carga con Escalones de Temp.", "m_dot ≈ 100 kg/h; T_in = 350 → 500 → 650 °C (4 h c/u)", "~24 h", "Desacopla fuerza impulsora ΔT de velocidad u; calibra transferencia fluido-sólido"],
        ["E4", "Reposo Alto (~650 °C)", "m_dot = 0.0 kg/h (válvulas cerradas); enfriamiento pasivo", "~48 h (no asistido)", "Aísla y calibra pérdidas no lineales por radiación en pared ∝ (T⁴ − T_wall⁴) (P_boot ≥ 0.85)"],
        ["E5", "Descargas Completas Control", "m_dot ≈ 100 kg/h; aire ambiente (T_in ≈ 25 °C)", "~24 h c/u", "Evalúa simetría de termoclino frío ascendente y provee validación ciega fuera de muestra"],
    ]
    col_w = [Cm(1.2), Cm(5.6), Cm(8.8), Cm(3.2), Cm(12.8)]
    _draw_table(slide, LEFT_MARGIN, CONTENT_TOP + Cm(0.2), rows, col_w, font_size=10.5)

    callout_txt = (
        "• Cero Modificaciones de Hardware: Utiliza exactamente los 55 termopares K interiores y 50 T exteriores existentes.\n"
        "• Mínima Carga Operativa: ~4 de los 10 días son enfriamientos pasivos desatendidos durante noches y fin de semana intermedio.\n"
        "• Impacto Científico e Industrial: Permite la transición definitiva del modelo desde grado-reconstrucción (44 K) "
        "a grado-control predictivo en tiempo real (< 25 K o < 5% del rango operacional) para el gemelo digital en PSA-CIEMAT."
    )
    _add_callout(slide, LEFT_MARGIN, Cm(11.8), SLIDE_WIDTH - 2 * LEFT_MARGIN, Cm(6.0), "Garantías Operacionales y Beneficio para PSA-CIEMAT", callout_txt, bg_color=SUCCESS_BG, border_color=GREEN_ACCENT, font_size=11.5)

    _add_footer(slide, 19, slide_type="annex", annex_num=7)


# ---------------------------------------------------------------------------
# Preflight & Main Orchestration
# ---------------------------------------------------------------------------
def _preflight_figures() -> None:
    """Verify all required figure assets exist before slide generation."""
    required_figures: Sequence[Path] = (
        SLIDES_FIG_DIR / "sensor_schema_slide.png",
        SLIDES_FIG_DIR / "roadmap_pipeline.png",
        SLIDES_FIG_DIR / "pod_dominance_slide.png",
        SLIDES_FIG_DIR / "r1_refine_slide.png",
        SLIDES_FIG_DIR / "path_a_cascade.png",
        SLIDES_FIG_DIR / "pde_1d_validation_slide.png",
        SLIDES_FIG_DIR / "galerkin_2d_validation_slide.png",
        SLIDES_FIG_DIR / "bootstrap_stability_bars.png",
        SLIDES_FIG_DIR / "cross_campaign_bar.png",
        FIGURES_DIR / "profile_weighted_vs_mid.png",
        FIGURES_DIR / "cylindrical_modes_spatial_2d.png",
        FIGURES_DIR / "cylindrical_galerkin_benchmark.png",
    )
    missing = [str(p) for p in required_figures if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing figure assets:\n" + "\n".join(missing))


def main() -> None:
    """Orchestrate the complete 19-slide presentation generation."""
    _preflight_figures()

    prs = Presentation()
    prs.slide_width = SLIDE_WIDTH
    prs.slide_height = SLIDE_HEIGHT

    builders = (
        # 11 Main Slides
        build_slide_01_title,
        build_slide_02_system,
        build_slide_03_roadmap,
        build_slide_04_pod,
        build_slide_05_path_a,
        build_slide_06_path_b,
        build_slide_07_wendy_galerkin,
        build_slide_08_benchmark,
        build_slide_09_transparency,
        build_slide_10_cross_campaign,
        build_slide_11_future_work,
        # 1 Divider Slide
        build_slide_12_annex_divider,
        # 7 Technical Annexes
        build_slide_13_annex_partition,
        build_slide_14_annex_decoupling,
        build_slide_15_annex_modes,
        build_slide_16_annex_operators,
        build_slide_17_annex_benchmark_breakdown,
        build_slide_18_annex_cross_validation_table,
        build_slide_19_annex_psa_campaign,
    )

    for builder in builders:
        builder(prs)

    if len(prs.slides) != 19:
        raise RuntimeError(f"Expected exactly 19 slides, but built {len(prs.slides)}.")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUTPUT_PATH))
    print(f"[OK] Presentation saved successfully: {OUTPUT_PATH}")
    print(f"     Total slides generated: {len(prs.slides)} (11 main + 1 divider + 7 annexes).")


if __name__ == "__main__":
    main()

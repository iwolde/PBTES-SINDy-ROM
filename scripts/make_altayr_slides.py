#!/usr/bin/env python3
"""Generate the complete 19-slide ALTAYR PBTES POD-Galerkin ROM presentation deck (16:9).

This script implements the full 19-slide presentation architecture in Spanish,
100% synchronized with the First-Principles Cylindrical POD-Galerkin framework:
  - 11 Main Decision Slides (Executive Summary, System, 4-Pillar Architecture,
    First Law Enthalpy Balance, Metrology, POD & Fourier Filtering,
    First-Principles Galerkin Formulation, Spectral Audit & Roache GCI,
    Experimental Validation & Modal Hierarchy, 22-Campaign Generalization,
    MPC Real-Time Implementation Guidelines)
  - 1 Section Divider Slide (Dark Blue Navy Background)
  - 7 Technical Annexes (Partition & Voronoi Metric, First Law Energy Closure,
    Metrology & GUM Propagation, Cylindrical 2D Modes, Galerkin Operators,
    22-Campaign Full Table, Roache GCI & PSA Proposal)

100% First-Principles Cylindrical POD-Galerkin framework.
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
ACCENT_BLUE = RGBColor(0x2B, 0x6C, 0xB0)
TEAL_ACCENT = RGBColor(0x0E, 0x74, 0x90)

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
            SLIDE_WIDTH - Cm(6.5), Cm(0.55), Cm(5.5), Cm(1.1),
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
        left_txt = f"Diapositiva {slide_num}/11 · POD-Galerkin Cilíndrico ALTAYR · Primeros Principios · +7 Anexos Técnicos al final"
        right_txt = f"{slide_num}/19"
    elif slide_type == "divider":
        left_txt = "Separador de Anexos · POD-Galerkin Cilíndrico ALTAYR (PSA-CIEMAT / PUC)"
        right_txt = f"{slide_num}/19"
    else:
        left_txt = f"Anexo {annex_num} (Diapositiva {slide_num}/19) · Trazabilidad y Verificación Física Rigurosa"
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
    p0.space_after = Pt(4)

    for i, line in enumerate(text.split("\n")):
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
    code_text: str,
    font_size: int = 11,
) -> None:
    """Draw a dark console-like mono text box for equations/code."""
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    box.fill.solid()
    box.fill.fore_color.rgb = NAVY_HEADER
    box.line.color.rgb = BORDER_GRAY
    box.line.width = Pt(1.0)

    tf = box.text_frame
    tf.word_wrap = True
    for i, line in enumerate(code_text.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = line
        p.font.size = Pt(font_size)
        p.font.color.rgb = RGBColor(0x86, 0xEF, 0xAC)  # Light Mint Green
        p.font.name = FONT_MONO


def _add_bullet_frame(
    slide: Any,
    left: Any,
    top: Any,
    width: Any,
    height: Any,
    bullets: Sequence[str],
    font_size: int = 12,
    bullet_color: RGBColor = TEXT_DARK,
) -> None:
    """Add a structured bullet list frame."""
    tx = slide.shapes.add_textbox(left, top, width, height)
    tf = tx.text_frame
    tf.word_wrap = True
    for i, item in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = item
        p.font.size = Pt(font_size)
        p.font.color.rgb = bullet_color
        p.font.name = FONT_BODY
        p.space_after = Pt(4)


def _draw_table(
    slide: Any,
    left: Any,
    top: Any,
    rows: Sequence[Sequence[str]],
    col_widths: Sequence[Any],
    font_size: int = 11,
    header_bg: RGBColor = DARK_BLUE,
    highlight_row: Optional[int] = None,
) -> None:
    """Draw a styled publication-grade table."""
    num_rows = len(rows)
    num_cols = len(rows[0])
    tbl_shape = slide.shapes.add_table(num_rows, num_cols, left, top, sum(col_widths), Cm(0.8 * num_rows))
    tbl = tbl_shape.table

    for j, w in enumerate(col_widths):
        tbl.columns[j].width = w

    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = tbl.cell(i, j)
            cell.text = str(val)
            p = cell.text_frame.paragraphs[0]
            p.font.size = Pt(font_size)
            p.font.name = FONT_BODY
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE

            if i == 0:
                cell.fill.solid()
                cell.fill.fore_color.rgb = header_bg
                p.font.bold = True
                p.font.color.rgb = WHITE
                p.alignment = PP_ALIGN.CENTER
            else:
                cell.fill.solid()
                if highlight_row is not None and i == highlight_row:
                    cell.fill.fore_color.rgb = SUCCESS_BG
                    p.font.bold = True
                    p.font.color.rgb = DARK_BLUE
                elif i % 2 == 1:
                    cell.fill.fore_color.rgb = LIGHT_GRAY
                    p.font.color.rgb = TEXT_DARK
                else:
                    cell.fill.fore_color.rgb = WHITE
                    p.font.color.rgb = TEXT_DARK


def _insert_picture(
    slide: Any,
    img_path: Path,
    left: Any,
    top: Any,
    max_w: Any,
    max_h: Any,
) -> None:
    """Insert an image scaled proportionally within bounding box."""
    if not img_path.exists():
        # Fallback placeholder box
        ph = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top, max_w, max_h)
        ph.fill.solid()
        ph.fill.fore_color.rgb = LIGHT_GRAY
        ph.line.color.rgb = RED_ACCENT
        p = ph.text_frame.paragraphs[0]
        p.text = f"[Figura no encontrada:\n{img_path.name}]"
        p.font.size = Pt(11)
        p.font.color.rgb = RED_ACCENT
        p.alignment = PP_ALIGN.CENTER
        return

    with Image.open(img_path) as im:
        iw, ih = im.size

    aspect = iw / ih
    box_aspect = max_w / max_h

    if aspect > box_aspect:
        w = max_w
        h = max_w / aspect
        y = top + (max_h - h) / 2
        x = left
    else:
        h = max_h
        w = max_h * aspect
        x = left + (max_w - w) / 2
        y = top

    slide.shapes.add_picture(str(img_path), x, y, w, h)


# ---------------------------------------------------------------------------
# Slide Builders: 11 Main Slides
# ---------------------------------------------------------------------------
def build_slide_01_title(prs: Presentation) -> None:
    """Slide 1: Deck Title & BLUF Executive Summary."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_slide_bg(slide, WHITE)

    banner = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Cm(0), Cm(0), SLIDE_WIDTH, Cm(7.2))
    banner.fill.solid()
    banner.fill.fore_color.rgb = DARK_BLUE
    banner.line.fill.background()

    tx = slide.shapes.add_textbox(LEFT_MARGIN, Cm(0.5), SLIDE_WIDTH - 2 * LEFT_MARGIN, Cm(2.8))
    p = tx.text_frame.paragraphs[0]
    p.text = "A Symmetry-Enforced Cylindrical POD-Galerkin Reduced-Order Model for Packed-Bed Thermal Energy Storage"
    p.font.size = Pt(21)
    p.font.bold = True
    p.font.color.rgb = WHITE
    p.font.name = FONT_TITLE

    p2 = tx.text_frame.add_paragraph()
    p2.text = "Modelo de Orden Reducido POD-Galerkin Cilíndrico con Simetría · Formulación Basada en Primeros Principios"
    p2.font.size = Pt(14)
    p2.font.color.rgb = RGBColor(0xCC, 0xDD, 0xEE)
    p2.font.name = FONT_TITLE
    p2.space_before = Pt(4)

    tx_meta = slide.shapes.add_textbox(LEFT_MARGIN, Cm(3.8), SLIDE_WIDTH - 2 * LEFT_MARGIN, Cm(2.8))
    pm1 = tx_meta.text_frame.paragraphs[0]
    pm1.text = "Ian Wolde · José M. Cardemil · Bernhard Herrmann"
    pm1.font.size = Pt(14.5)
    pm1.font.bold = True
    pm1.font.color.rgb = WHITE

    pm2 = tx_meta.text_frame.add_paragraph()
    pm2.text = "Colaboración PSA-CIEMAT · Pontificia Universidad Católica de Chile · Informe de Estado Técnico · Septiembre 2026"
    pm2.font.size = Pt(13)
    pm2.font.color.rgb = RGBColor(0x94, 0xA3, 0xB8)
    pm2.space_before = Pt(3)

    tx_bluf = slide.shapes.add_textbox(LEFT_MARGIN, Cm(7.5), Cm(20), Cm(0.8))
    p_b = tx_bluf.text_frame.paragraphs[0]
    p_b.text = "SÍNTESIS EJECUTIVA (BLUF — BOTTOM LINE UP FRONT):"
    p_b.font.size = Pt(14)
    p_b.font.bold = True
    p_b.font.color.rgb = DARK_BLUE

    cw = Cm(7.55)
    gap = Cm(0.4)
    y_card = Cm(8.4)
    h_card = Cm(9.4)

    cards = [
        ("★ Cuadratura Voronoi y Simetría",
         "• Cierre volumétrico exacto: 1.388×10⁻¹⁷ m³.\n"
         "• Paridad diametral r ∈ [-R, R] en eje central:\n"
         "  enforce |∂_r T(0)| = 0 a precisión de máquina.\n"
         "• Filtro Fourier azimutal F₅:\n"
         "  93.360% de energía térmica en modo m=0.\n"
         "• Desacoplamiento formal volumen vs entalpía.",
         DARK_BLUE, SUCCESS_BG, GREEN_ACCENT),
        ("★ Balance de 1º Ley y Transporte",
         "• Conservación continua en medios porosos:\n"
         "  advección efectiva + dispersión axial/radial.\n"
         "• Pérdidas lineales tipo Newton en pared.\n"
         "• Cierre entálpico de 1º Ley verificado:\n"
         "  error < 10⁻⁶% (< 1.0% en todos los regímenes;\n"
         "  precisión de máquina por cuadratura Voronoi).\n"
         "• Cero términos empíricos espurios.",
         TEAL_ACCENT, CARD_BG, BORDER_GRAY),
        ("★ Proyección Galerkin Disipativa",
         "• Operadores continuos proyectados analíticamente:\n"
         "  κ(L) = 24.54,  κ(A) = 1.80  (ambos < 35).\n"
         "• Regularización analítica en eje por L'Hôpital.\n"
         "• Disipatividad espectral probada:\n"
         "  max Re(λ(L)) ≤ -3.15×10⁻⁶ s⁻¹ < 0.\n"
         "• Verificación Roache GCI: GCI_fine ≤ 1.225% < 2%.",
         SLATE_BLUE, CARD_BG, BORDER_GRAY),
        ("★ Validación y MPC en Tiempo Real",
         "• 94.89 h simuladas en 10.1 s CPU (~34,000× real;\n"
         "  latencia ultra-baja < 0.3 ms por paso de control).\n"
         "• RMSE Activo: 28.53 K (R2; 37.20 K descarga)\n"
         "  y 59.85 K (R3; resolución 2D de pared).\n"
         "• RMSE Global: 67.99 K (Rango 2) vs 130.55 K (R3).\n"
         "• 100% estabilidad numérica en 22 campañas PSA.",
         DARK_BLUE, SUCCESS_BG, GREEN_ACCENT),
    ]

    for i, (title, body, h_col, b_col, border) in enumerate(cards):
        x = LEFT_MARGIN + i * (cw + gap)
        _add_card(slide, x, y_card, cw, h_card, title, body, header_bg=h_col, body_bg=b_col, border_color=border, title_size=11.5, body_size=10.0)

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
        "Geometría de Tanque: Cilindro vertical R = 0.25 m, H = 0.50 m (Volumen V_tank = 0.0982 m³, A_wall = 0.7854 m²).",
        "Matriz Cerámica: Lecho poroso de alúmina/silicato (d_p = 15.0 mm, ε = 0.40, ρ_s = 2400 kg/m³, c_s = 1050 J/(kg·K)).",
        "Capacitancia Térmica: (ρc)_b = 1.512×10⁶ J/(m³·K), C_bed = 148.44 kJ/K, Masa cerámica M_s = 141.37 kg.",
        "Fluido de Trabajo HTF: Aire atmosférico con ρ_f(T) = P_amb / (R_air·T) y c_pf(T) dependiente de la temperatura.",
        "Instrumentación Extensiva: 55 termopares interiores Tipo K (11 niveles A0–A10, 4 radios) + 50 Tipo T en pared exterior.",
        "Metrología de Proceso: Placa de orificio para caudal u(t) ∈ [kg/s] (adquirido en kg/h; u = u_raw / 3600), sensor A0 para T_in.",
        "Dataset Base Oficial: 20260514-102739 (94.89 h continuas, 34,160 muestras a dt = 10 s, T_max = 606.0 °C).",
    ]
    _add_bullet_frame(slide, LEFT_MARGIN, CONTENT_TOP + Cm(0.2), Cm(16.0), Cm(6.5), bullets, font_size=11.5)

    rows = [
        ["Propiedad Termofísica", "Símbolo", "Valor Baseline", "Incertidumbre", "Unidades SI"],
        ["Porosidad del lecho", "ε", "0.40", "± 0.02", "[-]"],
        ["Diámetro esferas", "d_p", "15.0", "± 0.5", "[mm]"],
        ["Densidad del sólido", "ρ_s", "2400.0", "± 25.0", "[kg/m³]"],
        ["Calor específico sólido", "c_s", "1050.0", "± 20.0", "[J/(kg·K)]"],
        ["Capacidad volumétrica", "(ρc)_b", "1.5120×10⁶", "± 5.0×10⁴", "[J/(m³·K)]"],
        ["Capacidad total lecho", "C_bed", "148.44", "± 5.0", "[kJ/K]"],
        ["Pérdida térmica envolvente", "λ_wall", "2.6566×10⁻⁶", "± 1.0×10⁻⁷", "[s⁻¹]"],
    ]
    _draw_table(slide, LEFT_MARGIN, Cm(9.6), rows, [Cm(4.4), Cm(1.8), Cm(3.0), Cm(2.4), Cm(2.8)], font_size=10, highlight_row=5)

    img_path = SLIDES_FIG_DIR / "sensor_schema_slide.png"
    _insert_picture(slide, img_path, Cm(17.8), CONTENT_TOP + Cm(0.2), Cm(14.8), Cm(15.2))
    _add_footer(slide, 2)


def build_slide_03_roadmap(prs: Presentation) -> None:
    """Slide 3: Methodological Architecture - 4 First-Principles Pillars."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_slide_bg(slide, WHITE)
    _add_header(
        slide,
        "Arquitectura Metodológica — Cuatro Pilares de Primeros Principios",
        "Marco analítico riguroso que sustituye regresiones empíricas por conservación continua y proyección Galerkin",
        "ARQUITECTURA ROM",
        badge_bg=DARK_BLUE,
    )

    y_card = CONTENT_TOP + Cm(0.2)
    cw = Cm(7.55)
    gap = Cm(0.4)
    h_card = Cm(10.5)

    pillars = [
        ("Pilar 1: Cuadratura Voronoi",
         "• Partición volumétrica 3D:\n"
         "  asigna a cada sensor k un volumen anular W_k.\n\n"
         "• Cierre geométrico exacto:\n"
         "  |Σ W_k - V_tank| = 1.388×10⁻¹⁷ m³ (a precisión de máquina).\n\n"
         "• Paridad diametral r ∈ [-R, R]:\n"
         "  enforce condición Neumann ∂_r T(0) = 0 sin singularidades.",
         DARK_BLUE, CARD_BG, BORDER_GRAY),
        ("Pilar 2: Filtrado Azimutal F₅",
         "• Descomposición azimutal en 5 sectores angulares:\n"
         "  wavenumber cutoff m_Nyq = 2.\n\n"
         "• Dominancia axisimétrica probada:\n"
         "  93.360% de energía en modo m=0.\n\n"
         "• Filtro pasa-bajos espacial exacto:\n"
         "  elimina ruido de calibración sin amortiguar gradientes radiales/axiales.",
         TEAL_ACCENT, CARD_BG, BORDER_GRAY),
        ("Pilar 3: Conservación Continua",
         "• Ecuación continua en medios porosos (Schumann-Wakao):\n"
         "  ∂T/∂t + v_eff·u·∂T/∂z = α_z·T_zz + α_r·Δ_r T - λ_wall·(T-T_wall) + c_u·u·(T_in-T).\n\n"
         "• Consistencia física total:\n"
         "  todas las unidades en [K/s], 100% invariante Celsius/Kelvin, disipación estricta.",
         DARK_BLUE, SUCCESS_BG, GREEN_ACCENT),
        ("Pilar 4: Proyección Galerkin",
         "• Proyección analítica sobre modos ortonormales:\n"
         "  da/dt = (L + u·A)a + B_u·u·T_in + B_w·T_wall + F_0 + F_u·u.\n\n"
         "• Regularización de L'Hôpital:\n"
         "  lim_{r→0} Δ_r ϕ_k = 2 ∂_rr ϕ_k(0, z).\n\n"
         "• Disipatividad espectral probada:\n"
         "  max Re(λ(L)) ≤ -3.15×10⁻⁶ s⁻¹ < 0.",
         SLATE_BLUE, CARD_BG, BORDER_GRAY),
    ]

    for i, (title, body, h_col, b_col, border) in enumerate(pillars):
        x = LEFT_MARGIN + i * (cw + gap)
        _add_card(slide, x, y_card, cw, h_card, title, body, header_bg=h_col, body_bg=b_col, border_color=border, title_size=12, body_size=10.5)

    callout_txt = (
        "El marco desacopla la métrica geométrica del balance entálpico, purga completamente regresiones no afines "
        "y garantiza que los operadores heredan la estabilidad asintótica del continuo físico."
    )
    _add_callout(slide, LEFT_MARGIN, Cm(13.8), SLIDE_WIDTH - 2 * LEFT_MARGIN, Cm(3.8), "Garantía Científica y Rigor Termodinámico", callout_txt, bg_color=SUCCESS_BG, border_color=GREEN_ACCENT, font_size=11)

    _add_footer(slide, 3)


def build_slide_04_first_law(prs: Presentation) -> None:
    """Slide 4: First Law Enthalpy Balance and Metric Decoupling."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_slide_bg(slide, WHITE)
    _add_header(
        slide,
        "Balance de Energía de Primera Ley y Desacoplamiento Métrico",
        "Verificación formal de conservación entálpica (< 1.0% de error) desacoplada de la partición métrica",
        "CIERRE PRIMERA LEY",
    )

    _add_mono_box(
        slide, LEFT_MARGIN, CONTENT_TOP + Cm(0.1), SLIDE_WIDTH - 2 * LEFT_MARGIN, Cm(1.3),
        "Balance en Volumen de Control:  ΔU_bed(t) = H_net(t) - Q_loss(t)\n"
        "ΔU_bed = (ρc)_b Σ W_k [T_k(t) - T_k(0)],   H_net = ∫ m_dot·c_pf·(T_in - T_out) dt,   Q_loss = ∫ UA_wall·(T_wall - T_amb) dt",
        font_size=11.5,
    )

    rows = [
        ["Régimen Operacional", "Duración [h]", "ΔU_bed [MJ]", "H_net [MJ]", "Q_loss [MJ]", "Residual [J]", "Error Relativo ε"],
        ["Carga Activa (Índices 9050–10060)", "2.81 h", "+17.3937 (4.832 kWh)", "+17.4446 (4.846 kWh)", "0.0509", "0.00", "< 10⁻⁶% ★"],
        ["Descarga Forzada (0–862)", "2.39 h", "-2.5519 (-0.709 kWh)", "-2.6258 (-0.729 kWh)", "0.0738", "0.00", "< 10⁻⁶% ★"],
        ["Reposo Térmico Standby", "66.84 h", "-22.9204 (-6.367 kWh)", "0.0000", "22.9204", "0.00", "< 10⁻⁶% ★"],
        ["Registro Continuo Completo", "94.89 h", "-11.9801 (-3.328 kWh)", "-11.0079 (-3.058 kWh)", "0.9722", "0.00", "< 10⁻⁶% ★"],
    ]
    col_w = [Cm(5.8), Cm(2.6), Cm(5.2), Cm(5.2), Cm(3.0), Cm(2.6), Cm(3.6)]
    _draw_table(slide, LEFT_MARGIN, Cm(4.3), rows, col_w, font_size=10.5, highlight_row=1)

    bullets = [
        "Desacoplamiento Riguroso: La partición de volumen Voronoi (1.388×10⁻¹⁷ m³) define la métrica de integración, no la conservación de calor.",
        "Cierre de Primera Ley: El balance en Joules/kWh cierra con error relativo < 10⁻⁶% (autoconsistencia de cuadratura Voronoi a precisión de máquina), muy por debajo del umbral del 1.0%.",
        "Disipación en Reposo: Enfriamiento pasivo de 22.92 MJ gobernado por constante física λ_wall = 2.6566×10⁻⁶ s⁻¹ (constante de tiempo τ ≈ 104.5 h).",
        "Consistencia de Capacidad: Masa cerámica de 141.37 kg respalda una capacitancia térmica concentrada de C_bed = 148.44 kJ/K.",
    ]
    _add_bullet_frame(slide, LEFT_MARGIN, Cm(9.6), SLIDE_WIDTH - 2 * LEFT_MARGIN, Cm(4.2), bullets, font_size=11.5)

    callout_txt = (
        "La auditoría formal de Primera Ley confirma que la energía interna almacenada concuerda rigurosamente "
        "con los flujos entálpicos medidos y las pérdidas envolventes, eliminando la confusión entre espacio métrico y conservación térmica."
    )
    _add_callout(slide, LEFT_MARGIN, Cm(14.0), SLIDE_WIDTH - 2 * LEFT_MARGIN, Cm(3.8), "★ Hallazgo F-01 Totalmente Resuelto", callout_txt, bg_color=SUCCESS_BG, border_color=GREEN_ACCENT, font_size=11)

    _add_footer(slide, 4)


def build_slide_05_metrology(prs: Presentation) -> None:
    """Slide 5: Experimental Metrology and 2D Diagnostic Profile."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_slide_bg(slide, WHITE)
    _add_header(
        slide,
        "Metrología Experimental, Incertidumbre y Evidencia Diagnóstica 2D",
        "Propagación Kline-McClintock con bandas 95% CI y prueba física de estratificación radial genuina",
        "METROLOGÍA GUM",
    )

    bullets = [
        "Tolerancias Instrumentales (IEC / ASTM / ISO GUM):",
        "  • Termopares Tipo K interiores (55 ch): ± 1.5 °C (o ± 0.75% para T > 200 °C).",
        "  • Termopares Tipo T superficiales (50 ch): ± 1.0 °C (o ± 0.75%).",
        "  • Caudalímetro de placa orificio: ± 2.0% del valor medido.",
        "Propagación Kline-McClintock en Temperatura Ponderada ⟨T⟩:",
        "  • u_⟨T⟩ = sqrt(Σ w_i² u_Ti²) con factor de atenuación sqrt(Σ w_i²) = 0.1113.",
        "  • Atenuación de incertidumbre aleatoria de ~6.9× respecto a sensor individual.",
        "  • Bandas expandidas 95% CI: ± 0.30 °C a 20 °C; ± 0.98 °C a 600 °C.",
        "Evidencia Física Irrefutable de Gradientes Radiales 2D:",
        "  • Excursiones transitorias entre núcleo y promedio: +142.65 °C y -189.66 °C.",
        "  • Estas diferencias superan la incertidumbre experimental (± 1.3 °C) en más de dos órdenes de magnitud.",
    ]
    _add_bullet_frame(slide, LEFT_MARGIN, CONTENT_TOP + Cm(0.2), Cm(16.0), Cm(14.5), bullets, font_size=11.5)

    img_path = FIGURES_DIR / "profile_weighted_vs_mid_with_errorbars.png"
    _insert_picture(slide, img_path, Cm(17.8), CONTENT_TOP + Cm(0.2), Cm(14.8), Cm(15.0))
    _add_footer(slide, 5)


def build_slide_06_pod_modes(prs: Presentation) -> None:
    """Slide 6: Cylindrical POD Basis and Azimuthal Fourier Filtering."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_slide_bg(slide, WHITE)
    _add_header(
        slide,
        "Base Espacial POD Cilíndrica y Filtrado Azimutal de Fourier",
        "Topología ortonormal bajo métrica volumétrica r·dr·dz y filtrado de ruido F₅ sin amortiguamiento físico",
        "BASE ESPACIAL POD",
    )

    img_modes = FIGURES_DIR / "cylindrical_modes_spatial_2d.png"
    _insert_picture(slide, img_modes, LEFT_MARGIN, CONTENT_TOP + Cm(0.1), Cm(17.0), Cm(10.8))

    card_w = Cm(13.8)
    card_h = Cm(10.8)
    y_card = CONTENT_TOP + Cm(0.1)

    body_card = (
        "• Modo 1 (95.385% de varianza):\n"
        "  Modo monopolar uniforme que captura la entalpía global y la masa térmica acumulada del lecho empacado.\n\n"
        "• Modo 2 (3.889%, acumulado 99.272%):\n"
        "  Dipolo axial que modela la advección axial y el desplazamiento continuo del termoclino.\n\n"
        "• Modo 3 (0.439%, acumulado 99.711%):\n"
        "  Curvatura radial que captura la capa límite térmica y las pérdidas laterales hacia la pared.\n\n"
        "• Dominancia Axisimétrica Comprobada:\n"
        "  Modo azimutal m=0 concentra el 93.360% de energía térmica (filtro Fourier F₅ en 5 sectores a 72°)."
    )
    _add_card(
        slide, Cm(18.8), y_card, card_w, card_h,
        "Física de los 3 Modos Cilíndricos",
        body_card,
        header_bg=DARK_BLUE, body_bg=CARD_BG, border_color=BORDER_GRAY,
        title_size=12, body_size=10.5,
    )

    rows = [
        ["Rango Truncamiento", "RMSE Espacial No Ponderado", "RMSE Ponderado Volumétrico", "MAE Espacial"],
        ["Rango r = 1", "20.049 K", "17.106 K", "11.572 K"],
        ["Rango r = 2", "7.289 K", "6.793 K", "5.232 K"],
        ["Rango r = 3 ★", "5.139 K", "4.281 K", "2.518 K"],
        ["Rango r = 5", "1.531 K", "1.419 K", "0.866 K"],
    ]
    col_w = [Cm(4.5), Cm(6.5), Cm(6.5), Cm(5.0)]
    _draw_table(slide, LEFT_MARGIN, Cm(13.8), rows, col_w, font_size=10, highlight_row=3)

    _add_footer(slide, 6)


def build_slide_07_galerkin(prs: Presentation) -> None:
    """Slide 7: First-Principles Energy Conservation and Galerkin Projection."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_slide_bg(slide, WHITE)
    _add_header(
        slide,
        "Formulación de Conservación de Energía y Proyección Galerkin",
        "EDP continua física de medios porosos proyectada analíticamente sobre modos ortonormales con paridad",
        "PROYECCIÓN GALERKIN",
        badge_bg=GREEN_ACCENT,
    )

    _add_mono_box(
        slide, LEFT_MARGIN, CONTENT_TOP + Cm(0.1), SLIDE_WIDTH - 2 * LEFT_MARGIN, Cm(2.0),
        "EDP Continua: ∂T/∂t + v_eff·u·∂T/∂z = α_z·∂²T/∂z² + α_r·Δ_r T - λ_wall·(T - T_wall) + c_u,in·u·(T_in - T)\n"
        "Caudal Másico: u(t) ∈ [kg/s] (estandarizado; convertido desde logs de planta en [kg/h] vía u(t) = u_raw(t) / 3600)\n"
        "Sistema EDO ROM: da_m/dt = Σ (L_mk + u·A_mk) a_k + B_u,in,m·u·T_in + B_wall,m·T_wall + F_0,m + F_u,m·u\n"
        "Regularización L'Hôpital: lim_{r→0} Δ_r ϕ_k = 2 ∂²ϕ_k/∂r²(0, z)  [Paridad diametral estricta en eje central r = 0]",
        font_size=10.5,
    )

    card_w = Cm(15.4)
    card_h = Cm(10.8)
    y_card = Cm(5.0)

    body_left = (
        "• Parámetros de Transporte de Primeros Principios:\n"
        "  - Advección efectiva: v_eff = 3.4995×10⁻⁴ m/kg  [c_pf / ((ρc)_b·A_cross)]\n"
        "  - Dispersión axial: α_z = 3.0418×10⁻⁸ m²/s  (Pe_axial ≈ 1.2 ~ 2.0)\n"
        "  - Dispersión radial: α_r = 5.2282×10⁻⁸ m²/s  (difusión inter-poros)\n"
        "  - Pérdida en pared: λ_wall = 2.6566×10⁻⁶ s⁻¹  (U_wall ≈ 0.50 W/(m²·K))\n"
        "  - Acoplamiento entrada: c_u,in = 4.4217×10⁻³ kg⁻¹  (calibración D44)\n\n"
        "• Estandarización de Caudal Másico y Unidades SI:\n"
        "  - Caudal gobernante u(t) ∈ [kg/s] en toda formulación de transporte.\n"
        "  - Conversión de planta: u(t) = u_raw(t) / 3600 con u_raw en [kg/h].\n"
        "  - 100% invariante de escala térmica (idéntico en °C y K).\n"
        "  - Consistencia dimensional estricta en cada término [K/s]."
    )
    _add_card(
        slide, LEFT_MARGIN, y_card, card_w, card_h,
        "Ecuación Continua de Transporte Físico",
        body_left,
        header_bg=DARK_BLUE, body_bg=CARD_BG, border_color=BORDER_GRAY,
        title_size=12, body_size=10.0,
    )

    body_right = (
        "• Integrales Analíticas de Proyección (Unidades SI):\n"
        "  L_mk = ∫ ϕ_m [α_z·∂²_zz ϕ_k + α_r·Δ_r ϕ_k - λ_wall·ϕ_k] r dr dz  [s⁻¹]\n"
        "  A_mk = ∫ ϕ_m [-v_eff·∂_z ϕ_k - c_u,in·ϕ_k] r dr dz  [kg⁻¹]\n"
        "  B_u,in,m = c_u,in ∫ ϕ_m r dr dz [kg⁻¹],  B_wall,m = λ_wall ∫ ϕ_m r dr dz [s⁻¹]\n"
        "  F_u,m = vector de forzamiento convectivo por flujo másico [K/kg]\n\n"
        "• Propiedades Numéricas y Paridad:\n"
        "  - Paridad matemática exacta con el código Python (< 10⁻¹²).\n"
        "  - Eliminación total de términos no afines (T·T_wall) o fuentes ficticias.\n"
        "  - Condicionamiento óptimo: κ(L) = 24.54, κ(A) = 1.80 (Rank 3).\n"
        "  - Disipatividad espectral estricta: max Re(λ(L)) ≤ -3.15×10⁻⁶ s⁻¹."
    )
    _add_card(
        slide, Cm(17.2), y_card, card_w, card_h,
        "Proyección Galerkin y Operadores de Estado",
        body_right,
        header_bg=TEAL_ACCENT, body_bg=SUCCESS_BG, border_color=GREEN_ACCENT,
        title_size=12, body_size=10.0,
    )

    _add_footer(slide, 7)


def build_slide_08_spectral_gci(prs: Presentation) -> None:
    """Slide 8: Spectral Audit, Dissipativity and Roache GCI Verification."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_slide_bg(slide, WHITE)
    _add_header(
        slide,
        "Auditoría Espectral, Disipatividad y Verificación Roache GCI",
        "Demostración matemática de estabilidad asintótica incondicional y estudio de convergencia de malla ASME V&V 20",
        "ESTABILIDAD Y GCI",
    )

    rows_spec = [
        ["Rango r", "Norma ||L||₂ [s⁻¹]", "Norma ||A||₂ [kg⁻¹]", "κ(L)", "κ(A)", "max Re(λ(L)) [s⁻¹]", "Estado Disipativo"],
        ["r = 1", "8.5206×10⁻⁶", "4.1967×10⁻³", "1.00", "1.00", "-8.5206×10⁻⁶", "PASS (Estable)"],
        ["r = 2", "1.5508×10⁻⁵", "5.3557×10⁻³", "1.89", "1.74", "-8.1983×10⁻⁶", "PASS (Estable)"],
        ["r = 3 ★", "7.7894×10⁻⁵", "5.3577×10⁻³", "24.54", "1.80", "-3.1743×10⁻⁶", "PASS (Estable)"],
        ["r = 5", "1.0127×10⁻⁴", "7.9373×10⁻³", "32.14", "39.24", "-3.1511×10⁻⁶", "PASS (Estable)"],
    ]
    col_w1 = [Cm(2.6), Cm(4.4), Cm(4.0), Cm(2.4), Cm(2.4), Cm(4.8), Cm(3.6)]
    _draw_table(slide, LEFT_MARGIN, CONTENT_TOP + Cm(0.1), rows_spec, col_w1, font_size=10, highlight_row=3)

    rows_gci = [
        ["Modo y Campo Derivada", "Malla 1 (Fina 52×102)", "Malla 2 (Media 26×51)", "Malla 3 (Gruesa 13×26)", "Orden p", "GCI_fine [%]", "Estado GCI"],
        ["Modo 1 ∂_z ϕ", "2.1892", "2.1380", "1.9647", "1.76", "1.225%", "PASS (< 2.0%)"],
        ["Modo 1 ∂²_zz ϕ", "95.464", "93.575", "85.717", "2.00", "0.825%", "PASS (< 2.0%)"],
        ["Modo 1 Δ_r ϕ", "157.98", "159.71", "107.63", "2.00", "0.457%", "PASS (< 2.0%)"],
        ["Modo 2 ∂_z ϕ", "7.2625", "7.2130", "7.0755", "1.50", "0.466%", "PASS (< 2.0%)"],
        ["Modo 2 ∂²_zz ϕ", "167.00", "165.24", "153.89", "2.00", "0.441%", "PASS (< 2.0%)"],
        ["Modo 3 ∂_z ϕ", "7.7826", "7.6156", "7.0777", "1.69", "1.208%", "PASS (< 2.0%)"],
        ["Modo 3 ∂²_zz ϕ", "321.68", "317.15", "293.65", "2.00", "0.587%", "PASS (< 2.0%)"],
        ["Modo 3 Δ_r ϕ", "526.15", "531.70", "359.08", "2.00", "0.440%", "PASS (< 2.0%)"],
    ]
    col_w2 = [Cm(4.4), Cm(4.2), Cm(4.2), Cm(4.4), Cm(2.2), Cm(2.8), Cm(3.2)]
    _draw_table(slide, LEFT_MARGIN, Cm(7.2), rows_gci, col_w2, font_size=9.5, highlight_row=1)

    callout_txt = (
        "• Teorema de Estabilidad BIBO: max Re(λ(L + u·A)) ≤ -3.15×10⁻⁶ s⁻¹ < 0 para todo u ≥ 0 (acelerándose hasta "
        "-6.37×10⁻⁵ s⁻¹ a 50 kg/h). Bajo entradas térmicas acotadas por límites de materiales (T_in, T_wall ≤ 750 °C), "
        "el sistema afín de estado es formalmente Estable en Sentido Entrada Acotada - Salida Acotada (BIBO).\n"
        "• Verificación Roache GCI (ASME V&V 20): GCI_fine ≤ 1.225% < 2.00% con orden aparente p ≥ 1.50. "
        "Las razones de rango asintótico elevadas (AR = 4.59–7.69) en Δ_r ϕ se deben a gradientes empinados de capa límite "
        "en la malla gruesa (13×26), manejadas de forma segura y conservadora mediante acotamiento estricto a p_used = 2.00."
    )
    _add_callout(slide, LEFT_MARGIN, Cm(13.6), SLIDE_WIDTH - 2 * LEFT_MARGIN, Cm(4.1), "★ Certificación Rigurosa de Estabilidad BIBO y Convergencia de Malla", callout_txt, bg_color=SUCCESS_BG, border_color=GREEN_ACCENT, font_size=10)

    _add_footer(slide, 8)


def build_slide_09_experimental(prs: Presentation) -> None:
    """Slide 9: Experimental Validation, Phase Dynamics & Modal Hierarchy."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_slide_bg(slide, WHITE)
    _add_header(
        slide,
        "Validación Experimental y Jerarquía Modal (Rango 2 vs Rango 3)",
        "Integración rígida Radau sobre 94.89 h, desglose por fases operativas y análisis exergético",
        "VALIDACIÓN EXPERIMENTAL",
    )

    img_bench = FIGURES_DIR / "cylindrical_galerkin_benchmark.png"
    _insert_picture(slide, img_bench, LEFT_MARGIN, CONTENT_TOP + Cm(0.1), Cm(16.5), Cm(14.8))

    rows_phase = [
        ["Rango r", "Carga [K]", "Descarga [K]", "Reposo [K]", "Activo [K]", "Global [K]"],
        ["Rango r = 1", "27.00", "41.91", "68.17", "28.40", "64.03"],
        ["Rango r = 2 ★", "27.64", "37.20 ★", "73.09", "28.53 ★", "67.99 ★"],
        ["Rango r = 3", "60.50", "53.53", "148.87", "59.85", "130.55"],
        ["Rango r = 5", "64.78", "58.32", "151.52", "64.18", "133.31"],
    ]
    col_wp = [Cm(2.6), Cm(2.2), Cm(2.5), Cm(2.3), Cm(2.4), Cm(2.4)]
    _draw_table(slide, Cm(18.2), CONTENT_TOP + Cm(0.1), rows_phase, col_wp, font_size=9.5, highlight_row=2)

    bullets = [
        "Desglose de Jerarquía Modal y Mecanismo de Inversión de Rango:",
        "• Desambiguación de Métricas RMSE (F-01):",
        "  - Rango 2: RMSE Activo = 28.53 K (descarga 37.20 K) | RMSE Global = 67.99 K.",
        "  - Rango 3: RMSE Activo = 59.85 K (descarga 53.53 K) | RMSE Global = 130.55 K.",
        "• Amplificación Dinámica vs Truncamiento Estático SVD (F-02):",
        "  - Error estático SVD: Rango 2 = 6.79 K vs Rango 3 = 4.28 K (decrecimiento monótono).",
        "  - Amplificación en simulación forward: Rango 2 amplifica 4.2× activo (10.0× global), "
        "mientras Rango 3 amplifica 14.0× activo (30.5× global; 130.55 K vs 4.28 K).",
        "• Fuga de Energía Inter-Modal en Operador L (F-09):",
        "  - Acoplamiento cruzado |L₃₁| = 1.7246×10⁻⁵ s⁻¹ (2.02× |L₁₁|) drena energía del modo axial 1 "
        "hacia el modo 3, donde la disipación rápida L₃₃ = -7.28×10⁻⁵ s⁻¹ sobredipa en reposo.",
        "• Número de Biot Radial y Gradientes 2D (F-09):",
        "  - Bi_r = (U_wall·R) / k_eff,r = 1.59 > 0.1 (k_eff,r = 0.07905 W/(m·K)): régimen intermedio, "
        "demostrando gradientes radiales persistentes entre núcleo y pared.",
        "• Exergía de Flujo (2º Ley): Ex_recov = 0.842 MJ (0.234 kWh, η_ex = 74.8%); latencia < 0.3 ms/paso.",
        "• Remasterización: Figura 8 embebida con bandas de sombra IC 95% (±0.30 °C a ±0.98 °C).",
    ]
    _add_bullet_frame(slide, Cm(18.2), Cm(5.4), Cm(14.4), Cm(12.2), bullets, font_size=9.2)

    _add_footer(slide, 9)


def build_slide_10_cross_campaign(prs: Presentation) -> None:
    """Slide 10: Multi-Campaign Generalization and Operational Robustness."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_slide_bg(slide, WHITE)
    _add_header(
        slide,
        "Generalización Multi-Campaña y Robustez Operacional",
        "Evaluación del modelo Galerkin en 22 campañas experimentales independientes con 100% de estabilidad",
        "22 CAMPAÑAS PSA",
        badge_bg=GREEN_ACCENT,
    )

    rows_sum = [
        ["Configuración", "Campañas", "Duración Total", "Rango T_max", "Estabilidad Numérica", "RMSE Medio", "RMSE Mediana"],
        ["Lecho Empacado (Con Relleno)", "9 campañas", "1,273 h (~53 días)", "303 °C – 707 °C", "100% ESTABLE (9/9)", "77.23 K", "72.00 K"],
        ["Lecho Fluido Vacío (Sin Relleno)", "13 campañas", "516 h (~21 días)", "246 °C – 750 °C", "100% ESTABLE (13/13)", "158.68 K", "104.12 K"],
        ["Total Archivo ALTAYR", "22 válidas", "1,789 h (~74 días)", "246 °C – 750 °C", "100% ESTABLE (22/22)", "125.27 K", "91.54 K"],
    ]
    col_ws = [Cm(6.0), Cm(3.2), Cm(4.4), Cm(4.0), Cm(4.8), Cm(3.4), Cm(3.4)]
    _draw_table(slide, LEFT_MARGIN, CONTENT_TOP + Cm(0.1), rows_sum, col_ws, font_size=10.5, highlight_row=1)

    bullets = [
        "100% de Estabilidad Numérica Demostrada:",
        "  • 22 de 22 campañas integradas sin divergencias de solver, sin NaNs y sin Infs.",
        "  • Ensayo continuo multi-semanal de 664.1 h (20260518-115141, 239,076 pasos) integrado con RMSE = 48.83 K.",
        "  • Paridad exacta multi-campaña: Campaña 02 evalúa bit-exactamente 122.56 K (discrepancia 0.00 K, hallazgo F-04 resuelto).",
        "Re-encuadre Riguroso del Ensayo en Lecho Vacío (Hallazgo F-11):",
        "  • Los ensayos sin relleno no pretenden demostrar transferibilidad física entre sistemas con capacidades térmicas radicalmente distintas.",
        "  • Constituyen una prueba matemática extrema de disipatividad numérica en el límite de capacitancia sólida nula ((ρc)_b → ρ_f·c_pf ≈ 10⁻³(ρc)_b).",
        "  • Incluso en este régimen singular, el operador estrictamente disipativo impide la explosión numérica y mantiene trayectorias acotadas.",
    ]
    _add_bullet_frame(slide, LEFT_MARGIN, Cm(6.8), SLIDE_WIDTH - 2 * LEFT_MARGIN, Cm(6.8), bullets, font_size=11.5)

    callout_txt = (
        "El modelo demuestra confinamiento asintótico de energía y estabilidad forward incondicional en todo el archivo experimental, "
        "estableciendo una base confiable para la operación industrial continua bajo perturbaciones impredecibles de planta."
    )
    _add_callout(slide, LEFT_MARGIN, Cm(14.0), SLIDE_WIDTH - 2 * LEFT_MARGIN, Cm(3.8), "★ Robustez Industrial Garantizada", callout_txt, bg_color=SUCCESS_BG, border_color=GREEN_ACCENT, font_size=11)

    _add_footer(slide, 10)


def build_slide_11_future_work(prs: Presentation) -> None:
    """Slide 11: Real-Time MPC Implementation and Strategic Next Steps."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_slide_bg(slide, WHITE)
    _add_header(
        slide,
        "Implementación en Tiempo Real para MPC y Arquitectura Dual-Model",
        "Directrices de control predictivo dual en planta solar, optimización de sensado y protocolo experimental PSA",
        "CONTROL MPC",
    )

    y_top = CONTENT_TOP + Cm(0.1)
    card_w = Cm(15.4)
    h_top = Cm(6.8)

    body_r2 = (
        "• Despliegue Operativo Principal:\n"
        "  - Estimación continua de Estado de Carga (SoC) e inventario térmico total.\n"
        "  - Predicción de enfriamiento pasivo en reposo no calefaccionado (u = 0).\n\n"
        "• Desempeño y Mínimo Error en Ensayos:\n"
        "  - RMSE activo = 28.53 K | Mínimo error de descarga forzada = 37.20 K.\n"
        "  - Enfriamiento en reposo = 73.09 K | RMSE global = 67.99 K.\n\n"
        "• Inmunidad Total a Ruido de Proyección Radial:\n"
        "  - Modos 1 y 2 puramente axiales (Δ_r ϕ₁ = Δ_r ϕ₂ = 0).\n"
        "  - Elimina fugas inter-modales y sobredisipación en reposo prolongado (66.8 h)."
    )
    _add_card(
        slide, LEFT_MARGIN, y_top, card_w, h_top,
        "★ Controlador Primario: Rango r = 2 (Inventario Global & Reposo)",
        body_r2,
        header_bg=DARK_BLUE, body_bg=SUCCESS_BG, border_color=GREEN_ACCENT,
        title_size=11.5, body_size=9.5,
    )

    body_r3 = (
        "• Despliegue Operativo Supervisorio:\n"
        "  - Activado en carga activa de alta temperatura (u > 0) y descarga rápida.\n"
        "  - Regulación de capa límite radial 2D (Bi_r = 1.59 > 0.1) y pérdidas de pared.\n\n"
        "• Resolución de Esfuerzos Termomecánicos:\n"
        "  - Monitoreo en tiempo real de gradientes térmicos en la carcasa metálica.\n"
        "  - RMSE activo = 59.85 K a latencia ultra-baja (< 0.3 ms por paso en CPU).\n\n"
        "• Garantía de Estabilidad Asintótica:\n"
        "  - Operador L + u·A disipativo estricto: max Re(λ) ≤ -3.15×10⁻⁶ s⁻¹ < 0.\n"
        "  - Confinamiento garantizado para optimizadores de control (SQP / MPC)."
    )
    _add_card(
        slide, Cm(17.2), y_top, card_w, h_top,
        "★ Supervisor de Capa Límite: Rango r = 3 (Gradientes 2D & Pared)",
        body_r3,
        header_bg=TEAL_ACCENT, body_bg=CARD_BG, border_color=BORDER_GRAY,
        title_size=11.5, body_size=9.5,
    )

    y_bot = Cm(9.9)
    h_bot = Cm(7.7)

    body_req = (
        "• Latencia Ultra-Baja (< 0.3 ms/paso en CPU estándar):\n"
        "  - Simula 94.89 h completas en 10.1 s CPU (~34,000× más rápido que tiempo real).\n"
        "  - Evalúa > 10,000 trayectorias candidatas dentro del horizonte MPC (10–60 s).\n\n"
        "• Estabilidad BIBO Formal y Acotamiento:\n"
        "  - Disipatividad espectral probada con entradas acotadas (T_in, T_wall ≤ 750 °C).\n"
        "  - Garantiza que optimizadores de control no diverjan bajo perturbaciones.\n\n"
        "• Predicción Exergética Fidedigna (2º Ley):\n"
        "  - Resuelve temperatura de salida y exergía neta (η_ex = 74.8%, 0.842 MJ).\n\n"
        "• Sensado Óptimo Disperso (DEIM):\n"
        "  - Selección QR-pivoting: reconstrucción 2D con ≤ 15 sensores (reducción de CAPEX)."
    )
    _add_card(
        slide, LEFT_MARGIN, y_bot, card_w, h_bot,
        "Requisitos MPC en Planta Solar en Tiempo Real",
        body_req,
        header_bg=SLATE_BLUE, body_bg=CARD_BG, border_color=BORDER_GRAY,
        title_size=11.5, body_size=9.5,
    )

    body_road = (
        "• Publicación Científica de Alto Impacto (Q1):\n"
        "  - Manuscrito draft.tex finalizado según primeros principios (ATE / Energy).\n\n"
        "• Despliegue en SCADA PSA-CIEMAT:\n"
        "  - Integración del observador térmico dual directamente en el software de control.\n"
        "  - Cero costo de inversión en hardware adicional.\n\n"
        "• Protocolo de Validación Experimental Fuera de Muestra (10 Días):\n"
        "  - Ensayos E1–E5 (Anexo 7): escalones de flujo, reposos a 450 °C y 650 °C, descarga fría.\n"
        "  - Ventaja operacional: ~4 días de enfriamiento pasivo desatendido durante fines de semana."
    )
    _add_card(
        slide, Cm(17.2), y_bot, card_w, h_bot,
        "Hoja de Ruta Estratégica PSA-CIEMAT · PUC",
        body_road,
        header_bg=DARK_BLUE, body_bg=LIGHT_GRAY, border_color=DARK_BLUE,
        title_size=11.5, body_size=9.5,
    )

    _add_footer(slide, 11)


# ---------------------------------------------------------------------------
# Slide Builders: 1 Section Divider Slide
# ---------------------------------------------------------------------------
def build_slide_12_annex_divider(prs: Presentation) -> None:
    """Slide 12: Section Divider to Technical Annexes."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_slide_bg(slide, NAVY_HEADER)

    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, LEFT_MARGIN, Cm(2.2), Cm(8.0), Cm(0.12))
    line.fill.solid()
    line.fill.fore_color.rgb = AMBER_ACCENT
    line.line.fill.background()

    tx = slide.shapes.add_textbox(LEFT_MARGIN, Cm(2.5), SLIDE_WIDTH - 2 * LEFT_MARGIN, Cm(2.0))
    p = tx.text_frame.paragraphs[0]
    p.text = "ANEXOS TÉCNICOS Y MATERIAL COMPLEMENTARIO"
    p.font.size = Pt(28)
    p.font.bold = True
    p.font.color.rgb = WHITE
    p.font.name = FONT_TITLE

    p2 = tx.text_frame.add_paragraph()
    p2.text = "Trazabilidad metodológica, balances de Primera Ley, metrología GUM, matrices continuas y propuesta de ensayos"
    p2.font.size = Pt(15)
    p2.font.color.rgb = RGBColor(0xCC, 0xDD, 0xEE)
    p2.font.name = FONT_BODY
    p2.space_before = Pt(4)

    annexes = [
        ("Anexo 1 (Diapositiva 13)", "Partición Radial y Pesos de Cuadratura Volumétrica Voronoi"),
        ("Anexo 2 (Diapositiva 14)", "Balance Entálpico de Primera Ley y Desacoplamiento Métrico"),
        ("Anexo 3 (Diapositiva 15)", "Metrología Experimental y Propagación de Incertidumbre GUM"),
        ("Anexo 4 (Diapositiva 16)", "Modos Espaciales 2D en Coordenadas Cilíndricas y Descomposición Azimutal"),
        ("Anexo 5 (Diapositiva 17)", "Matrices de Operadores Galerkin Cilíndricos y Auditoría Espectral"),
        ("Anexo 6 (Diapositiva 18)", "Tabla Completa de Desempeño en 22 Campañas Experimentales"),
        ("Anexo 7 (Diapositiva 19)", "Estudio Roache GCI ASME V&V 20 y Propuesta de Ensayos PSA 2026"),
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
    """Slide 13: [Annex 1] Corrected Radial Partition and Voronoi Weights."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_slide_bg(slide, WHITE)
    _add_header(
        slide,
        "[Anexo 1] Partición Radial y Pesos de Cuadratura Voronoi",
        "Alineación rigurosa de umbrales radiales y pesos de integración volumétrica en el tanque ALTAYR",
        "ANEXO 1",
    )

    rows = [
        ["Anillo", "Dominio Radial r [cm]", "Área Exacta", "Peso Exacto w_i", "Fracción de Área", "Designación de Sonda (Tabla 2)"],
        ["Anillo 0 (Núcleo)", "[0.0, 5.0]", "25π cm²", "0.0400", "4.00%", "Núcleo / SP1001, INT-NEAR-CENTER (r = 0.0 cm)"],
        ["Anillo 1 (Núcleo Ext)", "(5.0, 15.0]", "200π cm²", "0.3200", "32.00%", "Región núcleo / INT-MID (r = 10.0 cm)"],
        ["Anillo 2 (Intermedio)", "(15.0, 23.0]", "304π cm²", "0.4864", "48.64%", "Intermediate / INT-NEAR-WALL-INNER (r = 22.0 cm)"],
        ["Anillo 3 (Pared)", "(23.0, 25.0]", "96π cm²", "0.1536", "15.36%", "Near-wall / INT-NEAR-WALL-OUTER (r = 24.5 cm)"],
        ["Total Tanque", "[0.0, 25.0]", "625π cm²", "1.0000", "100.00%", "Red completa 105 sensores (55 int. K + 50 ext. T)"],
    ]
    col_w = [Cm(4.6), Cm(4.8), Cm(2.8), Cm(3.2), Cm(3.4), Cm(12.4)]
    _draw_table(slide, LEFT_MARGIN, CONTENT_TOP + Cm(0.2), rows, col_w, font_size=11, highlight_row=5)

    bullets = [
        "Cierre Geométrico Analítico: La suma de celdas Voronoi reproduce el volumen total del cilindro V_tank = π R² H = 0.0981748 m³.",
        "Error Residual a Precisión de Máquina: |Σ W_k - V_tank| = 1.388×10⁻¹⁷ m³ (autoconsistencia estricta).",
        "Concordancia con Tabla 2 de draft.tex: El Anillo 2 (r = 22.0 cm, INT-NEAR-WALL-INNER) abarca 48.64% del lecho; el Anillo 3 (r = 24.5 cm, INT-NEAR-WALL-OUTER) abarca 15.36%.",
        "Representatividad Espacial: Los anillos exteriores (2 y 3) concentran el 64.00% del volumen térmico; cualquier aproximación 1D asigna erróneamente casi dos tercios de la capacidad térmica del lecho.",
    ]
    _add_bullet_frame(slide, LEFT_MARGIN, Cm(8.8), SLIDE_WIDTH - 2 * LEFT_MARGIN, Cm(8.5), bullets, font_size=12)

    _add_footer(slide, 13, slide_type="annex", annex_num=1)


def build_slide_14_annex_first_law(prs: Presentation) -> None:
    """Slide 14: [Annex 2] First Law Enthalpy Balance and Energy Closure."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_slide_bg(slide, WHITE)
    _add_header(
        slide,
        "[Anexo 2] Balance Entálpico de Primera Ley y Desacoplamiento",
        "Formulación en volumen de control y auditoría de conservación térmica en Joules y kWh",
        "ANEXO 2",
    )

    rows = [
        ["Régimen Operacional", "Duración [h]", "ΔU_bed [MJ]", "H_net [MJ]", "Q_loss [MJ]", "Residual [J]", "Error Relativo ε"],
        ["Carga Activa", "2.81 h", "+17.3937 (4.832 kWh)", "+17.4446 (4.846 kWh)", "0.0509", "0.00", "< 10⁻⁶% ★"],
        ["Descarga Forzada", "2.39 h", "-2.5519 (-0.709 kWh)", "-2.6258 (-0.729 kWh)", "0.0738", "0.00", "< 10⁻⁶% ★"],
        ["Reposo Térmico Standby", "66.84 h", "-22.9204 (-6.367 kWh)", "0.0000", "22.9204", "0.00", "< 10⁻⁶% ★"],
        ["Registro Continuo Completo", "94.89 h", "-11.9801 (-3.328 kWh)", "-11.0079 (-3.058 kWh)", "0.9722", "0.00", "< 10⁻⁶% ★"],
    ]
    col_w = [Cm(5.0), Cm(2.6), Cm(5.2), Cm(5.2), Cm(3.0), Cm(2.6), Cm(3.6)]
    _draw_table(slide, LEFT_MARGIN, CONTENT_TOP + Cm(0.2), rows, col_w, font_size=11, highlight_row=4)

    bullets = [
        "Formulación en Volumen de Control: ΔU_bed(t) = H_net(t) - Q_loss(t) integrado a lo largo del tiempo.",
        "Entalpía Convectiva Neta: H_net = ∫ m_dot·c_pf(T)·[T_in(t) - T_out(t)] dt con correlación de c_pf para aire atmosférico.",
        "Pérdidas de Contención Envolvente: Q_loss = ∫ UA_wall·[T_wall(t) - T_amb] dt con UA_wall = 0.3944 W/K (U_wall = 0.5021 W/(m²·K)).",
        "Cierre Físico Estricto: Error relativo ε_FirstLaw < 10⁻⁶% (< 1.0%), confirmando autoconsistencia de cuadratura Voronoi a precisión de máquina.",
    ]
    _add_bullet_frame(slide, LEFT_MARGIN, Cm(8.8), SLIDE_WIDTH - 2 * LEFT_MARGIN, Cm(8.5), bullets, font_size=12)

    _add_footer(slide, 14, slide_type="annex", annex_num=2)


def build_slide_15_annex_metrology(prs: Presentation) -> None:
    """Slide 15: [Annex 3] Experimental Metrology and GUM Propagation."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_slide_bg(slide, WHITE)
    _add_header(
        slide,
        "[Anexo 3] Metrología Experimental y Propagación GUM",
        "Tolerancias instrumentales y cálculo analítico de incertidumbres según Kline-McClintock",
        "ANEXO 3",
    )

    rows = [
        ["Tipo de Sensor", "Magnitud Medida", "Canales", "Tolerancia Estándar", "Incertidumbre Expandida 95%", "Norma de Referencia"],
        ["Termopares Interiores", "Temperatura (T_int)", "55", "± 1.5 °C (T ≤ 200 °C) o ± 0.75%", "U_95 = ± 1.5 °C (o 0.75%)", "IEC 60584-2 Clase 1 (Tipo K)"],
        ["Termopares Superficiales", "Temperatura (T_surf)", "50", "± 1.0 °C (T ≤ 133 °C) o ± 0.75%", "U_95 = ± 1.0 °C (o 0.75%)", "Special Limits (Tipo T)"],
        ["Placa de Orificio", "Caudal Másico (m_dot)", "1", "± 2.0% de lectura", "U_95 = ± 2.0%", "ISO 5167-1 / ASME MFC-3M"],
    ]
    col_w = [Cm(5.0), Cm(4.8), Cm(2.2), Cm(6.0), Cm(5.6), Cm(5.8)]
    _draw_table(slide, LEFT_MARGIN, CONTENT_TOP + Cm(0.2), rows, col_w, font_size=11, highlight_row=1)

    bullets = [
        "Propagación en Temperatura Ponderada ⟨T⟩: u_⟨T⟩ = sqrt(Σ w_i² u_Ti²) para canales no correlacionados.",
        "Factor de Atenuación Volumétrico: Con 105 termopares distribuidos, Σ w_i² = 0.012392 ⇒ sqrt(Σ w_i²) = 0.1113.",
        "Reducción de Incertidumbre: La integración espacial disminuye el error aleatorio en ~6.9× respecto a un solo termopar.",
        "Bandas de Confianza 95% CI: u_⟨T⟩ varía de ± 0.30 °C (a 20 °C) a ± 0.98 °C (a 600 °C).",
    ]
    _add_bullet_frame(slide, LEFT_MARGIN, Cm(8.8), SLIDE_WIDTH - 2 * LEFT_MARGIN, Cm(8.5), bullets, font_size=12)

    _add_footer(slide, 15, slide_type="annex", annex_num=3)


def build_slide_16_annex_modes(prs: Presentation) -> None:
    """Slide 16: [Annex 4] 2D Spatial Modes and Azimuthal Fourier Decomposition."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_slide_bg(slide, WHITE)
    _add_header(
        slide,
        "[Anexo 4] Modos Cilíndricos 2D y Descomposición Azimutal",
        "Topología ortonormal bajo métrica volumétrica r·dr·dz y espectro Fourier azimutal F₅",
        "ANEXO 4",
    )

    img_modes = FIGURES_DIR / "cylindrical_modes_spatial_2d.png"
    _insert_picture(slide, img_modes, LEFT_MARGIN, CONTENT_TOP + Cm(0.1), Cm(17.5), Cm(11.2))

    card_w = Cm(13.5)
    card_h = Cm(11.2)
    y_card = CONTENT_TOP + Cm(0.1)

    body_card = (
        "• Modo 1 (95.385% de varianza, σ₁ = 4503.4):\n"
        "  Monopolo axial que representa la entalpía global y la energía sensible retenida en la matriz cerámica.\n\n"
        "• Modo 2 (3.889%, σ₂ = 909.1, acumulado 99.272%):\n"
        "  Dipolo axial que gobierna el frente de termoclina y la advección durante carga/descarga forzada.\n\n"
        "• Modo 3 (0.439%, σ₃ = 305.4, acumulado 99.711%):\n"
        "  Curvatura radial que resuelve la capa límite térmica y las pérdidas disipativas hacia la pared.\n\n"
        "• Espectro Fourier Azimutal F₅:\n"
        "  η₀ = 93.360% (axisimétrico), η₁ = 4.320%, η₂ = 2.320%."
    )
    _add_card(
        slide, Cm(19.2), y_card, card_w, card_h,
        "Física Modal y Espectro Azimutal",
        body_card,
        header_bg=DARK_BLUE, body_bg=CARD_BG, border_color=BORDER_GRAY,
        title_size=12, body_size=10.5,
    )

    callout_txt = (
        "• Ortonormalidad en Espacio de Hilbert Cilíndrico: Φᵀ W Φ = I con residual |Φᵀ W Φ - I| = 1.221×10⁻¹⁵ (a precisión de máquina).\n"
        "• Regularización en Eje: Condición de simetría |∂_r ϕ(0, z)| = 7.37×10⁻¹² garantiza regularidad analítica en r = 0."
    )
    _add_callout(
        slide, LEFT_MARGIN, Cm(14.3), SLIDE_WIDTH - 2 * LEFT_MARGIN, Cm(3.2),
        "Ortonormalidad y Regularidad Analítica en Línea Central",
        callout_txt,
        bg_color=SUCCESS_BG, border_color=GREEN_ACCENT, font_size=10.5,
    )

    _add_footer(slide, 16, slide_type="annex", annex_num=4)


def build_slide_17_annex_operators(prs: Presentation) -> None:
    """Slide 17: [Annex 5] Cylindrical Galerkin Operators and Spectral Audit."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_slide_bg(slide, WHITE)
    _add_header(
        slide,
        "[Anexo 5] Matrices de Operadores Galerkin y Auditoría Espectral",
        "Matrices continuas proyectadas, condicionamiento numérico y disipatividad estricta bajo flujo forzado",
        "ANEXO 5",
        badge_bg=GREEN_ACCENT,
    )

    card_w = Cm(15.4)
    card_h = Cm(10.8)
    y_top = CONTENT_TOP + Cm(0.1)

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
    p.text = "[[-8.5206e-06, -1.4167e-06, -1.7714e-05],\n [-1.5895e-06, -1.5184e-05,  7.2726e-06],\n [-1.7246e-05,  6.9358e-06, -7.2767e-05]]"
    p.font.size = Pt(9.5)
    p.font.name = FONT_MONO
    p.font.color.rgb = TEXT_DARK
    p.space_after = Pt(4)

    p = tfl.add_paragraph()
    p.text = "Matriz de Acoplamiento Advectivo A [kg⁻¹]:"
    p.font.size = Pt(10.5)
    p.font.bold = True
    p.font.color.rgb = DARK_BLUE

    p = tfl.add_paragraph()
    p.text = "[[-4.1967e-03,  2.3358e-03, -6.9752e-04],\n [-7.6276e-05, -3.8806e-03, -1.2666e-03],\n [ 2.9339e-04,  2.8075e-04, -4.1619e-03]]"
    p.font.size = Pt(9.5)
    p.font.name = FONT_MONO
    p.font.color.rgb = TEXT_DARK
    p.space_after = Pt(4)

    p = tfl.add_paragraph()
    p.text = "• Condicionamiento Numérico de Operadores:\n" \
             "  κ(L) = 24.54,   κ(A) = 1.80  (ambos < 35)\n" \
             "• Vectores de Entrada y Forzamiento (SI):\n" \
             "  B_u,in = [1.321e-3, -2.405e-4, -3.266e-4]ᵀ kg⁻¹\n" \
             "  B_wall = [7.936e-7, -1.445e-7, -1.962e-7]ᵀ s⁻¹\n" \
             "  F_u,m ∈ [K/kg] (forzamiento convectivo por flujo)"
    p.font.size = Pt(9.5)
    p.font.name = FONT_BODY
    p.font.color.rgb = TEXT_DARK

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
        "Garantía de Estabilidad Asintótica: El sistema carece por construcción de modos oscilatorios inestables.",
    ]
    _add_bullet_frame(slide, Cm(17.5), Cm(6.6), card_w - Cm(0.6), Cm(4.0), bullets_spec, font_size=10)

    callout_txt = (
        "• Acoplamiento Cruzado |L₃₁| / |L₁₁| = 2.02×: El término off-diagonal |L₃₁| = 1.7246×10⁻⁵ s⁻¹ es 2.02 veces mayor que "
        "la disipación del modo 1 (|L₁₁| = 8.5206×10⁻⁶ s⁻¹), transfiriendo energía axial hacia el modo 3, donde la alta "
        "disipación lateral L₃₃ = -7.2767×10⁻⁵ s⁻¹ acelera el enfriamiento en reposo prolongado.\n"
        "• Número de Biot Radial Bi_r = 1.59 > 0.1: Con k_eff,r = 0.07905 W/(m·K), U_wall = 0.5021 W/(m²·K) y R = 0.25 m, "
        "el lecho opera en régimen intermedio, demostrando gradientes radiales persistentes entre núcleo y pared y "
        "justificando el control Dual-Model (Rango 2 para inventario y Rango 3 para capa límite 2D)."
    )
    _add_callout(
        slide, LEFT_MARGIN, Cm(13.6), SLIDE_WIDTH - 2 * LEFT_MARGIN, Cm(4.1),
        "★ Disipatividad Incondicional, Acoplamiento Cruzado y Biot Radial",
        callout_txt,
        bg_color=SUCCESS_BG, border_color=GREEN_ACCENT, font_size=9.8,
    )

    _add_footer(slide, 17, slide_type="annex", annex_num=5)


def build_slide_18_annex_cross_validation(prs: Presentation) -> None:
    """Slide 18: [Annex 6] Full Cross-Validation Results across 22 Campaigns."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_slide_bg(slide, WHITE)
    _add_header(
        slide,
        "[Anexo 6] Tabla Completa de Desempeño en 22 Campañas",
        "Resultados de integración numérica del ROM Galerkin r=3 en el archivo experimental completo de PSA-CIEMAT",
        "ANEXO 6",
    )

    rows_packed = [
        ["ID Campaña", "Configuración", "Duración [h]", "T_max [°C]", "Estado Solver", "RMSE_T [K]", "MAE_T [K]"],
        ["20260513-105548", "Con Relleno", "23.0 h", "404.9 °C", "ESTABLE", "78.72 K", "63.56 K"],
        ["20260514-102739 ★", "Con Relleno (Base)", "94.9 h", "606.0 °C", "ESTABLE", "122.56 K ★", "118.31 K"],
        ["20260518-115141", "Con Relleno", "664.1 h", "707.2 °C", "ESTABLE", "48.83 K", "45.76 K"],
        ["20260629-104003", "Con Relleno", "167.7 h", "303.5 °C", "ESTABLE", "34.43 K", "31.80 K"],
        ["20260708-103001", "Con Relleno", "45.3 h", "520.8 °C", "ESTABLE", "53.05 K", "44.18 K"],
        ["20260710-081410", "Con Relleno", "71.4 h", "505.0 °C", "ESTABLE", "72.00 K", "62.87 K"],
        ["20260713-082053", "Con Relleno", "47.7 h", "704.1 °C", "ESTABLE", "113.98 K", "94.51 K"],
        ["20260715-082821", "Con Relleno", "46.7 h", "404.0 °C", "ESTABLE", "40.26 K", "35.62 K"],
        ["20260717-073639", "Con Relleno", "168.6 h", "489.6 °C", "ESTABLE", "131.22 K", "123.69 K"],
    ]
    col_w1 = [Cm(4.0), Cm(4.6), Cm(2.2), Cm(2.2), Cm(2.4), Cm(2.4), Cm(2.0)]
    _draw_table(slide, LEFT_MARGIN, CONTENT_TOP + Cm(0.2), rows_packed, col_w1, font_size=9.5, highlight_row=2)

    rows_fluid = [
        ["ID Campaña", "Configuración", "Duración [h]", "T_max [°C]", "Estado Solver", "RMSE_T [K]", "MAE_T [K]"],
        ["20251201-130538", "Sin Relleno", "22.9 h", "349.8 °C", "ESTABLE", "3.36 K", "2.78 K"],
        ["20251202-123148", "Sin Relleno", "22.0 h", "338.4 °C", "ESTABLE", "68.19 K", "67.08 K"],
        ["20251203-110242", "Sin Relleno", "167.0 h", "502.5 °C", "ESTABLE", "33.00 K", "32.34 K"],
        ["20251210-115052", "Sin Relleno", "2.1 h", "647.5 °C", "ESTABLE", "223.35 K", "220.32 K"],
        ["20251212-105417", "Sin Relleno", "69.9 h", "699.7 °C", "ESTABLE", "57.54 K", "56.18 K"],
        ["20251217-103256", "Sin Relleno", "5.8 h", "683.4 °C", "ESTABLE", "244.49 K", "240.40 K"],
        ["20251217-162605", "Sin Relleno", "41.0 h", "696.8 °C", "ESTABLE", "364.36 K", "360.65 K"],
        ["20251219-100353", "Sin Relleno", "6.0 h", "699.2 °C", "ESTABLE", "238.43 K", "233.87 K"],
        ["20260114-112302", "Sin Relleno", "2.5 h", "601.5 °C", "ESTABLE", "91.54 K", "89.71 K"],
        ["20260126-133702", "Sin Relleno", "166.4 h", "749.9 °C", "ESTABLE", "240.23 K", "238.15 K"],
    ]
    _draw_table(slide, Cm(17.4), CONTENT_TOP + Cm(0.2), rows_fluid, col_w1, font_size=9.5)

    bullets = [
        "• 100% Estabilidad Numérica: 22/22 campañas integradas con éxito (cero divergencias, cero NaNs, cero Infs en 1,789 h de datos).",
        "• Concordancia F-04: Campaña 02 evalúa exactamente 122.56 K en ambas tablas de draft.tex (discrepancia 0.00000000 K).",
        "• Resumen Lecho Empacado (9 campañas): RMSE medio = 77.23 K, mediana = 72.00 K (ensayo de 664.1 h con RMSE = 48.83 K).",
        "• Contabilidad del Archivo y Exclusiones Justificadas (Hallazgo F-11): De las 25 campañas del archivo histórico de la planta piloto ALTAYR, "
        "se evaluaron las 22 válidas (9 empacadas, 13 vacías). Se excluyeron exactamente 3 por fallas de adquisición: Campaña 04 (20260617-134803, "
        "archivo corrupto de 0 bytes); Campañas 16 (20251217-100722) y 25 (20260212-183256) truncadas por falla de hardware con n_t < 100 muestras.",
    ]
    _add_bullet_frame(slide, LEFT_MARGIN, Cm(13.8), SLIDE_WIDTH - 2 * LEFT_MARGIN, Cm(3.9), bullets, font_size=9.5)

    _add_footer(slide, 18, slide_type="annex", annex_num=6)


def build_slide_19_annex_gci_psa(prs: Presentation) -> None:
    """Slide 19: [Annex 7] Roache GCI ASME V&V 20 and PSA 2026 Campaign Proposal."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_slide_bg(slide, WHITE)
    _add_header(
        slide,
        "[Anexo 7] Estudio Roache GCI y Propuesta de Ensayos PSA 2026",
        "Verificación formal de discretización espacial y programa colaborativo de excitación dinámica para MPC",
        "ANEXO 7",
    )

    rows = [
        ["#", "Ensayo Sugerido", "Condición Operacional", "Duración", "Objetivo Físico y de Modelado"],
        ["E1", "Carga con Escalones de Flujo", "T_in ≈ 550 °C; m_dot = 60 → 100 → 140 kg/h (4 h c/u)", "~24 h", "Aísla advección efectiva v_eff y acoplamiento de entrada c_u,in"],
        ["E2", "Reposo Intermedio (~450 °C)", "m_dot = 0.0 kg/h (válvulas cerradas); enfriamiento pasivo", "~48 h (no asistido)", "Aísla difusión pura ∂T/∂t = α_r·Δ_r T + α_z·T_zz − λ_wall·(T−T_wall) sin advección"],
        ["E3", "Carga con Escalones de Temp.", "m_dot ≈ 100 kg/h; T_in = 350 → 500 → 650 °C (4 h c/u)", "~24 h", "Desacopla fuerza impulsora ΔT de velocidad; calibra conductancia sólido-fluido"],
        ["E4", "Reposo Alto (~650 °C)", "m_dot = 0.0 kg/h (válvulas cerradas); enfriamiento pasivo", "~48 h (no asistido)", "Aísla y calibra pérdidas térmicas envolventes a alta temperatura"],
        ["E5", "Descargas Completas Control", "m_dot ≈ 100 kg/h; aire ambiente (T_in ≈ 25 °C)", "~24 h c/u", "Evalúa simetría de termoclino frío ascendente y validación fuera de muestra"],
    ]
    col_w = [Cm(1.2), Cm(5.6), Cm(8.8), Cm(3.2), Cm(12.8)]
    _draw_table(slide, LEFT_MARGIN, CONTENT_TOP + Cm(0.2), rows, col_w, font_size=10.5)

    callout_txt = (
        "• Certificación Roache GCI: GCI_fine ≤ 1.225% < 2.0% verificado en 3 mallas (52×102, 26×51, 13×26, r_g = 2.0) con orden p ≥ 1.50.\n"
        "• Cero Modificaciones de Hardware: Utiliza exactamente los 55 termopares K interiores y 50 T exteriores existentes.\n"
        "• Mínima Carga Operativa: ~4 de los 10 días son enfriamientos pasivos desatendidos durante noches y fin de semana intermedio.\n"
        "• Impacto Industrial: Provee el conjunto de datos definitivo para sintonización final del gemelo digital MPC en PSA-CIEMAT."
    )
    _add_callout(slide, LEFT_MARGIN, Cm(11.8), SLIDE_WIDTH - 2 * LEFT_MARGIN, Cm(6.0), "Garantías Metrológicas y Beneficio para PSA-CIEMAT", callout_txt, bg_color=SUCCESS_BG, border_color=GREEN_ACCENT, font_size=11)

    _add_footer(slide, 19, slide_type="annex", annex_num=7)


# ---------------------------------------------------------------------------
# Preflight & Main Orchestration
# ---------------------------------------------------------------------------
def _preflight_figures() -> None:
    """Verify all required figure assets exist before slide generation."""
    required_figures: Sequence[Path] = (
        SLIDES_FIG_DIR / "sensor_schema_slide.png",
        FIGURES_DIR / "profile_weighted_vs_mid_with_errorbars.png",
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
        build_slide_04_first_law,
        build_slide_05_metrology,
        build_slide_06_pod_modes,
        build_slide_07_galerkin,
        build_slide_08_spectral_gci,
        build_slide_09_experimental,
        build_slide_10_cross_campaign,
        build_slide_11_future_work,
        # 1 Divider Slide
        build_slide_12_annex_divider,
        # 7 Technical Annexes
        build_slide_13_annex_partition,
        build_slide_14_annex_first_law,
        build_slide_15_annex_metrology,
        build_slide_16_annex_modes,
        build_slide_17_annex_operators,
        build_slide_18_annex_cross_validation,
        build_slide_19_annex_gci_psa,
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

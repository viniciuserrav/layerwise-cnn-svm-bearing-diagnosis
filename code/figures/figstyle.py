# -*- coding: utf-8 -*-
"""Shared style of the figures and export from SVG to PDF.

Every figure is written as SVG, with the text converted to paths, and the PDF is derived
from the SVG with the Inkscape command line. The figures are drawn at print size for a text
block of 170 mm. The font sizes and the line widths are fixed in this module, and the colors
follow the Okabe-Ito palette, with one color per series in every figure.

Without Inkscape the SVG is kept and the PDF is not written. The program is searched in the
environment variable INKSCAPE, in its default folder on Windows, and in the system path.

Usage in a figure script:

    import figstyle as fs
    fig, ax = plt.subplots(figsize=fs.SOLO)
    ax.plot(x, y_softmax, color=fs.C_SOFTMAX, label="CNN softmax")
    ax.plot(x, y_pool2,   color=fs.C_POOL2,   label="pool2 + linear SVM")
    fs.save(fig, "noise_robustness")      # figures/svg/<name>.svg -> figures/<name>.pdf
"""
import os
import shutil
import subprocess

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

import datasources as ds  # noqa: E402

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
IMAGES = ds.IMAGES                                                # set in datasources.py
SVG_DIR = os.path.join(IMAGES, "svg")
PDF_DIR = IMAGES

INKSCAPE_CANDIDATES = [
    os.environ.get("INKSCAPE", ""),
    r"C:\Program Files\Inkscape\bin\inkscape.exe",
    shutil.which("inkscape") or "",
]

# --------------------------------------------------------------------------
# Okabe-Ito palette (subset used in the figures)
# --------------------------------------------------------------------------
BLACK = "#000000"
GRAY = "#999999"
BLUE = "#0072B2"
ORANGE = "#D55E00"      # Okabe-Ito vermillion ("laranja" in the guide)
GREEN = "#009E73"
PINK = "#CC79A7"        # Okabe-Ito reddish purple
AMBER = "#E69F00"
SKY = "#56B4E9"
OKABE_ITO = [BLACK, BLUE, ORANGE, GREEN, AMBER, SKY, PINK, GRAY]

# One color per series, fixed for the whole paper -----------------------------
C_SOFTMAX = ORANGE      # CNN with its own softmax classifier (reference model)
C_POOL2 = BLUE          # pool2 features + linear SVM (the highlighted method)
C_DENSE32 = GREEN       # dense32 (final latent layer) features + linear SVM
C_STAT = AMBER          # hand-crafted statistical features + SVM
C_OTHER = GRAY          # any other configuration shown only as context

# Data partitions (diagrams) ---------------------------------------------------
C_TRAIN = SKY           # training windows and everything computed from them
C_TEST = PINK           # held-out test windows

# Fault classes: color = fault location, marker = fault diameter ---------------
CLASS_LABELS = ["B007", "B014", "B021", "IR007", "IR014", "IR021",
                "OR007", "OR014", "OR021", "Normal"]
C_BALL = SKY
C_INNER = PINK
C_OUTER = AMBER
C_NORMAL = BLACK
CLASS_COLOR = {"B": C_BALL, "IR": C_INNER, "OR": C_OUTER, "Normal": C_NORMAL}
CLASS_MARKER = {"007": "o", "014": "^", "021": "s", "Normal": "x"}

# Neutral inks of the diagrams -------------------------------------------------
INK = "#222222"         # strokes and text
MUTED = "#666666"       # secondary text, dimension lines
RULE = "#dddddd"        # grid
FILL = "#f2f2f2"        # neutral light fill
WHITE = "#ffffff"


def mix(color, alpha, bg=WHITE):
    """Pre-mixed light color: `alpha` of `color` over `bg` (no transparency)."""
    c = mcolors.to_rgb(color)
    b = mcolors.to_rgb(bg)
    return mcolors.to_hex(tuple(alpha * ci + (1 - alpha) * bi for ci, bi in zip(c, b)))


def sequential_cmap(color=BLUE, name="seq"):
    """Single-hue sequential colormap, white -> `color` (Okabe-Ito hue)."""
    return mcolors.LinearSegmentedColormap.from_list(
        name, [WHITE, mix(color, 0.35), mix(color, 0.70), color], N=256)


CMAP_SEQ = sequential_cmap(BLUE, "okabe_blue")

# --------------------------------------------------------------------------
# print-size classes (inches).  Text block of the manuscript: 170 mm
# --------------------------------------------------------------------------
MM = 1.0 / 25.4
TEXT_WIDTH_MM = 170.0
TEXT_WIDTH = TEXT_WIDTH_MM * MM             # 6.69 in

SOLO = (5.5, 3.0)      # one plot, included at ~138 mm
SUB2 = (4.6, 3.4)      # one panel of a two-panel figure
GRID2 = (6.3, 3.0)     # two panels side by side, included at 160 mm
GRID3 = (6.3, 3.2)     # three panels, included at 160 mm
FULL = (TEXT_WIDTH, 3.2)   # full text width, 170 mm


def size_mm(width_mm, height_mm):
    """figsize (inches) from a print size given in millimeters."""
    return (width_mm * MM, height_mm * MM)


# --------------------------------------------------------------------------
# fonts and line widths, defined once
# --------------------------------------------------------------------------
FS_LABEL = 10.0        # axis labels, panel labels
FS_TICK = 9.0          # tick labels, main text of the diagrams
FS_LEGEND = 8.5        # legends, secondary text of the diagrams
FS_SMALL = 7.5         # numbers inside cells, dimensions under blocks

LW = 1.1               # data lines
LW_AXES = 0.6          # axes frame and ticks
LW_DIAGRAM = 0.8       # every stroke of a diagram
LW_THIN = 0.5          # dimension lines, leaders, grid
RADIUS_MM = 1.2        # corner radius of every diagram box (mm)
ARROW_SCALE = 7.0      # arrow head size (points)

plt.rcParams.update({
    # fonts
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": FS_TICK,
    "axes.labelsize": FS_LABEL,
    "axes.titlesize": FS_LABEL,
    "xtick.labelsize": FS_TICK,
    "ytick.labelsize": FS_TICK,
    "legend.fontsize": FS_LEGEND,
    "axes.unicode_minus": True,
    # lines
    "lines.linewidth": LW,
    "lines.markersize": 4.0,
    "axes.linewidth": LW_AXES,
    "patch.linewidth": LW_DIAGRAM,
    "hatch.linewidth": 0.5,
    # axes, ticks, grid
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": RULE,
    "grid.linewidth": LW_THIN,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.width": LW_AXES,
    "ytick.major.width": LW_AXES,
    "xtick.minor.width": 0.4,
    "ytick.minor.width": 0.4,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "xtick.minor.size": 1.8,
    "ytick.minor.size": 1.8,
    # legend
    "legend.frameon": False,
    "legend.handlelength": 1.6,
    "legend.borderaxespad": 0.3,
    # output
    "figure.dpi": 150,
    "figure.facecolor": WHITE,
    "savefig.facecolor": WHITE,
    "svg.fonttype": "path",        # text as outlines
    "svg.hashsalt": "layerwise",    # reproducible ids inside the SVG
})


# --------------------------------------------------------------------------
# Panel labels: same position and size in every figure
# --------------------------------------------------------------------------
def panel_label(ax, label, dx_pt=0.0, dy_pt=3.0):
    """Write "(a)", "(b)", ... above the top-left corner of `ax`.

    The label is left-aligned with the left edge of the axes and sits `dy_pt`
    points above its top edge, always at FS_LABEL in regular weight.
    """
    return ax.annotate(label, xy=(0.0, 1.0), xycoords="axes fraction",
                       xytext=(dx_pt, dy_pt), textcoords="offset points",
                       ha="left", va="bottom", fontsize=FS_LABEL, color=INK,
                       annotation_clip=False)


def panel_label_at(ax, x, y, label):
    """Panel label of a diagram: top-left anchor (x, y) in data units (mm)."""
    return ax.text(x, y, label, ha="left", va="top", fontsize=FS_LABEL, color=INK)


# --------------------------------------------------------------------------
# Diagram primitives: one stroke width, one corner radius, one arrow style
# --------------------------------------------------------------------------
def diagram(width_mm, height_mm):
    """Figure with one full-bleed axes whose data units are millimeters.

    A length of 1 in data coordinates is 1 mm on paper, so sizes, gaps and
    corner radii can be specified directly at print size.
    """
    fig = plt.figure(figsize=size_mm(width_mm, height_mm))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width_mm)
    ax.set_ylim(0, height_mm)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, text=None, fc=WHITE, ec=INK, lw=LW_DIAGRAM,
        fontsize=FS_TICK, color=INK, radius=RADIUS_MM, ls="-", zorder=2,
        weight="normal", style="normal", linespacing=1.15, **text_kw):
    """Rounded box with its lower-left corner at (x, y), in mm, and centered text."""
    if radius > 0:
        patch = FancyBboxPatch((x + radius, y + radius), w - 2 * radius, h - 2 * radius,
                               boxstyle="round,pad=%.4f,rounding_size=%.4f" % (radius, radius),
                               fc=fc, ec=ec, lw=lw, ls=ls, zorder=zorder,
                               joinstyle="round")
    else:
        patch = FancyBboxPatch((x, y), w, h, boxstyle="square,pad=0",
                               fc=fc, ec=ec, lw=lw, ls=ls, zorder=zorder,
                               joinstyle="miter")
    ax.add_patch(patch)
    if text is not None:
        ax.text(x + w / 2.0, y + h / 2.0, text, ha="center", va="center",
                fontsize=fontsize, color=color, zorder=zorder + 1,
                weight=weight, style=style, linespacing=linespacing, **text_kw)
    return patch


def arrow(ax, p0, p1, color=INK, lw=LW_DIAGRAM, style="-|>", scale=ARROW_SCALE,
          ls="-", zorder=3, connectionstyle="arc3,rad=0", shrink=0.0):
    """Arrow from p0 to p1 (mm) with the head style used in all diagrams."""
    patch = FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=scale,
                            lw=lw, ls=ls, color=color, zorder=zorder,
                            connectionstyle=connectionstyle,
                            shrinkA=shrink, shrinkB=shrink,
                            joinstyle="miter", capstyle="butt")
    ax.add_patch(patch)
    return patch


def elbow(ax, points, color=INK, lw=LW_DIAGRAM, ls="-", zorder=3, head=True,
          scale=ARROW_SCALE):
    """Polyline through `points` (mm) that ends with the standard arrow head."""
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    if head and len(points) >= 2:
        ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, ls=ls, zorder=zorder,
                solid_capstyle="butt", solid_joinstyle="miter")
        return arrow(ax, points[-2], points[-1], color=color, lw=lw, ls=ls,
                     zorder=zorder, scale=scale)
    return ax.plot(xs, ys, color=color, lw=lw, ls=ls, zorder=zorder,
                   solid_capstyle="butt", solid_joinstyle="miter")[0]


def clean_axes(ax, grid=False):
    """Axes without top/right spines; grid only where it helps reading values."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(grid)


# --------------------------------------------------------------------------
# SVG -> PDF (Inkscape)
# --------------------------------------------------------------------------
def find_inkscape():
    for cand in INKSCAPE_CANDIDATES:
        if cand and os.path.exists(cand):
            return cand
    raise FileNotFoundError(
        "Inkscape not found. Install it or set the INKSCAPE environment variable.")


def svg_to_pdf(svg_path, pdf_path):
    """inkscape in.svg --export-type=pdf --export-filename=out.pdf"""
    cmd = [find_inkscape(), svg_path, "--export-type=pdf",
           "--export-text-to-path", "--export-filename=" + pdf_path]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(pdf_path):
        raise RuntimeError("Inkscape failed for %s:\n%s" % (svg_path, r.stderr))
    return pdf_path


def pdf_size_mm(pdf_path):
    """Page size of the PDF in millimeters (None when PyMuPDF is missing)."""
    try:
        import fitz
    except ImportError:
        return None
    with fitz.open(pdf_path) as doc:
        r = doc[0].rect
        return (r.width / 72.0 * 25.4, r.height / 72.0 * 25.4)


def save(fig, name, tight=True, pad_inches=0.02, close=True,
         svg_dir=SVG_DIR, pdf_dir=PDF_DIR):
    """fig -> <svg_dir>/<name>.svg -> (Inkscape) -> <pdf_dir>/<name>.pdf.

    tight=True uses (bbox_inches="tight"); tight=False keeps the
    canvas exactly at `figsize`, which is what the diagrams drawn in mm use.
    The final page size is printed so that the `width=` of \\includegraphics
    can be checked against the 170 mm text block.
    """
    os.makedirs(svg_dir, exist_ok=True)
    os.makedirs(pdf_dir, exist_ok=True)
    svg_path = os.path.join(svg_dir, name + ".svg")
    pdf_path = os.path.join(pdf_dir, name + ".pdf")
    kw = {"bbox_inches": "tight", "pad_inches": pad_inches} if tight else {}
    fig.savefig(svg_path, format="svg", metadata={"Date": None}, **kw)
    if close:
        plt.close(fig)
    try:
        svg_to_pdf(svg_path, pdf_path)
    except FileNotFoundError as err:
        print("saved %s.svg  [%s]" % (name, err))
        return svg_path
    size = pdf_size_mm(pdf_path)
    msg = "saved %s.svg -> %s.pdf" % (name, name)
    if size:
        msg += "  [%.1f x %.1f mm]" % size
        if size[0] > TEXT_WIDTH_MM + 0.5:
            msg += "  WARNING: wider than the 170 mm text block"
    print(msg)
    return pdf_path

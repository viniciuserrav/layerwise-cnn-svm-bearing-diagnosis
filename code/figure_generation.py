"""Draw the schematic figures and the result figures of the paper.

The figures are written to ``image_latex/``, next to this script. The result figures read the CSV files of
the experiments from the same folder and the ablation results from ``ablation_outputs/``, and each one is
skipped when its files are missing. The figure of the experimental setup needs a source image in
``source_images/``, which is not part of the repository.
"""
from pathlib import Path
import csv
import numpy as np
import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle, FancyArrowPatch, FancyBboxPatch, Arc, Polygon
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from PIL import Image, ImageDraw, ImageFont, ImageOps
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler


BASE = Path(__file__).resolve().parent
OUT = BASE / "image_latex"
SRC = BASE / "source_images"
OUT.mkdir(parents=True, exist_ok=True)
ABLATION_DIR = next(
    (
        path
        for path in [
            BASE.parent / "ablation_outputs" / "ablation_outputs",
            BASE.parent / "ablation_outputs",
            BASE / "ablation_outputs",
        ]
        if (path / "ablation_summary.csv").exists()
    ),
    None,
)

REF_FIGSIZE = (541.241875 / 72.0, 353.09947 / 72.0)
REF_PIXELS = (2255, 1471)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 13,
        "axes.linewidth": 1.1,
        "axes.unicode_minus": False,
        "figure.dpi": 180,
        "savefig.bbox": None,
        "savefig.pad_inches": 0.00,
    }
)

C = {
    "blue": "#2F6B9A",
    "orange": "#C66B2D",
    "green": "#3E7C59",
    "red": "#D71920",
    "purple": "#6D5A8D",
    "gray": "#5F6670",
    "light_gray": "#E8ECEF",
    "pale_blue": "#DDEAF3",
    "pale_orange": "#F2E1D2",
    "pale_green": "#DDE9DF",
    "cream": "#F4E8B6",
    "brown": "#B67A45",
    "ink": "#1F252B",
}

CLASS_LABELS = ["B007", "B014", "B021", "IR007", "IR014", "IR021", "OR007", "OR014", "OR021", "Normal"]


def write_csv(stem, rows, header):
    with (OUT / f"{stem}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def read_csv_dict(stem):
    path = OUT / f"{stem}.csv"
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save_vector(fig, stem):
    fig.savefig(OUT / f"{stem}.svg", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUT / f"{stem}.png", dpi=260, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def save_raster_pdf(fig, stem):
    fig.savefig(OUT / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def save_png(fig, stem):
    fig.savefig(OUT / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def box(ax, xy, w, h, text, fc="white", ec=None, lw=1.5, fontsize=12, radius=0.04):
    ec = ec or C["gray"]
    patch = FancyBboxPatch(
        xy,
        w,
        h,
        boxstyle=f"round,pad=0.02,rounding_size={radius}",
        linewidth=lw,
        edgecolor=ec,
        facecolor=fc,
    )
    ax.add_patch(patch)
    ax.text(
        xy[0] + w / 2,
        xy[1] + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        color=C["ink"],
        wrap=True,
    )
    return patch


def arrow(ax, start, end, color=None, lw=1.8, ms=16, connectionstyle="arc3,rad=0"):
    patch = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=ms,
        linewidth=lw,
        color=color or C["gray"],
        connectionstyle=connectionstyle,
    )
    ax.add_patch(patch)
    return patch


def figure_da_vinci_bearing():
    fig, axes = plt.subplots(1, 2, figsize=(7.45, 3.05))
    sepia = "#6F4A2C"
    pale_sepia = "#E8D7C1"
    paper = "#FBF8F2"

    # Author-drawn top-view interpretation of Madrid Codex I, fol. 20v.
    ax = axes[0]
    ax.set_aspect("equal")
    ax.set_xlim(-1.22, 1.22)
    ax.set_ylim(-1.10, 1.10)
    ax.set_facecolor(paper)
    for radius, linewidth in [(0.98, 2.0), (0.48, 1.8)]:
        ax.add_patch(Circle((0, 0), radius, fill=False, ec=sepia, lw=linewidth))
    for angle in np.arange(22.5, 360, 45):
        theta = np.deg2rad(angle)
        ax.plot(
            [0.47 * np.cos(theta), 0.98 * np.cos(theta)],
            [0.47 * np.sin(theta), 0.98 * np.sin(theta)],
            color=pale_sepia,
            lw=8.0,
            solid_capstyle="round",
            zorder=1,
        )
        ax.plot(
            [0.47 * np.cos(theta), 0.98 * np.cos(theta)],
            [0.47 * np.sin(theta), 0.98 * np.sin(theta)],
            color=sepia,
            lw=1.0,
            zorder=2,
        )
    for angle in np.arange(0, 360, 45):
        theta = np.deg2rad(angle)
        center = (0.73 * np.cos(theta), 0.73 * np.sin(theta))
        ax.add_patch(Circle(center, 0.205, fc=C["brown"], ec=sepia, lw=1.5, zorder=3))
        ax.add_patch(Circle((center[0] - 0.055, center[1] + 0.055), 0.040, fc="#E7C29E", ec="none", zorder=4))
    ax.text(-1.16, 1.02, "(a)", ha="left", va="top", fontsize=13, color=C["ink"])
    ax.axis("off")

    # Author-drawn section illustrating the same axial rolling principle.
    ax = axes[1]
    ax.set_aspect("equal")
    ax.set_xlim(-1.42, 1.42)
    ax.set_ylim(-1.10, 1.10)
    ax.set_facecolor(paper)
    ax.add_patch(Rectangle((-1.16, 0.43), 2.32, 0.25, fc=C["light_gray"], ec=C["ink"], lw=1.5))
    ax.add_patch(Rectangle((-1.16, -0.68), 2.32, 0.25, fc=C["light_gray"], ec=C["ink"], lw=1.5))
    ax.plot([-1.03, 1.03], [0.31, 0.31], color=sepia, lw=2.0)
    ax.plot([-1.03, 1.03], [-0.31, -0.31], color=sepia, lw=2.0)
    for x in np.linspace(-0.82, 0.82, 5):
        ax.add_patch(Circle((x, 0), 0.255, fc=C["brown"], ec=sepia, lw=1.5, zorder=3))
        ax.add_patch(Circle((x - 0.065, 0.070), 0.048, fc="#E7C29E", ec="none", zorder=4))
    for x in np.linspace(-1.03, 1.03, 6):
        ax.plot([x, x], [-0.22, 0.22], color=sepia, lw=1.2, zorder=2)
    ax.text(-1.36, 1.02, "(b)", ha="left", va="top", fontsize=13, color=C["ink"])
    ax.axis("off")

    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.96, bottom=0.04, wspace=0.10)
    rows = [
        ["a", "author-created vector", "Madrid Codex I (MSS/8937), fol. 20v", "top-view interpretation"],
        ["b", "author-created vector", "axial rolling-element principle", "sectional interpretation"],
    ]
    write_csv("da_vinci_bearing", rows, ["panel", "rights_status", "source_basis", "view"])
    save_vector(fig, "da_vinci_bearing")


def figure_bearing_components():
    fig, ax = plt.subplots(figsize=REF_FIGSIZE)
    ax.axis("off")
    ax.set_xlim(0.00, 9.05)
    ax.set_ylim(0.88, 6.08)
    rows = []

    # Side view, adapted from the source schematic geometry.
    ax.add_patch(Rectangle((0.75, 1.05), 1.25, 4.65, fc="white", ec=C["ink"], lw=1.4))
    ax.add_patch(Rectangle((0.75, 4.55), 1.25, 0.80, fc="white", ec=C["ink"], lw=1.2))
    ax.add_patch(Rectangle((0.75, 1.40), 1.25, 0.80, fc="white", ec=C["ink"], lw=1.2))
    ax.add_patch(Circle((1.38, 4.95), 0.40, fc=C["brown"], ec=C["ink"], lw=1.2))
    ax.add_patch(Circle((1.38, 1.80), 0.40, fc=C["brown"], ec=C["ink"], lw=1.2))
    ax.plot([1.03, 1.03], [6.02, 5.38], color=C["ink"], lw=1.0)
    ax.plot([1.03, 1.65], [6.02, 4.55], color=C["ink"], lw=1.0, ls="--")
    ax.add_patch(Arc((1.03, 5.78), 0.58, 0.58, theta1=270, theta2=292, color=C["ink"], lw=1.0))
    ax.text(1.24, 5.66, r"$\alpha$", fontsize=14)
    ax.plot([2.13, 2.13], [4.55, 5.35], color=C["ink"], lw=1.0)
    ax.plot([2.05, 2.21], [4.55, 4.55], color=C["ink"], lw=1.0)
    ax.plot([2.05, 2.21], [5.35, 5.35], color=C["ink"], lw=1.0)
    ax.text(2.30, 4.92, r"$d$", fontsize=16, weight="bold", va="center")
    ax.plot([0.42, 1.38], [1.80, 1.80], color=C["ink"], lw=0.9, ls=":")
    ax.plot([0.42, 1.38], [4.95, 4.95], color=C["ink"], lw=0.9, ls=":")
    ax.annotate("", xy=(0.42, 4.95), xytext=(0.42, 1.80), arrowprops=dict(arrowstyle="<->", lw=1.1, color=C["ink"]))
    ax.text(0.18, 3.38, r"$D$", fontsize=16, weight="bold", va="center")

    # Front view.
    cx, cy = 5.25, 3.25
    ax.add_patch(Circle((cx, cy), 1.95, fill=False, ec=C["ink"], lw=1.7))
    ax.add_patch(Circle((cx, cy), 1.73, fill=False, ec=C["ink"], lw=1.1))
    ax.add_patch(Circle((cx, cy), 0.92, fill=False, ec=C["ink"], lw=1.7))
    ax.add_patch(Circle((cx, cy), 0.72, fill=False, ec=C["ink"], lw=1.0))
    ax.add_patch(Circle((cx, cy), 1.28, fill=False, ec=C["gray"], lw=1.4, ls="--"))
    for i, theta in enumerate(np.linspace(0, 2 * np.pi, 9, endpoint=False) + 0.08):
        x, y = cx + 1.28 * np.cos(theta), cy + 1.28 * np.sin(theta)
        ax.add_patch(Circle((x, y), 0.43, fc=C["brown"], ec=C["ink"], lw=1.1))
        rows.append(["ball", i, x, y, 0.43])

    label_specs = [
        ("Inner race", (cx + 0.90, cy + 0.00), (7.30, 3.85), C["ink"]),
        ("Outer race", (cx + 1.72, cy - 0.80), (7.30, 2.93), C["ink"]),
        ("Ball", (cx + 0.33, cy - 1.22), (7.30, 2.02), C["ink"]),
    ]
    for label, start, text_xy, color in label_specs:
        ax.add_patch(Circle(start, 0.055, fc="black", ec="black", lw=0.5))
        ax.annotate("", xy=(text_xy[0] - 0.08, text_xy[1]), xytext=start, arrowprops=dict(arrowstyle="-|>", lw=1.5, color=C["ink"]))
        ax.text(text_xy[0], text_xy[1], label, ha="left", va="center", fontsize=13, color=color)
        rows.append(["label", label.replace("\n", " "), start[0], start[1], 0])

    ax.text(0.14, 5.70, "(a)", fontsize=12, color=C["ink"], ha="left", va="center", weight="bold")
    ax.text(cx - 2.42, 5.50, "(b)", fontsize=12, color=C["ink"], ha="left", va="center", weight="bold")
    rows.extend(
        [
            ["geometry", "side_view", 1.38, 3.25, 0],
            ["geometry", "front_view", cx, cy, 0],
            ["dimension", "D", 0.42, 3.38, 0],
            ["dimension", "d", 2.13, 4.95, 0],
            ["dimension", "alpha", 1.30, 5.78, 0],
        ]
    )
    write_csv("bearing_components", rows, ["element", "label_or_index", "x", "y", "radius"])
    save_vector(fig, "bearing_components")


def figure_convolution_layer():
    signal = np.array([1, 3, 2, -1, 2, 4, 1])
    kernel = np.array([1, 1, -1])
    output = np.array([np.sum(signal[i : i + 3] * kernel) for i in range(len(signal) - len(kernel) + 1)])
    selected = 2
    fig, ax = plt.subplots(figsize=(7.4, 2.35))
    ax.axis("off")
    ax.set_xlim(0, 11.55)
    ax.set_ylim(0.85, 3.55)

    rows = []
    wx = np.linspace(0.70, 4.45, len(signal))
    wy = 2.78 + signal * 0.11
    ax.plot(wx, wy, color=C["blue"], lw=1.6)
    ax.scatter(wx, wy, s=34, color=C["blue"], zorder=3)
    x_left = wx[selected] - 0.18
    x_right = wx[selected + 2] + 0.18
    ax.add_patch(Rectangle((x_left, 2.47), x_right - x_left, 0.72, fc=C["pale_blue"], ec=C["blue"], lw=1.4, alpha=0.55))
    ax.text((x_left + x_right) / 2, 3.33, "current window", ha="center", fontsize=9.5, color=C["blue"])

    y0, h = 1.55, 0.72
    for i, val in enumerate(signal):
        x0 = 0.45 + i * 0.62
        fc = C["pale_blue"] if selected <= i <= selected + 2 else "white"
        lw = 1.8 if selected <= i <= selected + 2 else 1.0
        ax.add_patch(Rectangle((x0, y0), 0.72, h, fc=fc, ec=C["blue"], lw=lw))
        if selected <= i <= selected + 2:
            ax.text(x0 + 0.36, y0 + h / 2, f"{int(val)}", ha="center", va="center", fontsize=12)
        ax.text(x0 + 0.36, y0 - 0.20, rf"$x_{{{i+1}}}$", ha="center", va="top", fontsize=9.5, color=C["gray"])
        rows.append(["signal", i, val, x0, y0])

    for i, val in enumerate(kernel):
        x0 = 5.25 + i * 0.72
        ax.add_patch(Rectangle((x0, y0), 0.78, h, fc=C["pale_orange"], ec=C["orange"], lw=1.8))
        ax.text(x0 + 0.39, y0 + h / 2, f"{int(val)}", ha="center", va="center", fontsize=12)
        ax.text(x0 + 0.39, y0 - 0.20, rf"$w_{{{i}}}$", ha="center", va="top", fontsize=9.5, color=C["gray"])
        rows.append(["kernel", i, val, x0, y0])
    ax.text(6.34, 2.56, "Kernel", ha="center", va="bottom", fontsize=11.5, color=C["orange"], weight="bold")

    for i, val in enumerate(output):
        x0 = 8.50 + i * 0.58
        fc = C["pale_green"] if i == selected else "white"
        ec = C["green"] if i == selected else C["gray"]
        lw = 2.1 if i == selected else 1.2
        ax.add_patch(Rectangle((x0, y0), 0.66, h, fc=fc, ec=ec, lw=lw))
        if i == selected:
            ax.text(x0 + 0.33, y0 + h / 2, f"{int(val)}", ha="center", va="center", fontsize=12)
        ax.text(x0 + 0.33, y0 - 0.20, rf"$z_{{{i+1}}}$", ha="center", va="top", fontsize=9.5, color=C["gray"])
        rows.append(["output", i, val, x0, y0])
    ax.text(9.98, 2.56, "Feature map", ha="center", va="bottom", fontsize=11.5, color=C["green"], weight="bold")

    write_csv("convolution_layer", rows, ["series", "index", "value", "x", "y"])
    save_vector(fig, "convolution_layer")


def figure_svm_hyperplane():
    x = np.linspace(0.45, 5.75, 200)
    y_mid = -0.22 * x + 2.45
    y_up = y_mid + 0.50
    y_low = y_mid - 0.50

    support_a = np.array([[2.25, -0.22 * 2.25 + 2.95], [3.05, -0.22 * 3.05 + 2.95]])
    support_b = np.array([[3.65, -0.22 * 3.65 + 1.95], [4.45, -0.22 * 4.45 + 1.95]])
    class_a = np.vstack(
        [
            support_a,
            np.array([[0.95, 3.35], [1.45, 3.22], [2.05, 3.25], [2.85, 3.05]]),
        ]
    )
    class_b = np.vstack(
        [
            support_b,
            np.array([[3.75, 0.62], [4.55, 0.55], [5.10, 0.48], [5.45, 0.42]]),
        ]
    )

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.set_xlim(0.45, 5.75)
    ax.set_ylim(0.35, 3.85)
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[["top", "right"]].set_visible(False)

    ax.plot(x, -0.15 * x + 2.30, color=C["gray"], lw=1.2, alpha=0.8, label="Possible separating planes")
    ax.plot(x, -0.30 * x + 2.70, color=C["gray"], lw=1.2, alpha=0.8)
    ax.plot(x, y_mid, color=C["ink"], lw=2.4, label="Maximum-margin hyperplane")
    ax.plot(x, y_up, color=C["gray"], lw=1.5, ls="--")
    ax.plot(x, y_low, color=C["gray"], lw=1.5, ls="--")
    ax.scatter(class_a[:, 0], class_a[:, 1], s=74, color=C["blue"], edgecolor="white", linewidth=1.0, label="Class -1")
    ax.scatter(class_b[:, 0], class_b[:, 1], s=74, color=C["orange"], edgecolor="white", linewidth=1.0, label="Class +1")
    support = np.vstack([support_a, support_b])
    ax.scatter(support[:, 0], support[:, 1], s=175, facecolors="none", edgecolors=C["ink"], linewidth=1.8, label="Support vectors")
    ax.legend(loc="upper right", frameon=False, fontsize=10)

    rows = []
    for label, arr in [("class_minus", class_a), ("class_plus", class_b), ("support_vector", support)]:
        for i, (px, py) in enumerate(arr):
            rows.append([label, i, px, py])
    for label, yy in [("selected_hyperplane", y_mid), ("margin_upper", y_up), ("margin_lower", y_low)]:
        for i in range(0, len(x), 10):
            rows.append([label, i, x[i], yy[i]])
    write_csv("svm_hyperplane", rows, ["series", "index", "x1", "x2"])
    save_vector(fig, "svm_hyperplane")


def figure_svm_kernel_mapping():
    theta = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    inner = np.c_[0.55 * np.cos(theta) + 0.02 * np.sin(2 * theta), 0.55 * np.sin(theta)]
    outer = np.c_[1.26 * np.cos(theta + 0.1), 1.18 * np.sin(theta + 0.1)]

    fig = plt.figure(figsize=(8.6, 4.2))
    ax1 = fig.add_subplot(1, 2, 1)
    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    ax1.set_aspect("equal")
    ax1.set_xlim(-1.6, 1.6)
    ax1.set_ylim(-1.35, 1.35)
    ax1.set_xlabel("$x_1$")
    ax1.set_ylabel("$x_2$")
    ax1.set_xticks([])
    ax1.set_yticks([])
    ax1.spines[["top", "right"]].set_visible(False)
    h1 = ax1.scatter(inner[:, 0], inner[:, 1], color=C["blue"], s=56, edgecolor="white", linewidth=0.9, label="Class 1")
    h2 = ax1.scatter(outer[:, 0], outer[:, 1], color=C["orange"], s=56, edgecolor="white", linewidth=0.9, label="Class 2")
    t = np.linspace(0, 2 * np.pi, 300)
    ax1.plot(0.88 * np.cos(t), 0.88 * np.sin(t), color=C["ink"], lw=1.9)
    ax1.set_title("Input space", fontsize=13, pad=10)
    ax1.text(0.02, 0.98, "(a)", transform=ax1.transAxes, ha="left", va="top", fontsize=13, weight="bold")

    def phi(points):
        x1, x2 = points[:, 0], points[:, 1]
        return np.c_[x1, x2, x1**2 + x2**2]

    inner3 = phi(inner)
    outer3 = phi(outer)
    xx, yy = np.meshgrid(np.linspace(-1.4, 1.4, 8), np.linspace(-1.2, 1.2, 8))
    zz = np.full_like(xx, 0.62)
    ax2.plot_surface(xx, yy, zz, color=C["pale_green"], alpha=0.42, linewidth=0, shade=False)
    ax2.scatter(inner3[:, 0], inner3[:, 1], inner3[:, 2], color=C["blue"], s=48, depthshade=False)
    ax2.scatter(outer3[:, 0], outer3[:, 1], outer3[:, 2], color=C["orange"], s=48, depthshade=False)
    ax2.set_xlabel("$x_1$", labelpad=-3)
    ax2.set_ylabel("$x_2$", labelpad=-3)
    ax2.set_zlabel("")
    ax2.set_xticks([])
    ax2.set_yticks([])
    ax2.set_zticks([])
    ax2.view_init(elev=22, azim=-55)
    ax2.set_title("Feature space", fontsize=13, pad=10)
    ax2.text2D(0.02, 0.98, "(b)", transform=ax2.transAxes, ha="left", va="top", fontsize=13, weight="bold")
    ax2.text2D(1.02, 0.47, r"$x_1^2+x_2^2$", transform=ax2.transAxes, rotation=90, ha="center", va="center", fontsize=12)
    ax2.annotate(
        "optimal plane",
        xy=(0.52, 0.47),
        xytext=(0.76, 0.72),
        xycoords="axes fraction",
        textcoords="axes fraction",
        fontsize=10.5,
        color=C["green"],
        arrowprops=dict(arrowstyle="-|>", color=C["green"], lw=1.5),
    )
    fig.text(0.50, 0.985, r"$\Phi(\mathbf{x}_i{=}(x_{i,1},x_{i,2}))=(x_{i,1},x_{i,2},x_{i,1}^2+x_{i,2}^2)$", ha="center", va="top", fontsize=11.5, color=C["ink"])
    fig.legend([h1, h2], ["Class 1", "Class 2"], loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.935), fontsize=10.5)
    fig.text(0.50, 0.50, r"$\Phi(\mathbf{x}_i)$", ha="center", va="center", fontsize=12, color=C["ink"])
    fig.text(0.50, 0.43, r"$\longrightarrow$", ha="center", va="center", fontsize=18, color=C["gray"])
    fig.subplots_adjust(left=0.055, right=0.965, top=0.78, bottom=0.08, wspace=0.16)

    rows = []
    for label, arr2, arr3 in [("inner", inner, inner3), ("outer", outer, outer3)]:
        for i in range(arr2.shape[0]):
            rows.append([label, i, arr2[i, 0], arr2[i, 1], arr3[i, 2]])
    write_csv("svm_kernel_mapping", rows, ["class", "index", "x1", "x2", "phi_radius_squared"])
    save_vector(fig, "svm_kernel_mapping")


def figure_case_flowchart():
    fig, ax = plt.subplots(figsize=(7.45, 2.75))
    ax.axis("off")
    ax.set_xlim(0.35, 10.25)
    ax.set_ylim(0.72, 4.55)
    rows = []

    standard = [
        ("Signal\nacquisition", 0.72, 3.40, 1.74, 0.70, C["pale_blue"], C["blue"]),
        ("Signal\nprocessing", 2.82, 3.40, 1.74, 0.70, C["light_gray"], C["gray"]),
        ("Feature\nselection", 4.92, 3.40, 1.74, 0.70, C["light_gray"], C["gray"]),
        ("Classifi-\ncation", 7.02, 3.40, 1.74, 0.70, C["pale_orange"], C["orange"]),
    ]
    proposed = [
        ("Signal\nacquisition", 0.72, 1.14, 1.74, 0.70, C["pale_blue"], C["blue"]),
        ("CNN\nsignal processing\n+ feature selection", 2.82, 0.95, 3.84, 1.08, C["pale_green"], C["green"]),
        ("SVM\nclassifi-\ncation", 7.02, 1.02, 1.74, 0.94, C["pale_orange"], C["orange"]),
    ]

    def left_mid(item):
        _, x, y, _w, h, _fc, _ec = item
        return (x - 0.06, y + h / 2)

    def right_mid(item):
        _, x, y, w, h, _fc, _ec = item
        return (x + w + 0.06, y + h / 2)

    for label, x, y, w, h, fc, ec in standard:
        box(ax, (x, y), w, h, label, fc=fc, ec=ec, fontsize=9.3, radius=0.05)
        rows.append(["standard", label.replace("\n", " "), x, y, w, h])
    for i in range(len(standard) - 1):
        arrow(ax, right_mid(standard[i]), left_mid(standard[i + 1]), C["gray"], ms=12)

    for label, x, y, w, h, fc, ec in proposed:
        fs = 8.8 if ("CNN" in label or "SVM" in label) else 9.3
        box(ax, (x, y), w, h, label, fc=fc, ec=ec, fontsize=fs, radius=0.05)
        rows.append(["proposed", label.replace("\n", " "), x, y, w, h])
    arrow(ax, right_mid(proposed[0]), left_mid(proposed[1]), C["gray"], ms=12)
    arrow(ax, right_mid(proposed[1]), left_mid(proposed[2]), C["gray"], ms=12)

    ax.text(4.74, 2.50, "CNN replaces the two middle stages", ha="center", va="center", fontsize=9.0, color=C["green"])

    write_csv("case_flowchart", rows, ["workflow", "label", "x", "y", "width", "height"])
    save_vector(fig, "case_flowchart")


def _load_font(size, bold=False):
    candidates = [
        Path(matplotlib.get_data_path()) / "fonts" / "ttf" / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"),
        Path("C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf"),
    ]
    for path in candidates:
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


def _draw_centered_multiline(draw, rect, text, font, fill="black", spacing=5):
    lines = text.split("\n")
    heights = []
    widths = []
    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=font)
        widths.append(bbox[2] - bbox[0])
        heights.append(bbox[3] - bbox[1])
    total_h = sum(heights) + spacing * (len(lines) - 1)
    x0, y0, x1, y1 = rect
    y = y0 + ((y1 - y0) - total_h) / 2
    for line, w, h in zip(lines, widths, heights):
        draw.text((x0 + ((x1 - x0) - w) / 2, y), line, font=font, fill=fill)
        y += h + spacing


def figure_experimental_setup():
    src_path = SRC / "Metodologia e Resultados" / "Setup de Teste.png"
    src = Image.open(src_path).convert("RGB")
    canvas = Image.new("RGB", REF_PIXELS, "white")
    scale = REF_PIXELS[0] / src.width
    new_h = int(round(src.height * scale))
    resized = src.resize((REF_PIXELS[0], new_h), Image.LANCZOS)
    yoff = (REF_PIXELS[1] - new_h) // 2
    canvas.paste(resized, (0, yoff))
    draw = ImageDraw.Draw(canvas)
    font = _load_font(42)
    small = _load_font(38)

    labels = [
        ("End\nbearing", (16, 50, 130, 115), small),
        ("Electric\nmotor", (144, 7, 253, 72), small),
        ("Ball\nbearing", (272, 40, 400, 118), small),
        ("Torque transducer\nand encoder", (421, 40, 561, 128), _load_font(34)),
        ("Dynamometer", (599, 15, 773, 57), font),
    ]
    rows = []
    for text, rect, fnt in labels:
        x0, y0, x1, y1 = [int(round(v * scale)) for v in rect]
        rect_scaled = (x0, y0 + yoff, x1, y1 + yoff)
        draw.rectangle(rect_scaled, fill="white", outline="black", width=4)
        _draw_centered_multiline(draw, rect_scaled, text, fnt, spacing=4)
        rows.append([text.replace("\n", " "), rect_scaled[0], rect_scaled[1], rect_scaled[2], rect_scaled[3]])

    canvas.save(OUT / "experimental_setup.png")
    canvas.save(OUT / "experimental_setup.pdf", "PDF", resolution=300.0)
    write_csv("experimental_setup", rows, ["label", "x0", "y0", "x1", "y1"])


def figure_full_system():
    fig, ax = plt.subplots(figsize=(9.4, 4.25))
    ax.axis("off")
    ax.set_xlim(0, 13.4)
    ax.set_ylim(1.95, 6.25)
    rows = []

    ax.text(6.7, 5.98, "Hybrid CNN-SVM model and layer-wise feature extraction", ha="center", va="center", fontsize=13.0, weight="bold", color=C["ink"])

    # Input signal.
    xs = np.linspace(0.42, 2.05, 260)
    ys = 4.40 + 0.20 * np.sin(18 * xs) + 0.09 * np.sin(53 * xs)
    ax.plot(xs, ys, color=C["blue"], lw=1.7)
    box(ax, (0.32, 3.43), 1.90, 0.62, "vibration\nwindow", fc="white", ec=C["blue"], fontsize=10.5, radius=0.035)
    rows.append(["vibration window", 0.32, 3.43, 1.90, 0.62])
    arrow(ax, (2.32, 3.75), (2.88, 3.75), C["gray"], ms=14)

    # CNN feature extractor block.
    ax.add_patch(FancyBboxPatch((2.98, 2.20), 4.92, 2.70, boxstyle="round,pad=0.04,rounding_size=0.06", fc=C["pale_green"], ec=C["green"], lw=1.7))
    ax.text(5.44, 4.62, "CNN feature hierarchy", ha="center", va="center", fontsize=10.8, weight="bold", color=C["green"])
    layer_x = 3.20
    layer_specs = [
        ("conv1", 0.36, 1.35, C["green"], False),
        ("pool1", 0.26, 1.05, C["orange"], True),
        ("conv2", 0.34, 1.20, C["green"], False),
        ("pool2", 0.26, 0.98, C["orange"], True),
        ("conv3", 0.30, 1.08, C["green"], False),
        ("pool3", 0.24, 0.90, C["orange"], True),
        ("conv4", 0.28, 1.00, C["green"], True),
        ("conv5", 0.24, 0.82, C["green"], True),
    ]
    tap_points = []
    for label, width, height, color, tapped in layer_specs:
        y_layer = 3.03
        fc = "white" if not tapped else "#FFF6EC"
        ax.add_patch(Rectangle((layer_x, y_layer), width, height, fc=fc, ec=color, lw=1.5))
        ax.text(layer_x + width / 2, 2.82, label, ha="center", va="top", fontsize=7.3, rotation=35, color=color if tapped else C["gray"])
        rows.append([label, layer_x, 3.02, width, height])
        if tapped:
            tap_points.append((layer_x + width / 2, y_layer + height))
        layer_x += width + 0.22
    ax.text(5.44, 2.35, "candidate CNN representations", ha="center", va="center", fontsize=9.0, color=C["green"])

    # Training branch explains how convolutional kernels are learned.
    arrow(ax, (5.44, 4.92), (5.44, 5.15), C["gray"], ms=12)
    box(ax, (3.25, 5.15), 4.38, 0.38, "softmax layer used during CNN training", fc="white", ec=C["gray"], fontsize=8.2, radius=0.025)
    rows.append(["softmax training layer", 3.25, 5.15, 4.38, 0.38])

    # Layer-wise feature tap used in the ablation.
    for i, (tx, ty) in enumerate(tap_points):
        target_x = 8.78 + 0.05 * (i - 2)
        arrow(ax, (tx, ty + 0.04), (target_x, 5.00), C["orange"], lw=0.9, ms=8, connectionstyle="arc3,rad=0.13")
    box(
        ax,
        (8.05, 4.78),
        1.48,
        0.56,
        "tapped features:\npool1 pool2 pool3\nconv4 conv5",
        fc=C["pale_orange"],
        ec=C["orange"],
        fontsize=6.2,
        radius=0.035,
    )
    rows.append(["layer features", 8.05, 4.78, 1.48, 0.56])
    arrow(ax, (8.79, 4.76), (9.17, 4.35), C["orange"], lw=0.9, ms=9)

    arrow(ax, (7.98, 3.75), (8.50, 3.75), C["gray"], ms=13)
    box(ax, (8.62, 3.22), 1.20, 1.06, "flattened\nfeature\nvector", fc=C["pale_blue"], ec=C["blue"], fontsize=8.3, radius=0.035)
    rows.append(["flattened feature vector", 8.62, 3.22, 1.20, 1.06])
    arrow(ax, (9.96, 3.75), (10.42, 3.75), C["gray"], ms=14)

    box(ax, (10.50, 3.23), 1.48, 1.04, "SVM\nclassifier", fc=C["pale_orange"], ec=C["orange"], fontsize=11.0, radius=0.035)
    rows.append(["SVM classifier", 10.50, 3.23, 1.48, 1.04])
    arrow(ax, (12.08, 3.75), (12.50, 3.75), C["orange"], ms=14)
    box(ax, (12.58, 3.23), 0.72, 1.04, "fault\nclass", fc="white", ec=C["orange"], fontsize=9.6, radius=0.035)
    rows.append(["fault class", 12.58, 3.23, 0.72, 1.04])

    write_csv("full_system_cnn_svm", rows, ["element", "x", "y", "width", "height"])
    fig.savefig(OUT / "full_system_cnn_svm.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUT / "full_system_cnn_svm.pdf", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def _read_confusion_matrix(stem):
    rows = read_csv_dict(stem)
    matrix = []
    for row in rows:
        matrix.append([float(row[label]) for label in CLASS_LABELS])
    return np.array(matrix, dtype=float)


def _draw_confusion(ax, matrix, title, panel, normalized=False):
    data = matrix.astype(float)
    if normalized:
        row_sum = data.sum(axis=1, keepdims=True)
        data = 100.0 * np.divide(data, row_sum, out=np.zeros_like(data), where=row_sum != 0)
    im = ax.imshow(data, cmap="Blues", vmin=0, vmax=100 if normalized else max(1, data.max()))
    ax.set_title(f"{panel} {title}", fontsize=10.5, pad=8, loc="left")
    ax.set_xticks(np.arange(len(CLASS_LABELS)), CLASS_LABELS, rotation=45, ha="right", fontsize=7.8)
    ax.set_yticks(np.arange(len(CLASS_LABELS)), CLASS_LABELS, fontsize=7.8)
    if normalized:
        ax.set_xlim(-0.5, len(CLASS_LABELS) - 0.08)
    ax.set_xlabel("Predicted class", fontsize=9)
    ax.set_ylabel("True class", fontsize=9)
    threshold = data.max() * 0.55 if data.max() > 0 else 0
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            value = data[i, j]
            label = f"{value:.2f}" if normalized else f"{int(round(value))}"
            if np.isclose(value, 0.0):
                label = "0"
            elif normalized and np.isclose(value, 100.0):
                label = "100"
            ax.text(j, i, label, ha="center", va="center", fontsize=6.1 if normalized else 6.8, color="white" if value > threshold else C["ink"])
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return im


def figure_confusion_pair(source_stem, output_stem, model_title):
    matrix = _read_confusion_matrix(source_stem)
    fig = plt.figure(figsize=(9.3, 4.45))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.18])
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])]
    im0 = _draw_confusion(axes[0], matrix, f"{model_title}: counts", "(a)", normalized=False)
    im1 = _draw_confusion(axes[1], matrix, f"{model_title}: normalized (%)", "(b)", normalized=True)
    fig.colorbar(im0, ax=axes[0], fraction=0.040, pad=0.025)
    fig.colorbar(im1, ax=axes[1], fraction=0.040, pad=0.025)
    fig.subplots_adjust(left=0.065, right=0.992, top=0.86, bottom=0.20, wspace=0.18)
    rows = []
    for i, true_label in enumerate(CLASS_LABELS):
        for j, pred_label in enumerate(CLASS_LABELS):
            fraction = matrix[i, j] / matrix[i].sum() if matrix[i].sum() else 0
            rows.append([true_label, pred_label, int(matrix[i, j]), fraction, 100.0 * fraction])
    write_csv(output_stem, rows, ["true_class", "predicted_class", "count", "normalized_fraction", "normalized_percent"])
    save_vector(fig, output_stem)


def figure_all_confusion_matrices():
    specs = [
        ("result_confusion_linear_statistical_svm", "confusion_statistical_svm_linear", "Statistical features + linear SVM"),
        ("result_confusion_rbf_statistical_svm", "confusion_statistical_svm_rbf", "Statistical features + RBF SVM"),
        ("result_confusion_cnn", "confusion_cnn", "CNN classifier"),
        ("result_confusion_linear_cnn_svm", "confusion_cnn_svm_linear", "CNN features + linear SVM"),
        ("result_confusion_rbf_cnn_svm", "confusion_cnn_svm_rbf", "CNN features + RBF SVM"),
    ]
    for source_stem, output_stem, title in specs:
        if (OUT / f"{source_stem}.csv").exists():
            figure_confusion_pair(source_stem, output_stem, title)


def figure_tsne_feature_spaces():
    stat_path = OUT / "result_statistical_features_test.csv"
    cnn_path = OUT / "result_cnn_features_test.csv"
    labels_path = OUT / "result_test_labels.csv"
    if not (stat_path.exists() and cnn_path.exists() and labels_path.exists()):
        return

    stat_features = np.loadtxt(stat_path, delimiter=",")
    cnn_features = np.loadtxt(cnn_path, delimiter=",")
    labels = np.loadtxt(labels_path, delimiter=",").astype(int)

    def embed(features):
        scaled = StandardScaler().fit_transform(features)
        return TSNE(n_components=2, perplexity=30, init="pca", learning_rate="auto", random_state=7).fit_transform(scaled)

    stat_emb = embed(stat_features)
    cnn_emb = embed(cnn_features)

    fig, axes = plt.subplots(1, 2, figsize=(8.8, 4.0))
    palette = plt.get_cmap("tab10").colors
    for ax, emb, title, panel in [
        (axes[0], stat_emb, "Statistical features", "(a)"),
        (axes[1], cnn_emb, "CNN latent features", "(b)"),
    ]:
        for class_id, label in enumerate(CLASS_LABELS):
            mask = labels == class_id
            ax.scatter(emb[mask, 0], emb[mask, 1], s=12, color=palette[class_id % 10], alpha=0.78, edgecolor="white", linewidth=0.25)
        ax.set_title(title, fontsize=11.5)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[["top", "right", "bottom", "left"]].set_visible(False)
        ax.text(0.02, 0.98, panel, transform=ax.transAxes, ha="left", va="top", fontsize=12, weight="bold")

    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=palette[i % 10], markeredgecolor="white", markersize=6, label=label)
        for i, label in enumerate(CLASS_LABELS)
    ]
    fig.legend(handles=handles, loc="center right", frameon=False, fontsize=8.5, bbox_to_anchor=(1.01, 0.50))
    fig.subplots_adjust(left=0.04, right=0.86, top=0.88, bottom=0.06, wspace=0.08)

    rows = []
    for name, emb in [("statistical", stat_emb), ("cnn", cnn_emb)]:
        for idx, (x, y) in enumerate(emb):
            rows.append([name, idx, CLASS_LABELS[labels[idx]], x, y])
    write_csv("result_tsne_feature_spaces", rows, ["feature_space", "sample_index", "class", "tsne_1", "tsne_2"])
    save_vector(fig, "result_tsne_feature_spaces")


def figure_ablation_accuracy_boxplot():
    if ABLATION_DIR is None:
        return
    data_path = ABLATION_DIR / "ablation_accuracy_long.csv"
    if not data_path.exists():
        return
    data = pd.read_csv(data_path)
    selected = [
        ("cnn_softmax", "CNN\nsoftmax"),
        ("cnn_layer__pool2__linear__raw", "pool2\nlinear\nraw"),
        ("cnn_layer__pool2__linear__standardized", "pool2\nlinear\nstd."),
        ("cnn_layer__pool1__linear__standardized", "pool1\nlinear\nstd."),
        ("cnn_layer__pool3__linear__raw", "pool3\nlinear\nraw"),
        ("cnn_layer__flatten__linear__raw", "flatten\nlinear\nraw"),
    ]
    values = []
    labels = []
    rows = []
    for model_id, label in selected:
        vals = data.loc[data["model_id"] == model_id, "test_accuracy_percent"].dropna().to_numpy()
        if vals.size == 0:
            continue
        values.append(vals)
        labels.append(label)
        rows.append([model_id, label.replace("\n", " "), vals.mean(), vals.std(ddof=1), vals.min(), np.median(vals), vals.max()])

    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    bp = ax.boxplot(values, patch_artist=True, widths=0.58, showmeans=False)
    colors = [C["light_gray"], C["pale_orange"], C["pale_orange"], C["pale_blue"], C["pale_green"], "#EFEFEF"]
    for patch, color in zip(bp["boxes"], colors):
        patch.set(facecolor=color, edgecolor=C["ink"], linewidth=1.2)
    for key in ["whiskers", "caps", "medians"]:
        for artist in bp[key]:
            artist.set(color=C["ink"], linewidth=1.2)
    ax.set_xticks(range(1, len(labels) + 1), labels, fontsize=9.2)
    ax.set_ylabel("Test accuracy across 46 runs (%)", fontsize=10.5)
    ax.tick_params(axis="y", labelsize=9.5)
    ax.set_ylim(89, 100)
    ax.set_yticks([90, 92, 94, 96, 98, 100])
    ax.grid(axis="y", color="#B0B0B0", alpha=0.35, lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Intermediate CNN features reduce dispersion across runs", fontsize=10.5, color=C["ink"], pad=8)
    write_csv("ablation_accuracy_boxplot", rows, ["model_id", "label", "mean", "std", "min", "median", "max"])
    save_vector(fig, "ablation_accuracy_boxplot")


def figure_ablation_layer_heatmap():
    if ABLATION_DIR is None:
        return
    summary_path = ABLATION_DIR / "ablation_summary.csv"
    if not summary_path.exists():
        return
    summary = pd.read_csv(summary_path)
    layers = ["pool1", "pool2", "pool3", "conv4", "conv5", "flatten", "dense32"]
    columns = [
        ("linear", "raw", "linear\nraw"),
        ("linear", "standardized", "linear\nstd."),
        ("rbf", "raw", "RBF\nraw"),
        ("rbf", "standardized", "RBF\nstd."),
    ]
    matrix = np.full((len(layers), len(columns)), np.nan)
    rows = []
    for i, layer in enumerate(layers):
        for j, (kernel, norm, label) in enumerate(columns):
            match = summary[
                (summary["layer"] == layer)
                & (summary["kernel"] == kernel)
                & (summary["normalization"] == norm)
            ]
            if not match.empty:
                value = float(match.iloc[0]["mean_test_accuracy_percent"])
                matrix[i, j] = value
                rows.append([layer, kernel, norm, value, float(match.iloc[0]["std_test_accuracy_percent"])])

    display_matrix = matrix.T
    fig, ax = plt.subplots(figsize=(8.4, 2.85))
    im = ax.imshow(display_matrix, cmap="YlGnBu", vmin=96.0, vmax=99.4, aspect="auto")
    ax.set_xticks(range(len(layers)), layers, fontsize=9.2)
    ax.set_yticks(range(len(columns)), [item[2].replace("\n", " ") for item in columns], fontsize=9.0)
    ax.set_xlabel("CNN feature layer", fontsize=9.5)
    ax.set_ylabel("SVM setting", fontsize=9.5)
    for i in range(display_matrix.shape[0]):
        for j in range(display_matrix.shape[1]):
            if np.isfinite(display_matrix[i, j]):
                color = "white" if display_matrix[i, j] > 98.85 else C["ink"]
                ax.text(j, i, f"{display_matrix[i, j]:.2f}", ha="center", va="center", fontsize=8.0, color=color)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("Mean test accuracy (%)", fontsize=9.5)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.subplots_adjust(left=0.11, right=0.94, top=0.92, bottom=0.20)
    write_csv("ablation_layer_heatmap", rows, ["layer", "kernel", "normalization", "mean_accuracy", "std_accuracy"])
    save_vector(fig, "ablation_layer_heatmap")


if __name__ == "__main__":
    figure_da_vinci_bearing()
    figure_bearing_components()
    figure_convolution_layer()
    figure_svm_hyperplane()
    figure_svm_kernel_mapping()
    figure_case_flowchart()
    figure_experimental_setup()
    figure_full_system()
    figure_all_confusion_matrices()
    figure_tsne_feature_spaces()
    figure_ablation_accuracy_boxplot()
    figure_ablation_layer_heatmap()
    print("Generated figures in", OUT)

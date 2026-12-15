# -*- coding: utf-8 -*-
"""confusion_matrices: five confusion matrices of the single-run models.

(a) statistical features + linear SVM   (b) statistical features + RBF SVM
(c) CNN classifier                      (d) CNN flatten features + linear SVM
(e) CNN flatten features + RBF SVM

Each cell prints the number of test windows; the color is the row-normalized
percentage, with one colorbar shared by the five panels.

Data: result_confusion_*.csv in the folder of the single-partition comparison
(datasources.RESULTS), with the counts written by code/core_single.py.
The accuracy printed above each panel is the trace of the matrix divided by its
sum and is checked against result_accuracy_summary.csv.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

import figstyle as fs
import datasources as ds

NAME = "confusion_matrices"

PANELS = [
    # panel, csv with the counts, model name in result_accuracy_summary.csv
    ("(a)", "result_confusion_linear_statistical_svm.csv", "Statistical features + linear SVM"),
    ("(b)", "result_confusion_rbf_statistical_svm.csv", "Statistical features + RBF SVM"),
    ("(c)", "result_confusion_cnn.csv", "CNN classifier"),
    ("(d)", "result_confusion_linear_cnn_svm.csv", "CNN features + linear SVM"),
    ("(e)", "result_confusion_rbf_cnn_svm.csv", "CNN features + RBF SVM"),
]

# Layout in millimeters (figure drawn at print size, 170 mm wide) --------------
W = 170.0
LEFT = 14.5          # room for the true-class tick labels and the y label
GAP = 4.0            # horizontal gap between matrices
RIGHT = 0.8
TOP = 5.2            # room for the panel label
XLAB = 15.5          # room under a matrix: predicted-class ticks + x label
ROWGAP = 6.5         # panel label of the second row
S = (W - LEFT - RIGHT - 2 * GAP) / 3.0      # side of one matrix
CBAR_GAP = 4.0
CBAR_W = 3.2
H = TOP + S + XLAB + ROWGAP + S + XLAB

CMAP = fs.CMAP_SEQ
ZERO_COLOR = "#b3b3b3"


def load_counts(csv_name):
    df = pd.read_csv(ds.result(csv_name), index_col=0)
    assert list(df.index) == fs.CLASS_LABELS and list(df.columns) == fs.CLASS_LABELS, csv_name
    return df.to_numpy(dtype=int)


def axes_mm(fig, x, y_top, w, h):
    """Axes with the top-left corner at (x, y_top) mm measured from the top-left."""
    return fig.add_axes([x / W, 1.0 - (y_top + h) / H, w / W, h / H])


def draw_matrix(ax, counts, show_ylabels):
    n = counts.shape[0]
    pct = 100.0 * counts / counts.sum(axis=1, keepdims=True)
    edges = np.arange(n + 1) - 0.5
    ax.pcolormesh(edges, edges, pct, cmap=CMAP, vmin=0, vmax=100,
                  edgecolors=fs.WHITE, linewidth=0.5)
    for i in range(n):
        for j in range(n):
            c = counts[i, j]
            if c == 0:
                color = ZERO_COLOR
            else:
                color = fs.WHITE if pct[i, j] > 55 else fs.INK
            ax.text(j, i, "%d" % c, ha="center", va="center",
                    fontsize=fs.FS_SMALL - 0.5, color=color)
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_aspect("equal")
    ax.grid(False)
    ax.tick_params(length=0, pad=2)
    ax.set_xticks(range(n))
    ax.set_xticklabels(fs.CLASS_LABELS, rotation=90, fontsize=fs.FS_LEGEND - 0.5)
    ax.set_yticks(range(n))
    if show_ylabels:
        ax.set_yticklabels(fs.CLASS_LABELS, fontsize=fs.FS_LEGEND - 0.5)
        ax.set_ylabel("True class", labelpad=2)
    else:
        ax.set_yticklabels([])
    ax.set_xlabel("Predicted class", labelpad=2)
    for sp in ax.spines.values():
        sp.set_linewidth(fs.LW_AXES)
        sp.set_color(fs.INK)


def main():
    summary = pd.read_csv(ds.result("result_accuracy_summary.csv")).set_index("model")
    fig = plt.figure(figsize=fs.size_mm(W, H))

    # second row: two matrices and the colorbar, centered under the first row
    row2_w = LEFT + 2 * S + GAP + CBAR_GAP + CBAR_W + 9.0
    row2_x0 = (W - row2_w) / 2.0
    positions = [
        (LEFT, TOP, True),
        (LEFT + S + GAP, TOP, False),
        (LEFT + 2 * (S + GAP), TOP, False),
        (row2_x0 + LEFT, TOP + S + XLAB + ROWGAP, True),
        (row2_x0 + LEFT + S + GAP, TOP + S + XLAB + ROWGAP, False),
    ]

    for (label, csv_name, model), (x, y, ylab) in zip(PANELS, positions):
        counts = load_counts(csv_name)
        acc = 100.0 * np.trace(counts) / counts.sum()
        ref = float(summary.loc[model, "test_accuracy_percent"])
        assert abs(acc - ref) < 1e-3, (model, acc, ref)
        print("%s %-36s n=%d  accuracy=%.2f%% (summary file: %.2f%%)"
              % (label, model, counts.sum(), acc, ref))
        ax = axes_mm(fig, x, y, S, S)
        draw_matrix(ax, counts, ylab)
        fs.panel_label(ax, label)
        ax.annotate("Accuracy %.2f%%" % acc, xy=(1.0, 1.0), xycoords="axes fraction",
                    xytext=(0, 3), textcoords="offset points", ha="right", va="bottom",
                    fontsize=fs.FS_LEGEND, color=fs.INK)

    # shared colorbar (vector: 100 flat steps), to the right of panel (e)
    x_cb = positions[4][0] + S + CBAR_GAP
    cax = axes_mm(fig, x_cb, positions[4][1], CBAR_W, S)
    for k in range(100):          # each step overlaps the next one: no seams
        cax.add_patch(Rectangle((0, k), 1, 2.0, fc=CMAP((k + 0.5) / 100.0), ec="none",
                                lw=0, zorder=1 + k * 1e-3))
    cax.set_xlim(0, 1)
    cax.set_ylim(0, 100)
    cax.grid(False)
    cax.set_xticks([])
    cax.yaxis.tick_right()
    cax.yaxis.set_label_position("right")
    cax.set_yticks([0, 20, 40, 60, 80, 100])
    cax.tick_params(axis="y", length=2.5, direction="out", labelsize=fs.FS_LEGEND - 0.5)
    cax.set_ylabel("Row-normalized percentage (%)", labelpad=3)
    for sp in cax.spines.values():
        sp.set_linewidth(fs.LW_AXES)

    fs.save(fig, NAME)


if __name__ == "__main__":
    main()

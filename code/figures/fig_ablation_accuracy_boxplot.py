# -*- coding: utf-8 -*-
"""ablation_accuracy_boxplot: test accuracy of the 46 training runs.

One panel with one row per configuration (the six of Table
"ablation-selected-results"). The accuracy axis ends at 100% and starts 0.5
points below the whisker of the CNN softmax row, rounded down to the grid of
the ticks, so that its box plot is shown in full (94% with the stored results). Every run is drawn as a point over its box; boxes
are quartiles and median, whiskers reach the most distant run within 1.5 IQR,
the diamond is the mean. The runs below the range are counted at the left edge,
with the lowest accuracy among them, and a mean below the range is written
there as well.

Data: ablation_accuracy_long.csv in the folder of tables (datasources.ABLATION),
with one row per run and configuration, written by
code/manuscript_numbers.py. The statistics are checked against
ablation_summary.csv.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

import figstyle as fs
import datasources as ds

NAME = "ablation_accuracy_boxplot"

# model_id in the CSV, row label, color of the series
CONFIGS = [
    ("cnn_softmax", "CNN softmax", fs.C_SOFTMAX),
    ("cnn_layer__pool2__linear__raw", "pool2 + linear SVM, raw", fs.C_POOL2),
    ("cnn_layer__pool2__linear__standardized", "pool2 + linear SVM, std.", fs.C_POOL2),
    ("cnn_layer__pool1__linear__standardized", "pool1 + linear SVM, std.", fs.C_OTHER),
    ("cnn_layer__pool3__linear__raw", "pool3 + linear SVM, raw", fs.C_OTHER),
    ("cnn_layer__flatten__linear__raw", "flatten + linear SVM, raw", fs.C_OTHER),
]
TOP_ACC = 100.0               # upper end of the accuracy axis
MARGIN = 0.5                  # space left of the whisker of the first row
TICK = 0.5                    # step of the ticks

W, H = 170.0, 70.0            # print size (mm)
LEFT, RIGHT, TOP, BOTTOM = 37.5, 3.0, 8.5, 10.5
BOX_H = 0.56
JITTER = 0.20


def load():
    long = pd.read_csv(ds.ablation("ablation_accuracy_long.csv"))
    summary = pd.read_csv(ds.ablation("ablation_summary.csv")).set_index("model_id")
    series = []
    for model_id, label, color in CONFIGS:
        vals = long.loc[long["model_id"] == model_id, "test_accuracy_percent"].to_numpy()
        ref = summary.loc[model_id]
        assert len(vals) == int(ref["runs"]) == 46, (model_id, len(vals))
        assert abs(vals.mean() - ref["mean_test_accuracy_percent"]) < 1e-6
        assert abs(vals.std(ddof=1) - ref["std_test_accuracy_percent"]) < 1e-6
        print("%-42s n=%d  mean=%.2f  std=%.2f  min=%.2f  median=%.2f  max=%.2f"
              % (model_id, len(vals), vals.mean(), vals.std(ddof=1), vals.min(),
                 np.median(vals), vals.max()))
        series.append((label, color, vals))
    return series


def draw(ax, series, jitter, xlim):
    n = len(series)
    for k, (label, color, vals) in enumerate(series):
        y = n - 1 - k
        q1, med, q3 = np.percentile(vals, [25, 50, 75])
        iqr = q3 - q1
        lo = vals[vals >= q1 - 1.5 * iqr].min()
        hi = vals[vals <= q3 + 1.5 * iqr].max()
        ax.plot([max(lo, xlim[0]), q1], [y, y], color=fs.INK, lw=fs.LW_DIAGRAM, zorder=2, solid_capstyle="butt")
        ax.plot([q3, hi], [y, y], color=fs.INK, lw=fs.LW_DIAGRAM, zorder=2, solid_capstyle="butt")
        ax.add_patch(Rectangle((q1, y - BOX_H / 2), iqr, BOX_H, fc=fs.mix(color, 0.22),
                               ec=fs.INK, lw=fs.LW_DIAGRAM, zorder=2))
        ax.plot([med, med], [y - BOX_H / 2, y + BOX_H / 2], color=fs.INK, lw=1.4, zorder=4,
                solid_capstyle="butt")
        ax.scatter(vals, y + jitter[k], s=5.5, color=color, edgecolors=fs.WHITE,
                   linewidths=0.2, zorder=3)
        mean = vals.mean()
        if mean >= xlim[0]:
            ax.scatter([mean], [y], s=20, marker="D", color=fs.WHITE, edgecolors=fs.INK,
                       linewidths=0.8, zorder=5)
        below = vals[vals < xlim[0]]
        if len(below):
            note = "%d run%s below %g%%, lowest %.2f%%" % (
                len(below), "" if len(below) == 1 else "s", xlim[0], below.min())
            if mean < xlim[0]:
                note += "; mean %.2f%%" % mean
            ax.annotate(note, xy=(0.0, y - BOX_H / 2 - 0.09), xycoords=("axes fraction", "data"),
                        xytext=(7, 0), textcoords="offset points", ha="left", va="top",
                        fontsize=fs.FS_SMALL, color=fs.MUTED)
            ax.annotate("", xy=(0.0, y - BOX_H / 2 - 0.24),
                        xycoords=("axes fraction", "data"),
                        xytext=(6, 0), textcoords="offset points",
                        arrowprops=dict(arrowstyle="-|>", lw=fs.LW_THIN, color=fs.MUTED,
                                        mutation_scale=5, shrinkA=0, shrinkB=0))
    ax.set_xlim(*xlim)
    ax.set_ylim(-0.85, n - 0.45)
    ax.set_yticks(range(n))
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Test accuracy (%)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def main():
    series = load()
    rng = np.random.RandomState(0)
    jitter = [rng.uniform(-JITTER, JITTER, size=len(v)) for _, _, v in series]

    fig = plt.figure(figsize=fs.size_mm(W, H))
    ax = fig.add_axes([LEFT / W, BOTTOM / H, (W - LEFT - RIGHT) / W, (H - TOP - BOTTOM) / H])

    first = series[0][2]                                   # CNN softmax
    q1, q3 = np.percentile(first, [25, 75])
    whisker = first[first >= q1 - 1.5 * (q3 - q1)].min()
    start = TICK * np.floor((whisker - MARGIN) / TICK)
    print("whisker of the first row at %.2f, axis from %g to %g" % (whisker, start, TOP_ACC))
    draw(ax, series, jitter, (start, TOP_ACC + 0.08))
    ax.set_yticklabels([s[0] for s in series][::-1])
    ax.set_xticks(np.arange(start, TOP_ACC + 0.01, TICK))
    ax.set_facecolor(fs.FILL)
    ax.grid(axis="x", color=fs.WHITE, linewidth=0.7)
    ax.legend(handles=[
        Line2D([], [], ls="none", marker="o", color=fs.MUTED, markersize=3.2,
               markeredgecolor=fs.WHITE, markeredgewidth=0.2, label="Single training run"),
        Line2D([], [], ls="none", marker="D", color=fs.WHITE, markeredgecolor=fs.INK,
               markeredgewidth=0.8, markersize=4.2, label="Mean of the 46 runs"),
    ], loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, handletextpad=0.3, borderpad=0.2,
        columnspacing=1.6, frameon=False)

    fs.save(fig, NAME)


if __name__ == "__main__":
    main()

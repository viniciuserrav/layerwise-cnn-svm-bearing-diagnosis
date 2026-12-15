# -*- coding: utf-8 -*-
"""ablation_accuracy_boxplot: test accuracy of the 46 training runs.

(a) full accuracy range            (b) detail of the range shaded in (a)

One row per configuration (the six of Table "ablation-selected-results").
Every run is drawn as a point over its box; boxes are quartiles and median,
whiskers reach the most distant run within 1.5 IQR, the diamond is the mean.
Runs that fall outside the range of panel (b) are counted at its left edge.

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
DETAIL = (97.0, 100.0)        # range of panel (b)

W, H = 170.0, 64.0            # print size (mm)
LEFT, RIGHT, TOP, BOTTOM = 37.5, 2.0, 5.2, 10.5
GAP = 7.0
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


def draw(ax, series, jitter, xlim, count_below=False):
    n = len(series)
    for k, (label, color, vals) in enumerate(series):
        y = n - 1 - k
        q1, med, q3 = np.percentile(vals, [25, 50, 75])
        iqr = q3 - q1
        lo = vals[vals >= q1 - 1.5 * iqr].min()
        hi = vals[vals <= q3 + 1.5 * iqr].max()
        ax.plot([lo, q1], [y, y], color=fs.INK, lw=fs.LW_DIAGRAM, zorder=2, solid_capstyle="butt")
        ax.plot([q3, hi], [y, y], color=fs.INK, lw=fs.LW_DIAGRAM, zorder=2, solid_capstyle="butt")
        ax.add_patch(Rectangle((q1, y - BOX_H / 2), iqr, BOX_H, fc=fs.mix(color, 0.22),
                               ec=fs.INK, lw=fs.LW_DIAGRAM, zorder=2))
        ax.plot([med, med], [y - BOX_H / 2, y + BOX_H / 2], color=fs.INK, lw=1.4, zorder=4,
                solid_capstyle="butt")
        ax.scatter(vals, y + jitter[k], s=5.5, color=color, edgecolors=fs.WHITE,
                   linewidths=0.2, zorder=3)
        ax.scatter([vals.mean()], [y], s=20, marker="D", color=fs.WHITE, edgecolors=fs.INK,
                   linewidths=0.8, zorder=5)
        if count_below:
            below = int((vals < xlim[0]).sum())
            if below:
                ax.annotate("%d run%s below %g%%" % (below, "" if below == 1 else "s", xlim[0]),
                            xy=(0.0, y - BOX_H / 2 - 0.04), xycoords=("axes fraction", "data"),
                            xytext=(7, 0), textcoords="offset points", ha="left", va="top",
                            fontsize=fs.FS_SMALL, color=fs.MUTED)
                ax.annotate("", xy=(0.0, y - BOX_H / 2 - 0.19),
                            xycoords=("axes fraction", "data"),
                            xytext=(6, 0), textcoords="offset points",
                            arrowprops=dict(arrowstyle="-|>", lw=fs.LW_THIN, color=fs.MUTED,
                                            mutation_scale=5, shrinkA=0, shrinkB=0))
    ax.set_xlim(*xlim)
    ax.set_ylim(-0.6, n - 0.4)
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
    pw = (W - LEFT - RIGHT - GAP) / 2.0
    ph = H - TOP - BOTTOM
    ax_a = fig.add_axes([LEFT / W, BOTTOM / H, pw / W, ph / H])
    ax_b = fig.add_axes([(LEFT + pw + GAP) / W, BOTTOM / H, pw / W, ph / H])

    lowest = min(v.min() for _, _, v in series)
    step = 5.0 if lowest >= 50.0 else 10.0                 # wider ticks when a run stays near the chance level
    full = (step * np.floor((lowest - 0.5) / step), 100.6)
    ax_a.axvspan(DETAIL[0], full[1], color=fs.FILL, lw=0, zorder=0)
    draw(ax_a, series, jitter, full)
    ax_a.set_yticklabels([s[0] for s in series][::-1])
    ax_a.set_xticks(np.arange(full[0], 100.1, step))
    fs.panel_label(ax_a, "(a)")
    ax_a.legend(handles=[
        Line2D([], [], ls="none", marker="o", color=fs.MUTED, markersize=3.2,
               markeredgecolor=fs.WHITE, markeredgewidth=0.2, label="Single training run"),
        Line2D([], [], ls="none", marker="D", color=fs.WHITE, markeredgecolor=fs.INK,
               markeredgewidth=0.8, markersize=4.2, label="Mean of the 46 runs"),
    ], loc="lower left", bbox_to_anchor=(0.2, 0.02), handletextpad=0.3, borderpad=0.2,
        labelspacing=0.35)

    draw(ax_b, series, jitter, (DETAIL[0], DETAIL[1] + 0.06), count_below=True)
    ax_b.set_yticklabels([])
    ax_b.set_xticks(np.arange(DETAIL[0], DETAIL[1] + 0.01, 0.5))
    ax_b.set_facecolor(fs.FILL)
    ax_b.grid(axis="x", color=fs.WHITE, linewidth=0.7)
    fs.panel_label(ax_b, "(b)")

    fs.save(fig, NAME)


if __name__ == "__main__":
    main()

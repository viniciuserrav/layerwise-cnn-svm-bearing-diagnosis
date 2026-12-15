# -*- coding: utf-8 -*-
"""ablation_layer_heatmap: mean test accuracy of the layer-wise ablation.

Rows: SVM kernel and input scaling. Columns: CNN layer supplying the features,
in network order, with the dimension of the flattened feature vector. Each cell
prints the mean over the 46 runs (and, in a second line, the standard
deviation); the color encodes the mean with one sequential colormap. The
configuration with the highest mean is outlined.

Data: ablation_summary.csv in the folder of tables (datasources.ABLATION), written
by code/manuscript_numbers.py.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

import figstyle as fs
import datasources as ds

NAME = "ablation_layer_heatmap"

LAYERS = ["pool1", "pool2", "pool3", "conv4", "conv5", "flatten", "dense32"]
SETTINGS = [
    ("linear", "raw", "Linear SVM, raw"),
    ("linear", "standardized", "Linear SVM, standardized"),
    ("rbf", "raw", "RBF SVM, raw"),
    ("rbf", "standardized", "RBF SVM, standardized"),
]
SHOW_STD = True               # second line of each cell: standard deviation of the 46 runs

W, H = 170.0, 54.0            # print size (mm)
LEFT, RIGHT, TOP, BOTTOM = 37.0, 17.0, 1.0, 15.5
CBAR_GAP, CBAR_W = 3.0, 3.2
CMAP = fs.CMAP_SEQ


def load():
    summary = pd.read_csv(ds.ablation("ablation_summary.csv"))
    mean = np.full((len(SETTINGS), len(LAYERS)), np.nan)
    std = np.full_like(mean, np.nan)
    dims = {}
    for j, layer in enumerate(LAYERS):
        for i, (kernel, norm, _) in enumerate(SETTINGS):
            row = summary[(summary["layer"] == layer) & (summary["kernel"] == kernel)
                          & (summary["normalization"] == norm)]
            assert len(row) == 1 and int(row.iloc[0]["runs"]) == 46, (layer, kernel, norm)
            mean[i, j] = row.iloc[0]["mean_test_accuracy_percent"]
            std[i, j] = row.iloc[0]["std_test_accuracy_percent"]
            dims[layer] = int(row.iloc[0]["feature_dim"])
    return mean, std, dims


def main():
    mean, std, dims = load()
    vmin = np.floor(mean.min() * 2.0) / 2.0
    vmax = np.ceil(mean.max() * 2.0) / 2.0
    print("mean range %.2f-%.2f -> color scale %.1f-%.1f" % (mean.min(), mean.max(), vmin, vmax))

    fig = plt.figure(figsize=fs.size_mm(W, H))
    ax = fig.add_axes([LEFT / W, BOTTOM / H, (W - LEFT - RIGHT) / W, (H - TOP - BOTTOM) / H])
    nr, nc = mean.shape
    ax.pcolormesh(np.arange(nc + 1) - 0.5, np.arange(nr + 1) - 0.5, mean, cmap=CMAP,
                  vmin=vmin, vmax=vmax, edgecolors=fs.WHITE, linewidth=0.8)
    for i in range(nr):
        for j in range(nc):
            frac = (mean[i, j] - vmin) / (vmax - vmin)
            color = fs.WHITE if frac > 0.6 else fs.INK
            if SHOW_STD:
                ax.text(j, i - 0.13, "%.2f" % mean[i, j], ha="center", va="center",
                        fontsize=fs.FS_TICK, color=color)
                ax.text(j, i + 0.26, "± %.2f" % std[i, j], ha="center", va="center",
                        fontsize=fs.FS_SMALL, color=color)
            else:
                ax.text(j, i, "%.2f" % mean[i, j], ha="center", va="center",
                        fontsize=fs.FS_TICK, color=color)
    bi, bj = np.unravel_index(np.argmax(mean), mean.shape)
    print("highest mean: %s, %s = %.2f" % (LAYERS[bj], SETTINGS[bi][2], mean[bi, bj]))
    ax.add_patch(Rectangle((bj - 0.5, bi - 0.5), 1, 1, fill=False, ec=fs.INK, lw=1.2,
                           zorder=5, joinstyle="miter"))

    ax.set_xlim(-0.5, nc - 0.5)
    ax.set_ylim(nr - 0.5, -0.5)
    ax.grid(False)
    ax.tick_params(length=0, pad=3)
    ax.set_xticks(range(nc))
    ax.set_xticklabels(["%s\n%d" % (layer, dims[layer]) for layer in LAYERS], linespacing=1.25)
    ax.set_yticks(range(nr))
    ax.set_yticklabels([s[2] for s in SETTINGS])
    ax.set_xlabel("CNN layer supplying the features and dimension of the flattened vector",
                  labelpad=3)
    for sp in ax.spines.values():
        sp.set_visible(False)

    x_cb = W - RIGHT + CBAR_GAP
    cax = fig.add_axes([x_cb / W, BOTTOM / H, CBAR_W / W, (H - TOP - BOTTOM) / H])
    n = 100
    step = (vmax - vmin) / n
    for k in range(n):            # each step overlaps the next one: no seams
        cax.add_patch(Rectangle((0, vmin + k * step), 1, 2 * step, fc=CMAP((k + 0.5) / n),
                                ec="none", lw=0, zorder=1 + k * 1e-3))
    cax.set_xlim(0, 1)
    cax.set_ylim(vmin, vmax)
    cax.grid(False)
    cax.set_xticks([])
    cax.yaxis.tick_right()
    cax.yaxis.set_label_position("right")
    cax.set_yticks(np.arange(vmin, vmax + 1e-9, 0.5))
    cax.tick_params(axis="y", length=2.5, direction="out", labelsize=fs.FS_LEGEND)
    cax.set_ylabel("Mean test accuracy (%)", labelpad=3)
    for sp in cax.spines.values():
        sp.set_linewidth(fs.LW_AXES)

    fs.save(fig, NAME)


if __name__ == "__main__":
    main()

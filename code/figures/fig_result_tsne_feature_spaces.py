# -*- coding: utf-8 -*-
"""result_tsne_feature_spaces: t-SNE of the test windows of the single-partition comparison.

(a) five statistical features      (b) 32-dimensional CNN latent (flatten) features

One color per class (matplotlib tab10), round markers with a white rim and partial
opacity, panels without frame, a title above each panel, and the legend at the right.
The ten classes need ten colors, so this figure does not use the Okabe-Ito palette of
the other figures.

Data: the feature files of the single-partition comparison (datasources.RESULTS),
result_statistical_features_test.csv and result_cnn_features_test.csv, embedded
with StandardScaler + TSNE(perplexity=30, init="pca", learning_rate="auto",
random_state=7). The coordinates are stored in result_tsne_feature_spaces.csv,
in the same folder, and are read from it in later runs. `--recompute` runs
t-SNE again from the feature files.
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import figstyle as fs
import datasources as ds

NAME = "result_tsne_feature_spaces"

# Original canvas: 8.8 x 4.0 in, cropped to 217.3 mm. K brings it to the text block.
K = 0.775
FIGSIZE = (8.8 * K, 4.0 * K)
MARKER_AREA = 12.0 * K * K          # points^2, as in the original after scaling
ALPHA = 0.78
PALETTE = plt.get_cmap("tab10").colors


STORED = os.path.join(ds.RESULTS, "result_tsne_feature_spaces.csv")


def stored_embedding():
    df = pd.read_csv(STORED)
    out = {}
    for space in ("statistical", "cnn"):
        part = df[df["feature_space"] == space].sort_values("sample_index")
        out[space] = (part[["tsne_1", "tsne_2"]].to_numpy(), part["class"].to_numpy())
    return out


def recomputed_embedding():
    from sklearn.manifold import TSNE
    from sklearn.preprocessing import StandardScaler
    labels = np.loadtxt(ds.result("result_test_labels.csv"), delimiter=",").astype(int)
    names = np.array(fs.CLASS_LABELS)[labels]
    out, rows = {}, []
    for space, csv_name in (("statistical", "result_statistical_features_test.csv"),
                            ("cnn", "result_cnn_features_test.csv")):
        x = StandardScaler().fit_transform(np.loadtxt(ds.result(csv_name), delimiter=","))
        emb = TSNE(n_components=2, perplexity=30, init="pca", learning_rate="auto",
                   random_state=7).fit_transform(x)
        out[space] = (emb, names)
        rows.append(pd.DataFrame({"feature_space": space, "sample_index": np.arange(len(emb)), "class": names,
                                  "tsne_1": emb[:, 0], "tsne_2": emb[:, 1]}))
    pd.concat(rows).to_csv(STORED, index=False)
    return out


def main():
    recompute = "--recompute" in sys.argv or not os.path.exists(STORED)
    data = recomputed_embedding() if recompute else stored_embedding()
    for space, (emb, names) in data.items():
        counts = pd.Series(names).value_counts()
        print("%-12s points=%d  classes=%d  Normal=%d" % (space, len(emb), counts.size,
                                                         counts["Normal"]))

    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE)
    for ax, space, title, panel in ((axes[0], "statistical", "Statistical features", "(a)"),
                                    (axes[1], "cnn", "CNN latent features", "(b)")):
        emb, names = data[space]
        for class_id, label in enumerate(fs.CLASS_LABELS):      # same drawing order as the original
            mask = names == label
            ax.scatter(emb[mask, 0], emb[mask, 1], s=MARKER_AREA, color=PALETTE[class_id],
                       alpha=ALPHA, edgecolor="white", linewidth=0.25 * K)
        ax.set_title(title, fontsize=fs.FS_LABEL)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for side in ("top", "right", "bottom", "left"):
            ax.spines[side].set_visible(False)
        ax.text(0.02, 0.98, panel, transform=ax.transAxes, ha="left", va="top",
                fontsize=fs.FS_LABEL, weight="bold")

    handles = [Line2D([0], [0], marker="o", color="none", markerfacecolor=PALETTE[i],
                      markeredgecolor="white", markersize=6.0 * K + 0.6, label=label)
               for i, label in enumerate(fs.CLASS_LABELS)]
    fig.legend(handles=handles, loc="center right", frameon=False, fontsize=fs.FS_LEGEND,
               bbox_to_anchor=(1.01, 0.50), handletextpad=0.3, labelspacing=0.55)
    fig.subplots_adjust(left=0.04, right=0.86, top=0.88, bottom=0.06, wspace=0.08)
    fs.save(fig, NAME, tight=True, pad_inches=0.03)


if __name__ == "__main__":
    main()

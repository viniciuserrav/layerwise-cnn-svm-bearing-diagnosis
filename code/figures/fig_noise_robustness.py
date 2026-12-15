# -*- coding: utf-8 -*-
"""noise_robustness: test accuracy under four disturbances added to the test windows.

(a) white Gaussian noise   (b) pink noise   (c) brown noise   (d) 12-bit quantization

Each point is the mean over ten trainings; the vertical bar is the 95% bootstrap
interval of that mean.
The three readers of the proposed network share every trained network. When the
runs of the reference models exist, WDCNN and the one-dimensional ResNet18 are drawn
in gray with their own softmax classifiers.

Data: noise_curves.csv in the folder of tables (datasources.ABLATION), written by
code/manuscript_numbers.py (nothing is typed by hand here).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator

import figstyle as fs
import datasources as ds

NAME = "noise_robustness"
CSV = ds.ablation("noise_curves.csv")

SERIES = [  # model, reader, label, color, marker, line style
    ("cnn", "pool2", "pool2 + linear SVM", fs.C_POOL2, "o", "-"),
    ("cnn", "dense32", "dense32 + linear SVM", fs.C_DENSE32, "s", "-"),
    ("cnn", "softmax", "CNN softmax", fs.C_SOFTMAX, "^", (0, (3.2, 1.6))),
    ("wdcnn", "softmax", "WDCNN", fs.MUTED, "D", (0, (4, 1.6))),
    ("resnet18", "softmax", "1-D ResNet18", fs.MUTED, "v", (0, (1, 1.4))),
]
PANELS = [("white", "(a) White Gaussian noise"), ("pink", "(b) Pink noise"),
          ("brown", "(c) Brown noise"), ("quantization", "(d) 12-bit quantization")]
W, H = 170.0, 118.0          # print size (mm)


def main():
    df = pd.read_csv(CSV)
    present = [s for s in SERIES if ((df.model == s[0]) & (df.reader == s[1])).any()]
    fig, axes = plt.subplots(2, 2, figsize=fs.size_mm(W, H), sharey=True)
    for ax, (kind, title) in zip(axes.ravel(), PANELS):
        sub = df[df.kind == kind]
        for model, reader, label, color, marker, ls in present:
            s = sub[(sub.model == model) & (sub.reader == reader)]
            x = 100.0 * s["level"].to_numpy() if kind == "quantization" else s["level"].to_numpy()
            order = np.argsort(x)
            x, m = x[order], s["mean"].to_numpy()[order]
            lo, hi = s["ci_lo"].to_numpy()[order], s["ci_hi"].to_numpy()[order]
            main_series = model == "cnn"
            ax.errorbar(x, m, yerr=[m - lo, hi - m] if main_series else None, color=color, ls=ls,
                        marker=marker, ms=3.6 if main_series else 3.0, mfc=color if main_series else fs.WHITE,
                        mec=color, mew=0.7, lw=fs.LW if main_series else 0.9, elinewidth=0.7, capsize=1.6,
                        capthick=0.7, zorder=4 if reader == "pool2" else 3)
            print("%-12s %-8s %-8s" % (kind, model, reader), " ".join("%.1f" % v for v in m))
        ax.axhline(10.0, color=fs.MUTED, lw=fs.LW_THIN, ls=(0, (2, 2)), zorder=1)
        if kind == "quantization":
            ax.set_xscale("log")
            ticks = [0.05, 0.1, 0.2, 0.35, 1, 3, 10, 100]
            ax.xaxis.set_major_locator(FixedLocator(ticks))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.set_xticklabels(["0.05", "0.1", "0.2", "0.35", "1", "3", "10", "100"])
            ax.set_xlim(0.037, 135)
            ax.set_xlabel("Record peak (% of the converter full scale)")
            ax.text(0.041, 12.0, "chance level", fontsize=fs.FS_SMALL, color=fs.MUTED, ha="left", va="bottom")
        else:
            ax.set_xticks([-5, 0, 5, 10, 20, 30])
            ax.set_xlim(-7, 32)
            ax.set_xlabel("Signal-to-noise ratio (dB)")
        ax.set_ylim(0, 103)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        fs.clean_axes(ax, grid=True)
        ax.grid(axis="x", visible=False)
        fs.panel_label(ax, title)
    for ax in axes[:, 0]:
        ax.set_ylabel("Test accuracy (%)")
    handles = [Line2D([], [], color=c, ls=ls, marker=mk, ms=3.6 if mo == "cnn" else 3.0,
                      mfc=c if mo == "cnn" else fs.WHITE, mec=c, mew=0.7,
                      lw=fs.LW if mo == "cnn" else 0.9, label=lab)
               for mo, _, lab, c, mk, ls in present]
    axes[0, 0].legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 0.13), handlelength=2.6)
    fig.subplots_adjust(left=0.075, right=0.995, top=0.955, bottom=0.085, wspace=0.07, hspace=0.36)
    fs.save(fig, NAME, tight=False)


if __name__ == "__main__":
    main()

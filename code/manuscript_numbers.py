# -*- coding: utf-8 -*-
"""Print every CWRU number of the manuscript from the stored runs, and write the tables read by the figures.

Runs read from the results folder (default: results/cwru, or the first argument):
    single_run/            single-partition comparison (core_single.py)
    ablation/              46 fixed-budget trainings (core_ablation.py)
    trainings/cnn_*        ten trainings with early stopping, selection, and disturbances (core.py)
    trainings/wdcnn_*, trainings/resnet18_*     reference networks (core.py)
    lolo/                  leave-one-load-out, four loads and three seeds (core_lolo.py)

Tables written to the subfolder tables/: ablation_accuracy_long.csv, ablation_summary.csv,
noise_curves.csv, and manuscript_numbers.json. Values are rounded half up to two decimals. Intervals are
95% percentile bootstrap intervals of the mean (10,000 resamples, fixed seed). The corrected resampled
t-test follows Nadeau and Bengio (2003) with the ratio 0.25 between test and training windows.
"""
import glob
import json
import os
import sys
from decimal import ROUND_HALF_UP, Decimal

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "results", "cwru")
OUT = os.path.join(BASE, "tables")
DIMS = {"pool1": 9664, "pool2": 3168, "pool3": 900, "conv4": 240, "conv5": 32, "dense32": 32}
TEST_OVER_TRAIN = 0.25
RES = {}


def r2(x):
    return str(Decimal(repr(round(float(x), 6))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def neg(s):
    return "$-$" + s[1:] if s.startswith("-") else s


def ci(v, seed=20261210):
    v = np.asarray(v, float)
    b = np.random.default_rng(seed).choice(v, size=(10000, len(v)), replace=True).mean(axis=1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def ms(v):
    v = np.asarray(v, float)
    return "$%s\\pm%s$" % (r2(v.mean()), r2(v.std(ddof=1)))


def full(v):
    v = np.asarray(v, float)
    return "%s & %s & %s & %s" % (ms(v), r2(v.min()), r2(np.median(v)), r2(v.max()))


def paired(d, corrected=True):
    """Mean, median, bootstrap interval, signs, and tests of the paired differences d."""
    d = np.asarray(d, float)
    lo, hi = ci(d)
    out = {"n": len(d), "mean": d.mean(), "median": float(np.median(d)), "ci_lo": lo, "ci_hi": hi,
           "positive": int((d > 0).sum()), "zero": int((d == 0).sum()), "negative": int((d < 0).sum()),
           "min": d.min(), "max": d.max(), "p_t": float(stats.ttest_1samp(d, 0.0).pvalue)}
    if corrected:
        t = d.mean() / np.sqrt((1.0 / len(d) + TEST_OVER_TRAIN) * d.var(ddof=1))
        out["p_corrected"] = float(2 * stats.t.sf(abs(t), len(d) - 1))
    return {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in out.items()}


def show(name, d, corrected=True):
    p = paired(d, corrected)
    RES[name] = p
    txt = "%-34s mean %s median %s CI %s to %s | +/0/- %d/%d/%d | min %s max %s | p_t %.2g" % (
        name, r2(p["mean"]), r2(p["median"]), r2(p["ci_lo"]), r2(p["ci_hi"]), p["positive"], p["zero"], p["negative"],
        r2(p["min"]), r2(p["max"]), p["p_t"])
    if corrected:
        txt += " | p_corrected %.2g" % p["p_corrected"]
    print("  " + txt)
    return p


def load(folder, pattern):
    return [json.load(open(f)) for f in sorted(glob.glob(os.path.join(BASE, folder, pattern)))]


def noise(runs, reader, kind, level, metric="acc"):
    return np.array([[n for n in r["noise"] if n["kind"] == kind and abs(n["level"] - level) < 1e-9][0][reader][metric]
                     for r in runs])


def snr(runs, kind, level):
    return float(np.mean([[n for n in r["noise"] if n["kind"] == kind and abs(n["level"] - level) < 1e-9][0]["snr_db"]
                          for r in runs]))


# --------------------------------------------------------------------------------------------- single partition
def single():
    path = os.path.join(BASE, "single_run", "result_single_run.json")
    if not os.path.exists(path):
        print("\n[single partition: not available]")
        return
    s = json.load(open(path))
    RES["single"] = s
    print("\n" + "=" * 20, "single partition | seed", s["seed"], "| epochs", s["epochs"], "| batch", s["batch"],
          "| train", s["n_train"], "test", s["n_test"], "| test windows per class", s["test_per_class"])
    print("  train accuracy %s loss %.4f | test accuracy %s | training %.0f s | TF %s" % (
        r2(s["train_accuracy"]), s["train_loss"], r2(s["test_accuracy"]), s["train_seconds"], s["tf"]))
    for name, m in s["models"].items():
        print("  %-36s acc %s | macro recall %s | macro F1 %s" % (name, r2(m["accuracy"]), r2(m["macro_recall"]), r2(m["macro_f1"])))
    for kernel, m in s["statistical_standardized"].items():
        print("  %-36s acc %s | macro recall %s | macro F1 %s" % ("Statistical, standardized, " + kernel, r2(m["accuracy"]),
                                                             r2(m["macro_recall"]), r2(m["macro_f1"])))
    for name, m in list(s["models"].items()) + [("standardized " + k, v) for k, v in s["statistical_standardized"].items()]:
        cm = np.array(m["confusion"])
        print("  %-36s normal row %s | normal column errors %d | errors %d" % (
            name, cm[9].tolist(), int(cm[:9, 9].sum()), int(cm.sum() - np.trace(cm))))


# --------------------------------------------------------------------------------------------- 46-run ablation
def ablation():
    runs = load("ablation", "ablation_s*.json")
    if not runs:
        print("\n[ablation: not available]")
        return
    rows = []
    for i, r in enumerate(sorted(runs, key=lambda r: r["seed"]), 1):
        rows.append({"run": i, "seed": r["seed"], "model_id": "cnn_softmax", "source": "cnn_softmax", "layer": "softmax",
                     "kernel": "softmax", "normalization": "not_applicable", "feature_dim": 10,
                     "test_accuracy_percent": r["softmax"]["acc"]})
        for key, val in r["layers"].items():
            ly, kernel, sc = key.split("|")
            for name in ([ly, "flatten"] if ly == "conv5" else [ly]):     # flatten holds the values of conv5
                rows.append({"run": i, "seed": r["seed"], "model_id": f"cnn_layer__{name}__{kernel}__{sc}",
                             "source": "cnn_layer", "layer": name, "kernel": kernel, "normalization": sc,
                             "feature_dim": DIMS[ly], "test_accuracy_percent": val["acc"]})
    long = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    long.to_csv(os.path.join(OUT, "ablation_accuracy_long.csv"), index=False)
    g = long.groupby(["model_id", "source", "layer", "kernel", "normalization", "feature_dim"])["test_accuracy_percent"]
    summary = g.agg(runs="count", mean_test_accuracy_percent="mean", std_test_accuracy_percent="std",
                    min_test_accuracy_percent="min", q1_test_accuracy_percent=lambda v: v.quantile(0.25),
                    median_test_accuracy_percent="median", q3_test_accuracy_percent=lambda v: v.quantile(0.75),
                    max_test_accuracy_percent="max").reset_index()
    summary = summary.sort_values("mean_test_accuracy_percent", ascending=False)
    summary.to_csv(os.path.join(OUT, "ablation_summary.csv"), index=False)

    piv = long.pivot(index="run", columns="model_id", values="test_accuracy_percent")
    soft = piv["cnn_softmax"]
    n = len(piv)
    print("\n" + "=" * 20, "ablation |", n, "runs | seeds", runs[0]["seed"], "to", runs[-1]["seed"], "| epochs", runs[0]["epochs"],
          "| batch", runs[0]["batch"], "| train", runs[0]["n_train"], "test", runs[0]["n_test"], "| TF", runs[0]["tf"])
    print("-- ranking of the 28 SVM configurations (mean over the runs)")
    best = summary[summary.source == "cnn_layer"].head(8)
    for _, row in best.iterrows():
        print("  %-42s %s  min %s median %s max %s  delta %s" % (
            row.model_id, ms(piv[row.model_id]), r2(row.min_test_accuracy_percent), r2(row.median_test_accuracy_percent),
            r2(row.max_test_accuracy_percent), r2(row.mean_test_accuracy_percent - soft.mean())))
    print("-- table of the selected configurations: mean +- sd & min & median & max & delta")
    for mid in ["cnn_softmax", "cnn_layer__pool2__linear__raw", "cnn_layer__pool2__linear__standardized",
                "cnn_layer__pool1__linear__raw", "cnn_layer__pool1__linear__standardized", "cnn_layer__pool3__linear__raw",
                "cnn_layer__conv4__linear__raw", "cnn_layer__flatten__linear__raw", "cnn_layer__dense32__linear__raw",
                "cnn_layer__pool2__rbf__raw", "cnn_layer__pool2__rbf__standardized"]:
        print("  %-42s %s & +%s" % (mid, full(piv[mid]), r2(piv[mid].mean() - soft.mean())))
    print("-- heat map: mean (sd) per layer")
    for kernel in ("linear", "rbf"):
        for sc in ("raw", "standardized"):
            print("  %-22s" % f"{kernel}, {sc}", " | ".join("%s %s (%s)" % (
                ly, r2(piv[f"cnn_layer__{ly}__{kernel}__{sc}"].mean()), r2(piv[f"cnn_layer__{ly}__{kernel}__{sc}"].std(ddof=1)))
                for ly in ["pool1", "pool2", "pool3", "conv4", "conv5", "dense32"]))
    print("-- paired differences")
    p2 = piv["cnn_layer__pool2__linear__raw"]
    show("abl pool2 linear - softmax", p2 - soft)
    show("abl pool2 linear - dense32 linear", p2 - piv["cnn_layer__dense32__linear__raw"])
    show("abl pool2 linear - flatten linear", p2 - piv["cnn_layer__flatten__linear__raw"])
    show("abl pool2 linear - pool2 RBF", p2 - piv["cnn_layer__pool2__rbf__raw"])
    show("abl pool2 linear - pool1 linear", p2 - piv["cnn_layer__pool1__linear__raw"])
    show("abl pool2 linear - pool3 linear", p2 - piv["cnn_layer__pool3__linear__raw"])
    show("abl pool2 std - pool2 raw", piv["cnn_layer__pool2__linear__standardized"] - p2)
    for thr in (98.0, 99.0):
        low = soft < thr
        print("  softmax below %g%%: %d runs, pool2 - softmax %s; other %d runs: %s" % (
            thr, low.sum(), r2((p2 - soft)[low].mean()) if low.any() else "-", (~low).sum(), r2((p2 - soft)[~low].mean())))
    print("  softmax quartiles:", [r2(v) for v in np.percentile(soft, [0, 25, 50, 75, 100])],
          "| train accuracy min %s median %s" % (r2(min(r["train_acc"] for r in runs)), r2(np.median([r["train_acc"] for r in runs]))))
    RES["ablation_softmax_below_98"] = int((soft < 98.0).sum())

    if "cv" in runs[0]:
        print("-- selection by cross-validation in the same trainings")
        runs = sorted(runs, key=lambda r: r["seed"])
        sel = np.array([r["selected_test"]["acc"] for r in runs])
        d32 = np.array([r["layers"]["dense32|linear|raw"]["acc"] for r in runs])
        sm = np.array([r["softmax"]["acc"] for r in runs])
        pool2 = np.array([r["layers"]["pool2|linear|raw"]["acc"] for r in runs])
        print("  selected & %s | pool2 %s | dense32 %s | softmax %s" % (full(sel), full(pool2), full(d32), full(sm)))
        counts = pd.Series([r["selected"] for r in runs]).value_counts().to_dict()
        print("  selected configurations:", counts)
        print("  selected layers:", pd.Series([r["selected"].split("|")[0] for r in runs]).value_counts().to_dict())
        show("abl selected - dense32", sel - d32)
        show("abl selected - softmax", sel - sm)
        before = np.array([r["selected"].split("|")[0] != "dense32" for r in runs])
        print("  selected a layer before dense32 in %d of %d runs | selected >= dense32 in %d runs" % (
            before.sum(), len(runs), int((sel >= d32).sum())))
        low = sm < 98.0
        if low.any():
            print("  runs with softmax below 98%% (%d): selected %s dense32 %s softmax %s | selected layers %s" % (
                low.sum(), ms(sel[low]), ms(d32[low]), ms(sm[low]),
                pd.Series([r["selected"].split("|")[0] for r, m in zip(runs, low) if m]).value_counts().to_dict()))
            print("  other runs (%d): selected %s dense32 %s softmax %s | selected layers %s" % (
                (~low).sum(), ms(sel[~low]), ms(d32[~low]), ms(sm[~low]),
                pd.Series([r["selected"].split("|")[0] for r, m in zip(runs, low) if not m]).value_counts().to_dict()))
        eq = [r["equivalence"] for r in runs if "equivalence" in r]
        print("  equivalence checks (test windows with a different prediction):", eq)
    tr = np.array([r["train_seconds"] for r in runs])
    tot = np.array([r["total_seconds"] for r in runs if "equivalence" not in r])
    rest = np.array([r["total_seconds"] - r["train_seconds"] for r in runs if "equivalence" not in r])
    print("  seconds per run: training median %.0f (%.0f to %.0f) | total median %.0f max %.0f | reading of the layers median %.0f (%.0f to %.0f)" % (
        np.median(tr), tr.min(), tr.max(), np.median(tot), tot.max(), np.median(rest), rest.min(), rest.max()))
    print("  SVM fits stopped at the iteration limit:", {r["seed"]: r["fits_at_iteration_limit"] for r in runs
                                                        if any(r.get("fits_at_iteration_limit", {}).values())})


# --------------------------------------------------------------------------------------------- ten trainings
def ten_trainings():
    cnn, wd, rn = ([json.load(open(os.path.join(BASE, "trainings", f"{arch}_s{s}.json"))) for s in range(1, 11)]
                   for arch in ("cnn", "wdcnn", "resnet18"))
    print("\n" + "=" * 20, "ten trainings with early stopping | train", cnn[0]["n_train"], "test", cnn[0]["n_test"],
          "| epochs", [r["epochs"] for r in cnn], "| TF", cnn[0]["tf"], "| reference TF", wd[0]["tf"])
    clean = {k: np.array([r["clean"][k]["acc"] for r in cnn]) for k in ("softmax", "dense32", "pool2", "selected")}
    layer = {ly: np.array([r["layers_clean"][ly + "|raw"]["acc"] for r in cnn]) for ly in DIMS}
    print("-- selection table: mean +- sd & min & median & max")
    for k, name in (("selected", "CV-selected layer + linear SVM"), ("pool2", "pool2 + linear SVM (fixed)"),
                    ("dense32", "dense32 + linear SVM (default)"), ("softmax", "CNN softmax")):
        print("  %-34s %s" % (name, full(clean[k])))
    print("  selected per seed:", [(r["seed"], r["selected"], r2(r["clean"]["selected"]["acc"]), r2(r["clean"]["dense32"]["acc"]),
                                    r2(r["clean"]["softmax"]["acc"]), r2(r["clean"]["pool2"]["acc"])) for r in cnn])
    print("  selected configurations:", pd.Series([r["selected"] for r in cnn]).value_counts().to_dict())
    show("ten selected - dense32", clean["selected"] - clean["dense32"])
    show("ten selected - softmax", clean["selected"] - clean["softmax"])
    show("ten pool2 - softmax", clean["pool2"] - clean["softmax"])
    show("ten pool2 - dense32", clean["pool2"] - clean["dense32"])
    show("ten dense32 - softmax", clean["dense32"] - clean["softmax"])
    for arch, runs in (("cnn", cnn), ("wdcnn", wd), ("resnet18", rn)):
        t = np.array([r["train_seconds"] for r in runs])
        print("  training seconds, %s: median %.0f (%.0f to %.0f)" % (arch, np.median(t), t.min(), t.max()))

    print("-- disturbances: softmax & dense32 & pool2 & pool2 - softmax (CI) & positive")
    rows = [("white", 10), ("white", 5), ("white", 0), ("pink", 10), ("pink", 5), ("pink", 0), ("brown", 20), ("brown", 10),
            ("brown", 5), ("brown", 0), ("quantization", 0.0035), ("quantization", 0.002), ("quantization", 0.001),
            ("quantization", 0.0005)]
    for kind, level in rows:
        s, d, p = (noise(cnn, k, kind, level) for k in ("softmax", "dense32", "pool2"))
        lo, hi = ci(p - s)
        label = ("%g dB" % level) if kind != "quantization" else ("%g\\%% (%.1f dB)" % (100 * level, snr(cnn, kind, level)))
        print("  %s & %s & %s & %s & %s & %s (%s to %s) & %d \\\\" % (kind, label, r2(s.mean()), r2(d.mean()), r2(p.mean()),
              neg(r2((p - s).mean())), neg(r2(lo)), neg(r2(hi)), int((p - s > 0).sum())))
    levels = [(k, l) for k in ("white", "pink", "brown") for l in (30, 20, 10, 5, 0, -5)] + \
             [("quantization", l) for l in (1.0, 0.1, 0.03, 0.01, 0.0035, 0.002, 0.001, 0.0005)]
    print("  all levels: softmax / dense32 / pool2 / wdcnn / resnet18 (pool2 best of the three readers?)")
    worst_d32 = 0.0
    for kind, level in levels:
        s, d, p = (noise(cnn, k, kind, level).mean() for k in ("softmax", "dense32", "pool2"))
        w, q = noise(wd, "softmax", kind, level).mean(), noise(rn, "softmax", kind, level).mean()
        worst_d32 = max(worst_d32, abs(d - s))
        print("    %-12s %-7g snr %5.1f | %s / %s / %s / %s / %s | %s | pool2 - softmax positive in %d" % (
            kind, level, snr(cnn, kind, level), r2(s), r2(d), r2(p), r2(w), r2(q), p >= max(s, d),
            int((noise(cnn, "pool2", kind, level) - noise(cnn, "softmax", kind, level) > 0).sum())))
    print("  largest |dense32 - softmax| over the levels:", r2(worst_d32))
    print("  pool2 at 5 dB white: sd", r2(noise(cnn, "pool2", "white", 5).std(ddof=1)))

    print("-- reference table: clean, white 5 dB, pink 5 dB, brown 5 dB, quantization 0.2%")
    cols = [("white", 5), ("pink", 5), ("brown", 5), ("quantization", 0.002)]
    for name, runs, reader in (("CNN softmax", cnn, "softmax"), ("dense32 + linear SVM", cnn, "dense32"),
                               ("pool2 + linear SVM", cnn, "pool2"), ("WDCNN", wd, "softmax"), ("1-D ResNet18", rn, "softmax")):
        c = np.array([r["clean"][reader]["acc"] for r in runs])
        print("  %s & %s & %s & %s \\\\" % (name, format(runs[0]["params"], ","), ms(c), " & ".join(ms(noise(runs, reader, k, l)) for k, l in cols)))
    cw = np.array([r["clean"]["softmax"]["acc"] for r in wd])
    cr = np.array([r["clean"]["softmax"]["acc"] for r in rn])
    show("resnet18 - pool2", cr - clean["pool2"])
    show("pool2 - wdcnn", clean["pool2"] - cw)
    print("  epochs: wdcnn", [r["epochs"] for r in wd], "| resnet18", [r["epochs"] for r in rn])

    # table of the noise figure
    rows = []
    for model, runs, readers in (("cnn", cnn, ["softmax", "dense32", "pool2"]), ("wdcnn", wd, ["softmax"]), ("resnet18", rn, ["softmax"])):
        for i, cond in enumerate(runs[0]["noise"]):
            for reader in readers:
                v = np.array([r["noise"][i][reader]["acc"] for r in runs])
                lo, hi = ci(v)
                rows.append({"model": model, "kind": cond["kind"], "level": cond["level"],
                             "snr_db": float(np.mean([r["noise"][i]["snr_db"] for r in cnn])), "reader": reader, "n": len(v),
                             "mean": v.mean(), "sd": v.std(ddof=1), "ci_lo": lo, "ci_hi": hi})
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "noise_curves.csv"), index=False)
    return clean, layer


# --------------------------------------------------------------------------------------------- change of load
def cross_load(layer_random, softmax_random):
    runs = load("lolo", "L*_s*.json")
    sm = np.array([r["softmax"]["acc"] for r in runs])
    print("\n" + "=" * 20, "leave-one-load-out |", len(runs), "runs | test windows also in training:",
          sum(r["test_windows_also_in_training"] for r in runs), "| TF", runs[0]["tf"])
    print("-- table: random partition (ten trainings) & leave-one-load-out & difference to softmax (CI) & positive")
    print("  CNN softmax & %s & %s & -- & -- \\\\" % (ms(softmax_random), ms(sm)))
    for ly in ["dense32", "conv5", "conv4", "pool3", "pool2", "pool1"]:
        a = np.array([r["layers"][ly + "|raw"]["acc"] for r in runs])
        p = paired(a - sm, corrected=False)
        RES["lolo %s - softmax" % ly] = p
        print("  %s + linear SVM & %s & %s & %s (%s to %s) & %d \\\\" % (ly, ms(layer_random[ly]), ms(a), neg(r2(p["mean"])),
              neg(r2(p["ci_lo"])), neg(r2(p["ci_hi"])), p["positive"]))
    p1 = np.array([r["layers"]["pool1|raw"]["acc"] for r in runs])
    p2 = np.array([r["layers"]["pool2|raw"]["acc"] for r in runs])
    d32 = np.array([r["layers"]["dense32|raw"]["acc"] for r in runs])
    show("lolo pool2 - dense32", p2 - d32, corrected=False)
    show("lolo pool1 - pool2", p1 - p2, corrected=False)
    show("lolo pool1 - softmax", p1 - sm, corrected=False)
    print("  drop of pool2: %s points | drop of pool1: %s | drop of softmax: %s" % (
        r2(layer_random["pool2"].mean() - p2.mean()), r2(layer_random["pool1"].mean() - p1.mean()), r2(softmax_random.mean() - sm.mean())))
    for h in range(4):
        rr = [r for r in runs if r["held_out"] == h]
        print("  load %d (n test %d): softmax %s | dense32 %s | pool2 %s | pool1 %s" % (
            h, rr[0]["n_test"], ms([r["softmax"]["acc"] for r in rr]), ms([r["layers"]["dense32|raw"]["acc"] for r in rr]),
            ms([r["layers"]["pool2|raw"]["acc"] for r in rr]), ms([r["layers"]["pool1|raw"]["acc"] for r in rr])))


def main():
    os.makedirs(OUT, exist_ok=True)
    single()
    ablation()
    clean, layer = ten_trainings()
    cross_load(layer, clean["softmax"])

    def clean_json(o):
        if isinstance(o, dict):
            return {str(k): clean_json(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean_json(v) for v in o]
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        return o
    json.dump(clean_json(RES), open(os.path.join(OUT, "manuscript_numbers.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

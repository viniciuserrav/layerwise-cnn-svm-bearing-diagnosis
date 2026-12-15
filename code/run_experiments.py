# -*- coding: utf-8 -*-
"""Run the CWRU experiments of the manuscript and write one result file per run.

    python run_experiments.py <window bank .npz> <results folder>
    python run_experiments.py <window bank .npz> <results folder> --only ablation lolo
    python run_experiments.py <window bank .npz> <results folder> --smoke

Experiments (names accepted by ``--only``):
    single      single-partition comparison, one training of 900 epochs       single_run/
    ablation    layer-wise ablation, 46 trainings of 100 epochs               ablation/
    trainings   proposed network, ten trainings with early stopping, with
                the selection of the layer and the four disturbances          trainings/cnn_s*.json
    reference   WDCNN and one-dimensional ResNet18, ten trainings each        trainings/
    lolo        leave-one-load-out, four loads and three seeds                lolo/

A run whose result file exists is skipped, so an interrupted batch can be started again.
``--shard i/n`` runs one job in every n, starting at job i, to divide a batch among several
processes or graphics processors. ``--smoke`` runs a short version of every experiment into
the subfolder ``smoke``, to test the installation. The window bank is written by
``prepare_data.py``, and ``manuscript_numbers.py`` aggregates the result files.
"""
import argparse
import gc
import json
import os
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")

EXPERIMENTS = ["single", "ablation", "trainings", "reference", "lolo"]


def jobs(only, smoke):
    """List of (result path relative to the results folder, experiment, arguments)."""
    out = []
    short = {"max_epochs": 3, "patience": 2} if smoke else {}
    if "single" in only:
        out.append(("single_run", "single", {"seed": 0, **({"epochs": 3} if smoke else {})}))
    if "ablation" in only:
        for seed in ([1000] if smoke else range(1000, 1046)):
            out.append((f"ablation/ablation_s{seed}.json", "ablation",
                        {"seed": seed, "check": smoke or seed < 1004, **({"epochs": 3} if smoke else {})}))
    for name, archs in (("trainings", ["cnn"]), ("reference", ["wdcnn", "resnet18"])):
        if name in only:
            for arch in archs:
                for seed in ([1] if smoke else range(1, 11)):
                    out.append((f"trainings/{arch}_s{seed}.json", "training", {"arch": arch, "seed": seed, **short}))
    if "lolo" in only:
        for held_out in ([0] if smoke else range(4)):
            for seed in ([1] if smoke else (1, 2, 3)):
                out.append((f"lolo/L{held_out}_s{seed}.json", "lolo", {"seed": seed, "held_out": held_out, **short}))
    return out


def main():
    parser = argparse.ArgumentParser(description="CWRU experiments of the manuscript.")
    parser.add_argument("bank")
    parser.add_argument("results")
    parser.add_argument("--only", nargs="+", choices=EXPERIMENTS, default=EXPERIMENTS)
    parser.add_argument("--shard", default="0/1")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--threads", type=int, default=2, help="threads of the cross-validation of the trainings")
    args = parser.parse_args()
    first, step = (int(v) for v in args.shard.split("/"))
    root = os.path.join(args.results, "smoke") if args.smoke else args.results

    import tensorflow as tf
    import core
    import core_ablation
    import core_lolo
    import core_single

    for rel, kind, kw in jobs(args.only, args.smoke)[first::step]:
        path = os.path.join(root, rel)
        done = os.path.join(path, "result_single_run.json") if kind == "single" else path
        if os.path.exists(done):
            continue
        os.makedirs(path if kind == "single" else os.path.dirname(path), exist_ok=True)
        try:
            if kind == "single":
                res = core_single.run_single(args.bank, path, **kw)
                acc = res["test_accuracy"]
            elif kind == "ablation":
                res = core_ablation.run_ablation(args.bank, **kw)
                acc = res["softmax"]["acc"]
            elif kind == "lolo":
                res = core_lolo.run_lolo(args.bank, **kw)
                acc = res["softmax"]["acc"]
            else:
                res = core.run_one(args.bank, n_jobs=args.threads, **kw)
                acc = res["clean"]["softmax"]["acc"]
            if kind != "single":
                json.dump(res, open(path, "w"), indent=1)
            print(f"OK {rel} softmax={acc:.2f} total={res['total_seconds']:.0f}s {res.get('selected', '')} "
                  f"{res.get('equivalence', '')}", flush=True)
        except Exception:
            print(f"FAILED {rel}\n{traceback.format_exc()}", flush=True)
        core._EXTRACTORS.clear()
        tf.keras.backend.clear_session()
        gc.collect()


if __name__ == "__main__":
    main()

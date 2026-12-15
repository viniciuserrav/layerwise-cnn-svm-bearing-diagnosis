# -*- coding: utf-8 -*-
"""Build the CWRU window bank used by the experiments.

For every class and motor load, the drive-end record is cut into consecutive, non-overlapping
windows of 604 samples, starting at its first sample, and at most 200 windows are kept. The
36 fault records are sampled at 12 kHz. The four normal-condition records are sampled at
48 kHz and are decimated to 12 kHz with a polyphase anti-aliasing filter before the
segmentation, so that every window spans the same time interval. The normal record at 0 HP
is shorter than the others and gives 100 windows. The bank has 7,900 windows: 800 for each
of the nine fault classes and 700 for the normal condition.

The folder must hold one MATLAB file per record, named after the condition and the motor
load (``B007_0.mat``, ``OR021@6_3.mat``, ``normal_2.mat``, and so on). Each normal record
is read by the name of its drive-end variable, because ``normal_2.mat`` of the Bearing Data
Center holds two records.

Usage:
    python prepare_data.py <folder with the CWRU .mat files> <output .npz>
"""
import os
import sys

import numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly

WIN = 604
NWIN = 200
FAULT_BASES = ["B007", "B014", "B021", "IR007", "IR014", "IR021", "OR007@6", "OR014@6", "OR021@6"]
NORMAL = 9
NORMAL_KEYS = {0: "X097_DE_time", 1: "X098_DE_time", 2: "X099_DE_time", 3: "X100_DE_time"}
NORMAL_DECIMATION = 4                       # 48 kHz to 12 kHz


def de_signal(folder, stem, key=None):
    """Drive-end signal of one file; without a key, the only drive-end variable of the file."""
    mat = loadmat(os.path.join(folder, stem + ".mat"))
    if key is None:
        keys = [k for k in mat if k.endswith("_DE_time")]
        assert len(keys) == 1, (stem, keys)
        key = keys[0]
    return np.asarray(mat[key], dtype=np.float64).reshape(-1)


def bank(folder):
    X, y, load = [], [], []
    for ci, base in enumerate(FAULT_BASES):
        for L in range(4):
            sig = de_signal(folder, f"{base}_{L}")
            X.append(sig[: NWIN * WIN].reshape(NWIN, WIN))
            y += [ci] * NWIN
            load += [L] * NWIN
    for L in range(4):
        sig = resample_poly(de_signal(folder, f"normal_{L}", NORMAL_KEYS[L]), 1, NORMAL_DECIMATION)
        n = min(NWIN, len(sig) // WIN)
        X.append(sig[: n * WIN].reshape(n, WIN))
        y += [NORMAL] * n
        load += [L] * n
    return (np.concatenate(X).astype(np.float32), np.asarray(y, dtype=np.int64),
            np.asarray(load, dtype=np.int64))


def main():
    folder, out = sys.argv[1], sys.argv[2]
    X, y, load = bank(folder)
    print(f"{X.shape[0]} windows of {X.shape[1]} samples, per class {np.bincount(y).tolist()}")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    np.savez_compressed(out, X=X, y=y, load=load)
    print("saved", out, f"({os.path.getsize(out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""Core of the CWRU experiments: models, disturbances, and one complete run.

One run trains one network on the clean training windows of one random 80/20 partition of
the CWRU window bank and evaluates it on the clean test windows and on the same test windows
under four disturbances: white, pink, and brown additive noise at a prescribed
signal-to-noise ratio (SNR), and the rounding of an analog-to-digital converter that uses
a small fraction of its range. The disturbances follow the definitions of the Time-Window
Noise2Noise library (``twn2n/noise.py``): the standard deviation of the additive noise is
set from the standard deviation of the signal, and quantization scales the peak of each
record to a fraction of the full scale of a 12-bit converter.

The architecture of the proposed network and the training settings are those of Appendix A
of the manuscript: mini-batches of 512 windows and early stopping on 10% of the training
windows, with a patience of 25 epochs and at most 250 epochs.
"""
import os
import random
import time

import numpy as np

WIN = 604
N_CLASSES = 10
NORMAL = 9
LAYERS = ["pool1", "pool2", "pool3", "conv4", "conv5", "dense32"]
SCALINGS = ["raw", "standardized"]
SNR_DB = [30, 20, 10, 5, 0, -5]
ADDITIVE = ["white", "pink", "brown"]
ADC_BITS = 12
PEAK_FRACTIONS = [1.0, 0.1, 0.03, 0.01, 0.0035, 0.002, 0.001, 0.0005]
MAX_EPOCHS, BATCH, PATIENCE = 250, 512, 25
# Batch normalization of the two reference models: momentum of the moving statistics as in the
# PyTorch reference code (0.1 there, 0.9 in the Keras convention). With the Keras default of 0.99
# and the twelve steps per epoch of this protocol, the moving statistics lag behind the weights,
# the validation loss stays above its first-epoch value, and early stopping returns an untrained network.
BN_MOMENTUM = 0.9


# ----------------------------------------------------------------------------- data
def load_bank(npz_path):
    """Windows, class labels, and motor loads of the window bank written by ``prepare_data.py``."""
    data = np.load(npz_path)
    return data["X"], data["y"], data["load"]


# ----------------------------------------------------------------------------- disturbances
def colored_noise(kind, shape, rng):
    """Rows of unit-variance noise. white: independent Gaussian samples; pink: Gaussian
    noise shaped in the frequency domain so that the power spectral density decays as 1/f;
    brown: cumulative sum of Gaussian samples (random walk), density decaying as 1/f**2."""
    n = shape[-1]
    x = rng.standard_normal(shape)
    if kind == "pink":
        spectrum = np.fft.rfft(x, axis=-1)
        f = np.fft.rfftfreq(n)
        scale = 1.0 / (np.sqrt(f) + 1e-10)
        scale[0] = 0.0
        x = np.fft.irfft(spectrum * scale, n=n, axis=-1)
    elif kind == "brown":
        x = np.cumsum(x, axis=-1)
        x = x - x.mean(axis=-1, keepdims=True)
    elif kind != "white":
        raise ValueError(kind)
    return x / x.std(axis=-1, keepdims=True)


def add_noise(X, kind, snr_db, rng):
    """Add one noise sequence to every window (rows of X) with the exact requested SNR:
    sigma_noise = sigma_window / 10 ** (snr_db / 20)."""
    sigma = X.std(axis=-1, keepdims=True) / (10.0 ** (snr_db / 20.0))
    return (X + sigma * colored_noise(kind, X.shape, rng)).astype(np.float32)


def quantize(X, rec, peak_fraction, bits=ADC_BITS):
    """Round the windows to the levels of an ideal converter. All windows of one record
    share the gain: the peak absolute value of the record occupies ``peak_fraction`` of the
    positive full scale of a converter with ``bits`` bits."""
    out = np.empty_like(X)
    for r in np.unique(rec):
        m = rec == r
        peak = np.max(np.abs(X[m]))
        step = peak / (peak_fraction * 2 ** (bits - 1))      # quantization step in signal units
        out[m] = np.round(X[m] / step) * step
    return out.astype(np.float32)


def measured_snr_db(X, Xd):
    """Mean over the windows of the SNR of the disturbed windows, in dB (finite values)."""
    err = (Xd - X).var(axis=-1)
    sig = X.var(axis=-1)
    ok = err > 0
    return float(np.mean(10.0 * np.log10(sig[ok] / err[ok]))) if ok.any() else float("inf")


# ----------------------------------------------------------------------------- models
def set_seeds(s):
    import tensorflow as tf
    os.environ["PYTHONHASHSEED"] = str(s)
    random.seed(s)
    np.random.seed(s)
    tf.keras.utils.set_random_seed(s)


def build_cnn():
    """Network of the manuscript (Appendix A)."""
    from tensorflow.keras.layers import Conv1D, Dense, Flatten, Input, MaxPooling1D
    from tensorflow.keras.models import Model
    inp = Input(shape=(WIN, 1), name="vibration_window")
    x = Conv1D(64, 250, strides=2, padding="same", activation="relu", name="conv1")(inp)
    x = MaxPooling1D(2, name="pool1")(x)
    x = Conv1D(48, 20, activation="relu", name="conv2")(x)
    x = MaxPooling1D(2, name="pool2")(x)
    x = Conv1D(36, 16, activation="relu", name="conv3")(x)
    x = MaxPooling1D(2, name="pool3")(x)
    x = Conv1D(24, 16, activation="relu", name="conv4")(x)
    x = Conv1D(8, 7, activation="relu", name="conv5")(x)
    x = Flatten(name="flatten")(x)
    d = Dense(32, activation="sigmoid", name="dense32")(x)
    out = Dense(N_CLASSES, activation="softmax", name="softmax")(d)
    return Model(inp, out)


def build_wdcnn():
    """WDCNN of Zhang et al. (2017): wide first kernel (64 samples, stride 16, 16 filters),
    four convolutions with kernel 3 (32, 64, 64, 64 filters), batch normalization after
    every convolution and after the dense layer of 100 units, max pooling of size 2.
    The original input has 2048 samples; with the 604-sample window of this study the last
    convolution uses 'same' padding, because the map that reaches it has two samples."""
    from tensorflow.keras.layers import (Activation, BatchNormalization, Conv1D, Dense, Flatten,
                                         Input, MaxPooling1D)
    from tensorflow.keras.models import Model
    inp = Input(shape=(WIN, 1))
    x = inp
    for i, (filters, kernel, stride) in enumerate([(16, 64, 16), (32, 3, 1), (64, 3, 1),
                                                   (64, 3, 1), (64, 3, 1)]):
        x = Conv1D(filters, kernel, strides=stride, padding="same", name=f"conv{i + 1}")(x)
        x = BatchNormalization(momentum=BN_MOMENTUM)(x)
        x = Activation("relu")(x)
        x = MaxPooling1D(2)(x)
    x = Flatten()(x)
    x = Dense(100)(x)
    x = BatchNormalization(momentum=BN_MOMENTUM)(x)
    x = Activation("relu")(x)
    out = Dense(N_CLASSES, activation="softmax")(x)
    return Model(inp, out)


def build_resnet18():
    """One-dimensional ResNet18, as in the open-source benchmark of Zhao et al. (2020):
    convolution of 64 filters with kernel 7 and stride 2, max pooling with kernel 3 and
    stride 2, four stages of two basic blocks (64, 128, 256, 512 filters, kernel 3),
    global average pooling, and a dense output layer."""
    from tensorflow.keras import layers
    from tensorflow.keras.models import Model

    def block(x, filters, stride):
        y = layers.Conv1D(filters, 3, strides=stride, padding="same", use_bias=False)(x)
        y = layers.BatchNormalization(momentum=BN_MOMENTUM)(y)
        y = layers.Activation("relu")(y)
        y = layers.Conv1D(filters, 3, padding="same", use_bias=False)(y)
        y = layers.BatchNormalization(momentum=BN_MOMENTUM)(y)
        if stride != 1 or x.shape[-1] != filters:
            x = layers.Conv1D(filters, 1, strides=stride, use_bias=False)(x)
            x = layers.BatchNormalization(momentum=BN_MOMENTUM)(x)
        return layers.Activation("relu")(layers.Add()([x, y]))

    inp = layers.Input(shape=(WIN, 1))
    x = layers.Conv1D(64, 7, strides=2, padding="same", use_bias=False)(inp)
    x = layers.BatchNormalization(momentum=BN_MOMENTUM)(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling1D(3, strides=2, padding="same")(x)
    for filters, stride in [(64, 1), (128, 2), (256, 2), (512, 2)]:
        x = block(x, filters, stride)
        x = block(x, filters, 1)
    x = layers.GlobalAveragePooling1D()(x)
    out = layers.Dense(N_CLASSES, activation="softmax")(x)
    return Model(inp, out)


BUILDERS = {"cnn": build_cnn, "wdcnn": build_wdcnn, "resnet18": build_resnet18}


_EXTRACTORS = {}


def features(model, layer, X):
    """Flattened output of one layer; the extractor of each layer is built once per model."""
    from tensorflow.keras.models import Model
    key = (id(model), layer)
    if key not in _EXTRACTORS:
        _EXTRACTORS[key] = Model(model.input, model.get_layer(layer).output)
    f = _EXTRACTORS[key].predict(X[..., None], batch_size=2048, verbose=0)
    return f.reshape(f.shape[0], -1)


def make_svm(scaling="raw"):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    svm = SVC(decision_function_shape="ovo", kernel="linear", C=1)
    return make_pipeline(StandardScaler(), svm) if scaling == "standardized" else svm


def scores(y, p):
    """Accuracy, accuracy over the windows of the nine fault classes, and macro recall (%)."""
    y, p = np.asarray(y), np.asarray(p)
    recall = [float(np.mean(p[y == c] == c)) for c in range(N_CLASSES)]
    fault = y != NORMAL
    return {"acc": 100 * float(np.mean(p == y)),
            "acc_fault": 100 * float(np.mean(p[fault] == y[fault])),
            "macro_recall": 100 * float(np.mean(recall)),
            "recall": [100 * r for r in recall]}


def _cv_fold(F, y, tr, va, scaling):
    svm = make_svm(scaling)
    svm.fit(F[tr], y[tr])
    return float(np.mean(svm.predict(F[va]) == y[va]) * 100)


# ----------------------------------------------------------------------------- one run
def run_one(npz_path, arch, seed, max_epochs=MAX_EPOCHS, patience=PATIENCE,
            n_jobs=1, with_selection=True):
    import tensorflow as tf
    from sklearn.model_selection import StratifiedKFold, train_test_split
    from tensorflow.keras.callbacks import EarlyStopping

    t0 = time.perf_counter()
    X, y, load = load_bank(npz_path)
    rec = y * 4 + load
    set_seeds(seed)
    itr, ite = train_test_split(np.arange(len(X)), test_size=0.2, stratify=y, random_state=seed)
    order = np.random.permutation(len(itr))                  # the validation split takes the last 10%
    xtr, ytr = X[itr][order], y[itr][order]
    xte, yte, rte = X[ite], y[ite], rec[ite]

    model = BUILDERS[arch]()
    model.compile(loss="sparse_categorical_crossentropy", optimizer="Adam", metrics=["accuracy"])
    es = EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True)
    hist = model.fit(xtr[..., None], ytr, batch_size=BATCH, epochs=max_epochs, validation_split=0.1,
                     callbacks=[es], verbose=0)
    out = {"arch": arch, "seed": int(seed), "epochs": len(hist.history["loss"]),
           "n_train": int(len(itr)), "n_test": int(len(ite)), "params": int(model.count_params()),
           "gpu": bool(tf.config.list_physical_devices("GPU")), "tf": tf.__version__,
           "train_seconds": time.perf_counter() - t0}

    def softmax_pred(Xa):
        return np.argmax(model.predict(Xa[..., None], batch_size=2048, verbose=0), axis=1)

    readers = {"softmax": softmax_pred}
    out["clean"] = {"softmax": scores(yte, softmax_pred(xte))}

    if arch == "cnn":
        ftr = {ly: features(model, ly, xtr) for ly in LAYERS}
        out["layers_clean"] = {}
        for ly in LAYERS:                                     # every layer on the test set: ablation, not selection
            for sc in SCALINGS:
                svm = make_svm(sc).fit(ftr[ly], ytr)
                out["layers_clean"][f"{ly}|{sc}"] = scores(yte, svm.predict(features(model, ly, xte)))
                if sc == "raw" and ly in ("pool2", "dense32"):
                    readers[ly] = (lambda Xa, _svm=svm, _ly=ly: _svm.predict(features(model, _ly, Xa)))
                    out["clean"][ly] = out["layers_clean"][f"{ly}|{sc}"]
        if with_selection:                                    # five-fold cross-validation on the training features
            from joblib import Parallel, delayed
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
            folds = list(skf.split(ftr["pool2"], ytr))
            tasks = [(ly, sc, tr, va) for ly in LAYERS for sc in SCALINGS for tr, va in folds]
            res = Parallel(n_jobs=n_jobs, prefer="threads")(delayed(_cv_fold)(ftr[ly], ytr, tr, va, sc) for ly, sc, tr, va in tasks)
            cv = {}
            for (ly, sc, _, _), acc in zip(tasks, res):
                cv.setdefault(f"{ly}|{sc}", []).append(acc)
            out["cv"] = {k: {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1))} for k, v in cv.items()}
            best = max(out["cv"], key=lambda k: out["cv"][k]["mean"])   # first maximum, in layer order
            out["selected"] = best
            out["clean"]["selected"] = out["layers_clean"][best]

    out["noise"] = []
    for ki, kind in enumerate(ADDITIVE):
        for si, snr in enumerate(SNR_DB):
            rng = np.random.default_rng([int(seed), ki, si])
            xn = add_noise(xte, kind, snr, rng)
            row = {"kind": kind, "level": snr, "snr_db": float(snr)}
            row.update({name: scores(yte, f(xn)) for name, f in readers.items()})
            out["noise"].append(row)
    for frac in PEAK_FRACTIONS:
        xq = quantize(xte, rte, frac)
        row = {"kind": "quantization", "level": frac, "snr_db": measured_snr_db(xte, xq)}
        row.update({name: scores(yte, f(xq)) for name, f in readers.items()})
        out["noise"].append(row)
    out["total_seconds"] = time.perf_counter() - t0
    return out

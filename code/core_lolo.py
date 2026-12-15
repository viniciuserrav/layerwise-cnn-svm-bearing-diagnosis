# -*- coding: utf-8 -*-
"""Leave-one-load-out run: the network is trained on the windows of three motor loads and
tested on the windows of the load that was left out. Every layer is read by a linear SVM
on the test set."""
import time

import numpy as np

import core


def run_lolo(npz_path, seed, held_out, max_epochs=core.MAX_EPOCHS, patience=core.PATIENCE):
    import tensorflow as tf
    from tensorflow.keras.callbacks import EarlyStopping

    t0 = time.perf_counter()
    X, y, load = core.load_bank(npz_path)
    core.set_seeds(seed)
    tr, te = load != held_out, load == held_out
    order = np.random.permutation(int(tr.sum()))             # the validation split takes the last 10%
    xtr, ytr = X[tr][order], y[tr][order]
    xte, yte = X[te], y[te]

    model = core.build_cnn()
    model.compile(loss="sparse_categorical_crossentropy", optimizer="Adam", metrics=["accuracy"])
    es = EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True)
    hist = model.fit(xtr[..., None], ytr, batch_size=core.BATCH, epochs=max_epochs, validation_split=0.1,
                     callbacks=[es], verbose=0)
    out = {"protocol": "lolo", "seed": int(seed), "held_out": int(held_out),
           "epochs": len(hist.history["loss"]), "n_train": int(tr.sum()), "n_test": int(te.sum()),
           "gpu": bool(tf.config.list_physical_devices("GPU")), "tf": tf.__version__}
    pred = np.argmax(model.predict(xte[..., None], batch_size=2048, verbose=0), axis=1)
    out["softmax"] = core.scores(yte, pred)
    out["layers"] = {}
    for ly in core.LAYERS:
        ftr, fte = core.features(model, ly, xtr), core.features(model, ly, xte)
        for sc in core.SCALINGS:
            if sc == "standardized" and ly not in ("pool2", "dense32"):
                continue
            svm = core.make_svm(sc).fit(ftr, ytr)
            out["layers"][f"{ly}|{sc}"] = core.scores(yte, svm.predict(fte))
    # check: no test window may be identical to a training window
    tr_keys = {w.tobytes() for w in X[tr]}
    out["test_windows_also_in_training"] = int(sum(w.tobytes() in tr_keys for w in xte))
    out["total_seconds"] = time.perf_counter() - t0
    return out

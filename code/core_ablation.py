# -*- coding: utf-8 -*-
"""Layer-wise ablation run: one network trained with a fixed budget, every layer read by
linear and RBF SVMs on raw and on standardized features.

The training settings are those of the layer-wise ablation of the manuscript: 100 epochs,
mini-batches of 2000 windows, no early stopping. The partition is the random 80/20
partition of ``core.run_one``, drawn from the seed of the run.

The SVMs are fitted on precomputed kernel matrices. The linear kernel is the Gram matrix
of the features, and the RBF kernel uses the ``scale`` bandwidth of scikit-learn,
``gamma = 1 / (n_features * var(features))``, and 1 when the features are constant. This is the same optimization problem as
``SVC(kernel="linear")`` and ``SVC(kernel="rbf")`` on the features; the Gram matrix is
computed once with BLAS, which makes the layers with thousands of features fast.
``check_equivalence`` compares the two routes.

Besides the test accuracy of every configuration, the run stores the five-fold
cross-validation score of the linear SVM on the training features of every layer and
scaling, and the configuration that this score selects (Section "Selection of the
extraction depth" of the manuscript).
"""
import time

import numpy as np

import core

KERNELS = ["linear", "rbf"]
MAX_ITER = 1000000                 # per binary problem; reached only when libsvm does not converge
EPOCHS, BATCH = 100, 2000


def _svc():
    from sklearn.svm import SVC
    return SVC(decision_function_shape="ovo", kernel="precomputed", C=1, max_iter=MAX_ITER)


def _rbf(G, sq_rows, sq_cols, gamma):
    K = sq_rows[:, None] + sq_cols[None, :] - 2.0 * G
    np.maximum(K, 0.0, out=K)
    K *= -gamma
    return np.exp(K, out=K)


def _gamma(A):
    """Bandwidth of the ``scale`` rule of scikit-learn, which takes 1 when the features are constant."""
    v = A.var()
    return 1.0 / (A.shape[1] * v) if v != 0 else 1.0


def _sq(A):
    return np.einsum("ij,ij->i", A, A)


def read_layer(Ftr, Fte, ytr, yte, folds):
    """Test scores of the four SVMs of one layer and cross-validation scores of the two linear ones."""
    from sklearn.preprocessing import StandardScaler
    Ftr = np.ascontiguousarray(Ftr, dtype=np.float64)
    Fte = np.ascontiguousarray(Fte, dtype=np.float64)
    test, cv = {}, {}
    for sc in core.SCALINGS:
        if sc == "standardized":
            scaler = StandardScaler().fit(Ftr)
            A, B = scaler.transform(Ftr), scaler.transform(Fte)
        else:
            A, B = Ftr, Fte
        G, Gte = A @ A.T, B @ A.T
        test[f"linear|{sc}"] = core.scores(yte, _svc().fit(G, ytr).predict(Gte))
        accs = []
        for tr, va in folds:
            if sc == "standardized":                          # the scaler is fitted inside the fold
                fold_scaler = StandardScaler().fit(Ftr[tr])
                Atr, Ava = fold_scaler.transform(Ftr[tr]), fold_scaler.transform(Ftr[va])
                Gtr, Gva = Atr @ Atr.T, Ava @ Atr.T
            else:
                Gtr, Gva = G[np.ix_(tr, tr)], G[np.ix_(va, tr)]
            accs.append(float(np.mean(_svc().fit(Gtr, ytr[tr]).predict(Gva) == ytr[va]) * 100))
        cv[sc] = {"mean": float(np.mean(accs)), "std": float(np.std(accs, ddof=1))}
        gamma = _gamma(A)
        sq = _sq(A)
        Kte = _rbf(Gte, _sq(B), sq, gamma)
        K = _rbf(G, sq, sq, gamma)
        test[f"rbf|{sc}"] = core.scores(yte, _svc().fit(K, ytr).predict(Kte))
    return test, cv


def check_equivalence(Ftr, Fte, ytr):
    """Number of test windows on which the precomputed-kernel SVM and the direct SVM disagree."""
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    Ftr = np.ascontiguousarray(Ftr, dtype=np.float64)
    Fte = np.ascontiguousarray(Fte, dtype=np.float64)
    out = {}
    for sc in core.SCALINGS:
        scaler = StandardScaler().fit(Ftr)
        A, B = (scaler.transform(Ftr), scaler.transform(Fte)) if sc == "standardized" else (Ftr, Fte)
        G, Gte = A @ A.T, B @ A.T
        gamma = _gamma(A)
        sq = _sq(A)
        pre = {"linear": _svc().fit(G, ytr).predict(Gte),
               "rbf": _svc().fit(_rbf(G.copy(), sq, sq, gamma), ytr).predict(_rbf(Gte.copy(), _sq(B), sq, gamma))}
        for kernel in KERNELS:
            svm = SVC(decision_function_shape="ovo", kernel=kernel, C=1, gamma="scale")
            direct = make_pipeline(StandardScaler(), svm) if sc == "standardized" else svm
            out[f"{kernel}|{sc}"] = int(np.sum(direct.fit(Ftr, ytr).predict(Fte) != pre[kernel]))
    return out


def run_ablation(npz_path, seed, epochs=EPOCHS, batch=BATCH, check=False):
    import warnings

    import tensorflow as tf
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.model_selection import StratifiedKFold, train_test_split

    t0 = time.perf_counter()
    X, y, _ = core.load_bank(npz_path)
    core.set_seeds(seed)
    itr, ite = train_test_split(np.arange(len(X)), test_size=0.2, stratify=y, random_state=seed)
    xtr, ytr, xte, yte = X[itr], y[itr], X[ite], y[ite]

    model = core.build_cnn()
    model.compile(loss="sparse_categorical_crossentropy", optimizer="Adam", metrics=["accuracy"])
    hist = model.fit(xtr[..., None], ytr, batch_size=batch, epochs=epochs, verbose=0)
    out = {"protocol": "ablation", "seed": int(seed), "epochs": int(epochs),
           "batch": int(batch), "n_train": int(len(itr)), "n_test": int(len(ite)),
           "gpu": bool(tf.config.list_physical_devices("GPU")), "tf": tf.__version__,
           "train_seconds": time.perf_counter() - t0,
           "final_loss": float(hist.history["loss"][-1]),
           "train_acc": 100 * float(hist.history["accuracy"][-1])}
    pred = np.argmax(model.predict(xte[..., None], batch_size=2048, verbose=0), axis=1)
    out["softmax"] = core.scores(yte, pred)

    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(xtr, ytr))
    out["layers"], out["cv"], out["dims"], out["fits_at_iteration_limit"] = {}, {}, {}, {}
    for ly in core.LAYERS:
        ftr, fte = core.features(model, ly, xtr), core.features(model, ly, xte)
        out["dims"][ly] = int(ftr.shape[1])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            test, cv = read_layer(ftr, fte, ytr, yte, folds)
        out["fits_at_iteration_limit"][ly] = sum(issubclass(w.category, ConvergenceWarning) for w in caught)
        for key, val in test.items():
            out["layers"][f"{ly}|{key}"] = val
        for sc, val in cv.items():
            out["cv"][f"{ly}|{sc}"] = val
        if check and ly in ("pool2", "dense32"):
            out.setdefault("equivalence", {})[ly] = check_equivalence(ftr, fte, ytr)
    best = max(out["cv"], key=lambda k: out["cv"][k]["mean"])      # first maximum, in layer order
    layer, scaling = best.split("|")
    out["selected"] = best
    out["selected_test"] = out["layers"][f"{layer}|linear|{scaling}"]
    out["total_seconds"] = time.perf_counter() - t0
    return out

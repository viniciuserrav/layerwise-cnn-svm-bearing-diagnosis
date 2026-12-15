# -*- coding: utf-8 -*-
"""Single-partition comparison of the manuscript: SVMs on five statistical features, the
CNN classifier, and SVMs on the flattened output of the last convolutional layer.

One network is trained on one random 80/20 partition of the window bank, with
mini-batches of 2000 windows and a fixed number of epochs. The accuracies, the confusion
matrices, the features, and the labels are written as CSV files, which the figure scripts read.
"""
import json
import os
import time

import numpy as np

import core

CLASS_LABELS = ["B007", "B014", "B021", "IR007", "IR014", "IR021", "OR007", "OR014", "OR021", "Normal"]
EPOCHS, BATCH = 900, 2000


def statistical_features(X):
    from scipy.stats import kurtosis, skew
    x = np.asarray(X, dtype=np.float64)
    rms = np.sqrt(np.mean(x ** 2, axis=1))
    peak = np.max(x, axis=1)
    return np.column_stack([rms, peak, peak / rms, skew(x, axis=1, bias=True), kurtosis(x, axis=1, bias=True)])


def _metrics(y, p):
    from sklearn import metrics
    return {"accuracy": 100 * float(metrics.accuracy_score(y, p)),
            "macro_recall": 100 * float(metrics.recall_score(y, p, average="macro", zero_division=0)),
            "macro_precision": 100 * float(metrics.precision_score(y, p, average="macro", zero_division=0)),
            "macro_f1": 100 * float(metrics.f1_score(y, p, average="macro", zero_division=0))}


def _write_confusion(path, y, p):
    from sklearn import metrics
    cm = metrics.confusion_matrix(y, p, labels=np.arange(core.N_CLASSES))
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write("true_class," + ",".join(CLASS_LABELS) + "\n")
        for label, row in zip(CLASS_LABELS, cm):
            f.write(label + "," + ",".join(str(int(v)) for v in row) + "\n")
    return cm.tolist()


def run_single(npz_path, out_dir, seed=0, epochs=EPOCHS, batch=BATCH):
    import tensorflow as tf
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    t0 = time.perf_counter()
    os.makedirs(out_dir, exist_ok=True)
    X, y, load = core.load_bank(npz_path)
    core.set_seeds(seed)
    itr, ite = train_test_split(np.arange(len(X)), test_size=0.2, stratify=y, random_state=seed)
    xtr, ytr, xte, yte = X[itr], y[itr], X[ite], y[ite]

    def path(name):
        return os.path.join(out_dir, name)

    def svc(kernel, standardized=False):
        svm = SVC(decision_function_shape="ovo", kernel=kernel, C=1, gamma="scale")
        return make_pipeline(StandardScaler(), svm) if standardized else svm

    rows, models, preds = [], {}, {}

    def record(name, plot_label, pred, confusion_file=None):
        models[name] = _metrics(yte, pred)
        preds[name] = np.asarray(pred, dtype=np.int64)
        rows.append((name, plot_label, models[name]["accuracy"]))
        if confusion_file:
            models[name]["confusion"] = _write_confusion(path(confusion_file), yte, pred)

    # five statistical features
    str_, ste = statistical_features(xtr), statistical_features(xte)
    np.savetxt(path("result_statistical_features_train.csv"), str_, delimiter=",")
    np.savetxt(path("result_statistical_features_test.csv"), ste, delimiter=",")
    np.savetxt(path("result_train_labels.csv"), ytr, delimiter=",", fmt="%d")
    np.savetxt(path("result_test_labels.csv"), yte, delimiter=",", fmt="%d")
    np.savetxt(path("result_test_loads.csv"), load[ite], delimiter=",", fmt="%d")
    record("Statistical features + linear SVM", "Stat.\\nSVM\\nlinear",
           svc("linear").fit(str_, ytr).predict(ste), "result_confusion_linear_statistical_svm.csv")
    record("Statistical features + RBF SVM", "Stat.\\nSVM\\nRBF",
           svc("rbf").fit(str_, ytr).predict(ste), "result_confusion_rbf_statistical_svm.csv")
    standardized = {}
    for kernel in ("linear", "rbf"):
        pred = svc(kernel, True).fit(str_, ytr).predict(ste)
        standardized[kernel] = _metrics(yte, pred)
        standardized[kernel]["confusion"] = _write_confusion(
            path(f"result_confusion_{kernel}_statistical_svm_standardized.csv"), yte, pred)
        preds[f"Statistical features + {kernel} SVM (standardized)"] = np.asarray(pred, dtype=np.int64)

    # network
    model = core.build_cnn()
    model.compile(loss="sparse_categorical_crossentropy", optimizer="Adam", metrics=["accuracy"])
    t1 = time.perf_counter()
    hist = model.fit(xtr[..., None], ytr, batch_size=batch, epochs=epochs, verbose=0)
    train_seconds = time.perf_counter() - t1
    train_loss, train_acc = model.evaluate(xtr[..., None], ytr, batch_size=2048, verbose=0)
    test_loss, test_acc = model.evaluate(xte[..., None], yte, batch_size=2048, verbose=0)
    record("CNN classifier", "CNN",
           np.argmax(model.predict(xte[..., None], batch_size=2048, verbose=0), axis=1), "result_confusion_cnn.csv")

    ftr, fte = core.features(model, "flatten", xtr), core.features(model, "flatten", xte)
    np.savetxt(path("result_cnn_features_train.csv"), ftr, delimiter=",")
    np.savetxt(path("result_cnn_features_test.csv"), fte, delimiter=",")
    record("CNN features + linear SVM", "CNN-SVM\\nlinear",
           svc("linear").fit(ftr, ytr).predict(fte), "result_confusion_linear_cnn_svm.csv")
    record("CNN features + RBF SVM", "CNN-SVM\\nRBF",
           svc("rbf").fit(ftr, ytr).predict(fte), "result_confusion_rbf_cnn_svm.csv")

    with open(path("result_accuracy_summary.csv"), "w", encoding="utf-8", newline="") as f:
        f.write("model,plot_label,test_accuracy_percent\n")
        for name, plot_label, acc in rows:
            f.write(f"{name},{plot_label},{acc}\n")
    with open(path("result_statistical_standardized.csv"), "w", encoding="utf-8", newline="") as f:
        f.write("kernel,features,test_accuracy_percent\n")
        for kernel in ("linear", "rbf"):
            raw_name = "Statistical features + linear SVM" if kernel == "linear" else "Statistical features + RBF SVM"
            f.write(f"{kernel},raw,{models[raw_name]['accuracy']}\n")
            f.write(f"{kernel},standardized,{standardized[kernel]['accuracy']}\n")
    with open(path("result_extended_metrics_singlerun.csv"), "w", encoding="utf-8", newline="") as f:
        f.write("model,accuracy,macro_recall,macro_precision,macro_f1\n")
        for name, _, _ in rows:
            m = models[name]
            f.write(f"{name},{m['accuracy']},{m['macro_recall']},{m['macro_precision']},{m['macro_f1']}\n")
    np.savez_compressed(path("result_test_predictions.npz"), y_test=yte, test_index=ite, **{
        k.replace(" ", "_").replace("+", "plus").replace("(", "").replace(")", ""): v for k, v in preds.items()})
    with open(path("result_cnn_training_history.csv"), "w", encoding="utf-8", newline="") as f:
        f.write("epoch,loss,accuracy\n")
        for i, (lo, ac) in enumerate(zip(hist.history["loss"], hist.history["accuracy"]), 1):
            f.write(f"{i},{lo},{ac}\n")
    model.save_weights(path("cnn_classifier.weights.h5"))
    try:
        model.save(path("cnn_classifier.keras"))
    except Exception as error:                                # older Keras: the weights file is enough
        print("model file not written:", error)

    out = {"protocol": "single", "seed": int(seed), "epochs": int(epochs), "batch": int(batch),
           "n_train": int(len(itr)), "n_test": int(len(ite)),
           "test_per_class": np.bincount(yte, minlength=core.N_CLASSES).tolist(),
           "gpu": bool(tf.config.list_physical_devices("GPU")), "tf": tf.__version__,
           "train_seconds": train_seconds, "train_loss": float(train_loss), "train_accuracy": 100 * float(train_acc),
           "test_loss": float(test_loss), "test_accuracy": 100 * float(test_acc),
           "models": models, "statistical_standardized": standardized,
           "total_seconds": time.perf_counter() - t0}
    json.dump(out, open(path("result_single_run.json"), "w"), indent=1)
    return out

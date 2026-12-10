"""Run the single-run comparison between statistical features and CNN features on the CWRU data.

    python code/regenerate_bearing_results.py                      # trains a new network
    python code/regenerate_bearing_results.py --use-saved-model    # reuses the network of the original study

Two sets of features are classified by SVMs with the linear and with the RBF kernel: five statistical features
of each window (root mean square, maximum, crest factor, skewness, and kurtosis) and the flattened output of
the last convolutional layer of the CNN. Both are compared with the CNN itself. The accuracies, the confusion
matrices, the features, and the labels are written as CSV files to the folder given by ``--output-dir``.

The CWRU files are read from ``Notebook/dataset``, two levels above this folder (see ``DATASET``). The option
``--use-saved-model`` needs the two model files of the original study, which are not part of the repository.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from scipy.io import loadmat
from scipy.stats import kurtosis, skew
from sklearn import metrics
from sklearn.svm import SVC
from tensorflow.keras.layers import Conv1D, Dense, Flatten, Input, MaxPooling1D
from tensorflow.keras.models import Model, load_model


BASE = Path(__file__).resolve().parents[2]
PAPER = Path(__file__).resolve().parent
DATASET = BASE / "Notebook" / "dataset"
OUT = PAPER / "image_latex"
MODEL_DIR = PAPER / "trained_models"

FAULT_FILES = [
    "B007_0",
    "B007_1",
    "B007_2",
    "B007_3",
    "B014_0",
    "B014_1",
    "B014_2",
    "B014_3",
    "B021_0",
    "B021_1",
    "B021_2",
    "B021_3",
    "IR007_0",
    "IR007_1",
    "IR007_2",
    "IR007_3",
    "IR014_0",
    "IR014_1",
    "IR014_2",
    "IR014_3",
    "IR021_0",
    "IR021_1",
    "IR021_2",
    "IR021_3",
    "OR007@6_0",
    "OR007@6_1",
    "OR007@6_2",
    "OR007@6_3",
    "OR014@6_0",
    "OR014@6_1",
    "OR014@6_2",
    "OR014@6_3",
    "OR021@6_0",
    "OR021@6_1",
    "OR021@6_2",
    "OR021@6_3",
]
NORMAL_FILES = ["normal_0", "normal_1", "normal_2", "normal_3"]
CLASS_LABELS = ["B007", "B014", "B021", "IR007", "IR014", "IR021", "OR007", "OR014", "OR021", "Normal"]


def load_drive_end_signal(stem: str) -> np.ndarray:
    mat = loadmat(DATASET / f"{stem}.mat")
    keys = [key for key in mat if key.endswith("_DE_time")]
    if not keys:
        raise KeyError(f"No drive-end signal found in {stem}.mat")
    return np.asarray(mat[keys[0]], dtype=np.float32).reshape(-1, 1)


def build_windows(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    files = FAULT_FILES + NORMAL_FILES
    windows = {}
    for idx, stem in enumerate(files):
        signal = load_drive_end_signal(stem)
        count = 200 if idx < 36 else (400 if idx == 36 else 800)
        windows[stem] = signal[: count * 604].reshape(count, 604, 1)

    rng = np.random.RandomState(seed)
    order_200 = rng.permutation(200)
    train_parts = []
    test_parts = []
    for stem in FAULT_FILES:
        train_parts.append(windows[stem][order_200][:160])
        test_parts.append(windows[stem][order_200][-40:])

    order_400 = rng.permutation(400)
    train_parts.append(windows["normal_0"][order_400][: 2 * 160])
    test_parts.append(windows["normal_0"][order_400][2 * (-40) :])

    order_800 = rng.permutation(800)
    for stem in ["normal_1", "normal_2", "normal_3"]:
        train_parts.append(windows[stem][order_800][: 4 * 160])
        test_parts.append(windows[stem][order_800][4 * (-40) :])

    y_train = np.concatenate(train_parts, axis=0)
    y_test = np.concatenate(test_parts, axis=0)
    s_train = np.concatenate([np.full(4 * 160, k) for k in range(9)] + [np.full(14 * 160, 9)]).astype(np.int64)
    s_test = np.concatenate([np.full(4 * 40, k) for k in range(9)] + [np.full(14 * 40, 9)]).astype(np.int64)
    return y_train, y_test, s_train, s_test


def statistical_features(signals: np.ndarray) -> np.ndarray:
    x = signals.reshape(signals.shape[0], -1)
    rms = np.sqrt(np.mean(x**2, axis=1))
    max_value = np.max(x, axis=1)
    crest = max_value / rms
    skewness = skew(x, axis=1, bias=True)
    kurt = kurtosis(x, axis=1, bias=True)
    return np.column_stack([rms, max_value, crest, skewness, kurt])


def build_cnn(input_length: int) -> tuple[Model, Model]:
    input_signal = Input(shape=(input_length, 1), name="vibration_window")
    x = Conv1D(64, kernel_size=250, strides=2, padding="same", activation="relu")(input_signal)
    x = MaxPooling1D(pool_size=2)(x)
    x = Conv1D(48, kernel_size=20, activation="relu")(x)
    x = MaxPooling1D(pool_size=2)(x)
    x = Conv1D(36, kernel_size=16, activation="relu")(x)
    x = MaxPooling1D(pool_size=2)(x)
    x = Conv1D(24, kernel_size=16, activation="relu")(x)
    x = Conv1D(8, kernel_size=7, activation="relu")(x)
    encoded = Flatten(name="cnn_features")(x)
    dense = Dense(32, activation="sigmoid")(encoded)
    output = Dense(10, activation="softmax")(dense)
    classifier = Model(input_signal, output, name="cnn_classifier")
    feature_extractor = Model(input_signal, encoded, name="cnn_feature_extractor")
    classifier.compile(loss="sparse_categorical_crossentropy", optimizer="Adam", metrics=["accuracy"])
    return classifier, feature_extractor


def confusion_rows(matrix: np.ndarray) -> list[list[object]]:
    rows = []
    for idx, label in enumerate(CLASS_LABELS):
        rows.append([label, *matrix[idx].tolist()])
    return rows


def write_csv(path: Path, header: list[str], rows: list[list[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def copy_robustness_runs(source: Path, output_dir: Path) -> None:
    if not source.exists():
        return
    original = pd.read_csv(source)
    runs = pd.DataFrame(
        {
            "run": np.arange(1, len(original) + 1),
            "cnn_test_accuracy_percent": original["Acuracy_CNN_teste"] * 100,
            "cnn_svm_linear_accuracy_percent": original["Acuracy_SVM_linear"] * 100,
            "cnn_svm_rbf_accuracy_percent": original["Acuracy_SVM_RBF"] * 100,
        }
    )
    runs.to_csv(output_dir / "result_robustness_runs.csv", index=False)

    summary_rows = []
    mapping = [
        ("CNN", "cnn_test_accuracy_percent"),
        ("CNN-SVM linear", "cnn_svm_linear_accuracy_percent"),
        ("CNN-SVM RBF", "cnn_svm_rbf_accuracy_percent"),
    ]
    for label, col in mapping:
        values = runs[col]
        summary_rows.append(
            [
                label,
                values.mean(),
                values.std(ddof=1),
                values.min(),
                values.quantile(0.25),
                values.median(),
                values.quantile(0.75),
                values.max(),
            ]
        )
    write_csv(
        output_dir / "result_robustness_summary.csv",
        ["model", "mean", "std", "min", "q1", "median", "q3", "max"],
        summary_rows,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate CNN-SVM bearing-classification result CSVs.")
    parser.add_argument("--epochs", type=int, default=900)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument("--robustness-source", type=Path, default=BASE / "Notebook" / "Resultado_final_07-05.csv")
    parser.add_argument("--use-saved-model", action="store_true", help="Use the saved 2023 CNN models instead of retraining.")
    parser.add_argument("--no-save-model", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    tf.keras.utils.set_random_seed(args.seed)

    y_train, y_test, s_train, s_test = build_windows(args.seed)

    stat_train = statistical_features(y_train)
    stat_test = statistical_features(y_test)
    np.savetxt(args.output_dir / "result_statistical_features_train.csv", stat_train, delimiter=",")
    np.savetxt(args.output_dir / "result_statistical_features_test.csv", stat_test, delimiter=",")
    np.savetxt(args.output_dir / "result_train_labels.csv", s_train, delimiter=",", fmt="%d")
    np.savetxt(args.output_dir / "result_test_labels.csv", s_test, delimiter=",", fmt="%d")
    result_rows = []
    confusion_header = ["true_class", *CLASS_LABELS]

    for model_name, plot_label, kernel in [
        ("Statistical features + linear SVM", "Stat.\\nSVM\\nlinear", "linear"),
        ("Statistical features + RBF SVM", "Stat.\\nSVM\\nRBF", "rbf"),
    ]:
        svm = SVC(decision_function_shape="ovo", kernel=kernel)
        svm.fit(stat_train, s_train)
        pred = svm.predict(stat_test)
        accuracy = metrics.accuracy_score(s_test, pred) * 100
        result_rows.append([model_name, plot_label, accuracy])
        cm = metrics.confusion_matrix(s_test, pred, labels=np.arange(10))
        write_csv(args.output_dir / f"result_confusion_{kernel}_statistical_svm.csv", confusion_header, confusion_rows(cm))

    if args.use_saved_model:
        cnn_classifier = load_model(BASE / "Notebook" / "model.h5", compile=False)
        cnn_classifier.compile(loss="sparse_categorical_crossentropy", optimizer="Adam", metrics=["accuracy"])
        feature_extractor = load_model(BASE / "Notebook" / "model_CNN.h5", compile=False)
        history = None
    else:
        cnn_classifier, feature_extractor = build_cnn(y_train.shape[1])
        history = cnn_classifier.fit(y_train, s_train, batch_size=2000, epochs=args.epochs, verbose=2)

    train_loss, train_acc = cnn_classifier.evaluate(y_train, s_train, verbose=0)
    test_loss, test_acc = cnn_classifier.evaluate(y_test, s_test, verbose=0)
    pred_prob = cnn_classifier.predict(y_test, verbose=0)
    pred_cnn = np.argmax(pred_prob, axis=1)
    cm_cnn = metrics.confusion_matrix(s_test, pred_cnn, labels=np.arange(10))
    write_csv(args.output_dir / "result_confusion_cnn.csv", confusion_header, confusion_rows(cm_cnn))
    result_rows.append(["CNN classifier", "CNN", test_acc * 100])

    features_train = feature_extractor.predict(y_train, verbose=0)
    features_test = feature_extractor.predict(y_test, verbose=0)
    np.savetxt(args.output_dir / "result_cnn_features_train.csv", features_train, delimiter=",")
    np.savetxt(args.output_dir / "result_cnn_features_test.csv", features_test, delimiter=",")

    for model_name, plot_label, kernel in [
        ("CNN features + linear SVM", "CNN-SVM\\nlinear", "linear"),
        ("CNN features + RBF SVM", "CNN-SVM\\nRBF", "rbf"),
    ]:
        svm = SVC(decision_function_shape="ovo", kernel=kernel)
        svm.fit(features_train, s_train)
        pred = svm.predict(features_test)
        accuracy = metrics.accuracy_score(s_test, pred) * 100
        result_rows.append([model_name, plot_label, accuracy])
        cm = metrics.confusion_matrix(s_test, pred, labels=np.arange(10))
        write_csv(args.output_dir / f"result_confusion_{kernel}_cnn_svm.csv", confusion_header, confusion_rows(cm))

    write_csv(args.output_dir / "result_accuracy_summary.csv", ["model", "plot_label", "test_accuracy_percent"], result_rows)
    training_rows = [
        ["source", "saved_model" if args.use_saved_model else "retrained"],
        ["seed", args.seed],
        ["train_loss", train_loss],
        ["train_accuracy_percent", train_acc * 100],
        ["test_loss", test_loss],
        ["test_accuracy_percent", test_acc * 100],
    ]
    if args.use_saved_model:
        training_rows.insert(1, ["training_epochs", "not_retrained"])
    else:
        training_rows.insert(1, ["training_epochs", args.epochs])
    write_csv(args.output_dir / "result_cnn_training_summary.csv", ["metric", "value"], training_rows)
    if history is not None:
        history_frame = pd.DataFrame(history.history)
        history_frame.insert(0, "epoch", np.arange(1, len(history_frame) + 1))
        history_frame.to_csv(args.output_dir / "result_cnn_training_history.csv", index=False)
    elif (args.output_dir / "result_cnn_training_history.csv").exists():
        (args.output_dir / "result_cnn_training_history.csv").unlink()

    copy_robustness_runs(args.robustness_source, args.output_dir)

    metadata = {
        "requested_epochs": args.epochs,
        "training_epochs": "not_retrained" if args.use_saved_model else args.epochs,
        "seed": args.seed,
        "train_shape": list(y_train.shape),
        "test_shape": list(y_test.shape),
        "tensorflow": tf.__version__,
        "source": "saved_model" if args.use_saved_model else "retrained",
    }
    (args.output_dir / "result_regeneration_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    if not args.no_save_model and not args.use_saved_model:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        cnn_classifier.save(MODEL_DIR / "cnn_classifier.keras")
        feature_extractor.save(MODEL_DIR / "cnn_feature_extractor.keras")

    print("Saved result CSVs to", args.output_dir)
    for row in result_rows:
        print(f"{row[0]}: {row[2]:.2f}%")


if __name__ == "__main__":
    main()

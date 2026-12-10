# -*- coding: utf-8 -*-
"""Train the SVM on the statistical features with and without standardization.

Reads the features and the labels saved by ``regenerate_bearing_results.py`` from ``results/`` and writes the
test accuracy of the linear and of the RBF kernel to ``results/result_statistical_standardized.csv``. The
standardization uses the mean and the standard deviation of the training windows.
"""
import numpy as np
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn import metrics

D = "results"
Xtr = np.loadtxt(D + "/result_statistical_features_train.csv", delimiter=",")
Xte = np.loadtxt(D + "/result_statistical_features_test.csv", delimiter=",")
ytr = np.loadtxt(D + "/result_train_labels.csv", delimiter=",").astype(int)
yte = np.loadtxt(D + "/result_test_labels.csv", delimiter=",").astype(int)
print("shapes:", Xtr.shape, Xte.shape, ytr.shape, yte.shape)
rows = []
for kernel in ["linear", "rbf"]:
    raw = SVC(decision_function_shape="ovo", kernel=kernel)
    raw.fit(Xtr, ytr)
    a_raw = metrics.accuracy_score(yte, raw.predict(Xte)) * 100
    std = make_pipeline(StandardScaler(), SVC(decision_function_shape="ovo", kernel=kernel))
    std.fit(Xtr, ytr)
    a_std = metrics.accuracy_score(yte, std.predict(Xte)) * 100
    rows.append((kernel, a_raw, a_std))
    print(f"{kernel:6s} raw={a_raw:.2f}  standardized={a_std:.2f}")
import csv
with open(D + "/result_statistical_standardized.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["kernel","raw_accuracy","standardized_accuracy"]); w.writerows(rows)
print("saved result_statistical_standardized.csv")

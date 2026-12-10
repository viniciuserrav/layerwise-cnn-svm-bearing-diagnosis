# -*- coding: utf-8 -*-
"""Test the paired differences between the models in the runs on the Paderborn data.

For each split, the selected SVM is compared with the SVM on ``dense32`` and with the CNN by the Wilcoxon
signed-rank test and by the paired t-test.

Input: the file ``pu_cv_selection.csv`` written by the notebook ``pu_crossdataset_experiments.ipynb``, read
from ``pu_outputs/``, one level above this folder.
Output: ``pu_outputs/pu_pairwise_tests.csv``.
"""
import os
import pandas as pd
from scipy.stats import wilcoxon, ttest_rel

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "pu_outputs", "pu_cv_selection.csv")
OUT = os.path.join(HERE, "..", "pu_outputs", "pu_pairwise_tests.csv")

d = pd.read_csv(SRC)
rows = []
for proto in d.protocol.unique():
    sub = d[d.protocol == proto]
    for a, b in [("test_selected", "test_dense32"), ("test_selected", "test_cnn")]:
        x, y = sub[a].values, sub[b].values
        try:
            w = wilcoxon(x, y)
            wstat, wp = float(w.statistic), float(w.pvalue)
        except ValueError:
            wstat, wp = float("nan"), float("nan")
        t = ttest_rel(x, y)
        rows.append({"protocol": proto, "comparison": f"{a} vs {b}", "n": len(sub),
                     "mean_a": x.mean(), "mean_b": y.mean(),
                     "wilcoxon_stat": wstat, "wilcoxon_p": wp,
                     "ttest_stat": float(t.statistic), "ttest_p": float(t.pvalue)})
r = pd.DataFrame(rows)
r.to_csv(OUT, index=False)
print(r.to_string(index=False))

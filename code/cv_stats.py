# -*- coding: utf-8 -*-
"""Summarize the ten runs of the layer selection on the CWRU data and test the paired differences.

Reads the file ``cv_selection.csv`` written by ``cwru_cv.py`` and prints the mean, the standard deviation,
and the minimum of the test accuracy of the selected SVM, of the SVM on ``dense32``, and of the CNN. The
selected SVM is compared with the other two models by the Wilcoxon signed-rank test, and with the SVM on
``dense32`` also by the paired t-test.

The path of the input file and the paths of the two output files are placeholders. Set them before running
the script.
"""
import pandas as pd, numpy as np
from scipy.stats import wilcoxon, ttest_rel
d = pd.read_csv(r"PATH/TO/RESOURCE")
print(d[["seed","selected_layer","selected_normalization","cv_mean_of_selected","test_acc_selected","test_acc_dense32_raw","test_acc_cnn_softmax","epochs"]].to_string(index=False))
sel = d.test_acc_selected.values; den = d.test_acc_dense32_raw.values; cnn = d.test_acc_cnn_softmax.values
diff = sel - den
print("\nselected: %.2f +/- %.2f (min %.2f)" % (sel.mean(), sel.std(ddof=1), sel.min()))
print("dense32 : %.2f +/- %.2f (min %.2f)" % (den.mean(), den.std(ddof=1), den.min()))
print("cnn     : %.2f +/- %.2f (min %.2f)" % (cnn.mean(), cnn.std(ddof=1), cnn.min()))
print("diff sel-dense per seed:", np.round(diff,2))
print("never worse:", (diff >= -1e-9).all())
w = wilcoxon(sel, den)  # zero differences are discarded, which is the default of SciPy
t = ttest_rel(sel, den)
print("Wilcoxon: W=%.1f p=%.4g" % (w.statistic, w.pvalue))
print("paired t: t=%.3f p=%.4g" % (t.statistic, t.pvalue))
# selection counts
print("\nselection counts:"); print(d.selected_layer.value_counts().to_string())
print("intermediate selected in", (d.selected_layer != "dense32").sum(), "of", len(d), "runs")
# vs CNN
w2 = wilcoxon(sel, cnn); print("Wilcoxon selected vs CNN: p=%.4g" % w2.pvalue)
# summary used in the paper
out = pd.DataFrame({
  "model": ["cv_selected_svm","dense32_linear_svm","cnn_softmax"],
  "mean": [sel.mean(), den.mean(), cnn.mean()],
  "std": [sel.std(ddof=1), den.std(ddof=1), cnn.std(ddof=1)],
  "min": [sel.min(), den.min(), cnn.min()],
  "max": [sel.max(), den.max(), cnn.max()],
})
out.to_csv(".", index=False)
d.to_csv(".", index=False)
print("\nsaved cwru_cv_summary.csv + cwru_cv_selection.csv to image_latex")

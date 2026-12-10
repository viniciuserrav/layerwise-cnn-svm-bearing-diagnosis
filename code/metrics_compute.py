# -*- coding: utf-8 -*-
"""Compute the accuracy and the macro-averaged recall, precision, and F1 score from confusion matrices.

Reads the confusion matrices of the five models of the single-run comparison from ``results/``, and the
confusion matrices of the SVM on ``pool2`` (linear kernel, raw features) of the 46 ablation runs from the
working folder. Writes three CSV files to ``results/``.
"""
import os, glob
import numpy as np
import pandas as pd

LAT = "results"
ABL = "."
CLASSES = ["B007","B014","B021","IR007","IR014","IR021","OR007","OR014","OR021","Normal"]

def load_cm(path):
    df = pd.read_csv(path, index_col=0)
    return df.values.astype(float)

def metrics_from_cm(cm):
    tp = np.diag(cm)
    support = cm.sum(1)               # true per class
    pred = cm.sum(0)                  # predicted per class
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support>0)
    precision = np.divide(tp, pred, out=np.zeros_like(tp), where=pred>0)
    f1 = np.divide(2*precision*recall, precision+recall,
                   out=np.zeros_like(tp), where=(precision+recall)>0)
    acc = tp.sum()/cm.sum()
    return dict(accuracy=acc*100,
                macro_recall=recall.mean()*100,
                macro_precision=precision.mean()*100,
                macro_f1=f1.mean()*100,
                per_class_recall=recall*100)

print("======== MAIN SINGLE-RUN MODELS ========")
single = {
    "Statistical + linear SVM": "result_confusion_linear_statistical_svm.csv",
    "Statistical + RBF SVM":    "result_confusion_rbf_statistical_svm.csv",
    "CNN classifier":           "result_confusion_cnn.csv",
    "CNN-SVM linear (dense)":   "result_confusion_linear_cnn_svm.csv",
    "CNN-SVM RBF (dense)":      "result_confusion_rbf_cnn_svm.csv",
}
rows=[]
for name,f in single.items():
    m = metrics_from_cm(load_cm(os.path.join(LAT,f)))
    rows.append((name, m["accuracy"], m["macro_recall"], m["macro_precision"], m["macro_f1"]))
    print(f"{name:26s} acc={m['accuracy']:6.2f}  macroRecall={m['macro_recall']:6.2f}  macroPrec={m['macro_precision']:6.2f}  macroF1={m['macro_f1']:6.2f}")
pd.DataFrame(rows, columns=["model","accuracy","macro_recall","macro_precision","macro_f1"]).to_csv(os.path.join(LAT,"result_extended_metrics_singlerun.csv"), index=False)

print("\n======== POOL2 LINEAR (46-run ablation aggregate) ========")
files = sorted(glob.glob(os.path.join(ABL, "run_*__cnn_layer__pool2__linear__raw.csv")))
print("runs found:", len(files))
accs=[]; mrec=[]; mf1=[]; per=[]
for f in files:
    m = metrics_from_cm(load_cm(f))
    accs.append(m["accuracy"]); mrec.append(m["macro_recall"]); mf1.append(m["macro_f1"]); per.append(m["per_class_recall"])
accs=np.array(accs); mrec=np.array(mrec); mf1=np.array(mf1); per=np.array(per)
print(f"accuracy   {accs.mean():.2f} +/- {accs.std(ddof=1):.2f}")
print(f"macroRecall {mrec.mean():.2f} +/- {mrec.std(ddof=1):.2f}")
print(f"macroF1     {mf1.mean():.2f} +/- {mf1.std(ddof=1):.2f}")
print("\nper-class recall (mean +/- std) over 46 runs:")
per_rows=[]
for i,c in enumerate(CLASSES):
    mu=per[:,i].mean(); sd=per[:,i].std(ddof=1)
    print(f"  {c:8s} {mu:6.2f} +/- {sd:4.2f}")
    per_rows.append((c, mu, sd))
pd.DataFrame(per_rows, columns=["class","mean_recall","std_recall"]).to_csv(os.path.join(LAT,"result_pool2_perclass_recall.csv"), index=False)
pd.DataFrame({"metric":["accuracy","macro_recall","macro_f1"],
             "mean":[accs.mean(),mrec.mean(),mf1.mean()],
             "std":[accs.std(ddof=1),mrec.std(ddof=1),mf1.std(ddof=1)]}).to_csv(os.path.join(LAT,"result_pool2_macro_metrics.csv"), index=False)
print("\nwrote: result_extended_metrics_singlerun.csv, result_pool2_perclass_recall.csv, result_pool2_macro_metrics.csv")

# -*- coding: utf-8 -*-
"""Select the feature-extraction layer of the CNN-SVM pipeline by cross-validation on the CWRU data.

    python code/cwru_cv.py            # ten runs, with seeds 1 to 10
    python code/cwru_cv.py --smoke    # short run, to test the installation

In each run, the network is trained on the training windows and the features of seven layers are extracted.
A linear SVM is evaluated on each layer, with raw and with standardized features, by five-fold stratified
cross-validation on the features of the training windows. The configuration with the highest mean score is
then trained on all training windows and evaluated on the test windows. The test windows are also used for
the two references of the run: the softmax output of the network and the SVM on ``dense32``.

The CWRU files are read from the folder given by the environment variable ``BEARING_DATA_CWRU`` (default:
``data/cwru``). The results are written to ``outputs/cv_grid.csv`` and ``outputs/cv_selection.csv`` after
every run.
"""
import os, sys, time, gc
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np, pandas as pd, random
from scipy.io import loadmat
from sklearn.svm import SVC
from sklearn import metrics
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import tensorflow as tf
from tensorflow.keras.layers import Conv1D, Dense, Flatten, Input, MaxPooling1D
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping

DATASET = os.environ.get("BEARING_DATA_CWRU", "data/cwru")
OUT = "outputs"
os.makedirs(OUT, exist_ok=True)

WIN = 604
FAULT_FILES = [f"{b}_{L}" for b in ["B007","B014","B021","IR007","IR014","IR021","OR007@6","OR014@6","OR021@6"] for L in range(4)]
NORMAL_FILES = ["normal_0","normal_1","normal_2","normal_3"]
LAYERS = ["pool1","pool2","pool3","conv4","conv5","flatten","dense32"]
NORMS = ["raw","standardized"]
KFOLD = 5
SEEDS = list(range(1, 11))  # ten runs
MAX_EPOCHS, BATCH, PATIENCE = 250, 512, 25
if "--smoke" in sys.argv:
    SEEDS = [1]; MAX_EPOCHS = 3; PATIENCE = 2; KFOLD = 3

def load_de(stem):
    mat = loadmat(os.path.join(DATASET, stem + ".mat"))
    k = [x for x in mat if x.endswith("_DE_time")][0]
    return np.asarray(mat[k], dtype=np.float32).reshape(-1, 1)

def build_windows(seed):
    """Cut the windows and split them as in the paper: 200 windows per fault record and 400 or 800 windows
    per normal record, with a random 80/20 split inside each record."""
    files = FAULT_FILES + NORMAL_FILES
    windows = {}
    for idx, stem in enumerate(files):
        sig = load_de(stem)
        count = 200 if idx < 36 else (400 if idx == 36 else 800)
        windows[stem] = sig[: count * WIN].reshape(count, WIN, 1)
    rng = np.random.RandomState(seed)
    o200 = rng.permutation(200)
    tr, te = [], []
    for stem in FAULT_FILES:
        tr.append(windows[stem][o200][:160]); te.append(windows[stem][o200][-40:])
    o400 = rng.permutation(400)
    tr.append(windows["normal_0"][o400][:320]); te.append(windows["normal_0"][o400][-80:])
    o800 = rng.permutation(800)
    for stem in ["normal_1","normal_2","normal_3"]:
        tr.append(windows[stem][o800][:640]); te.append(windows[stem][o800][-160:])
    xtr = np.concatenate(tr); xte = np.concatenate(te)
    ytr = np.concatenate([np.full(4*160,k) for k in range(9)] + [np.full(14*160,9)]).astype(np.int64)
    yte = np.concatenate([np.full(4*40,k) for k in range(9)] + [np.full(14*40,9)]).astype(np.int64)
    return xtr, xte, ytr, yte

def set_seeds(s):
    os.environ["PYTHONHASHSEED"]=str(s); random.seed(s); np.random.seed(s); tf.keras.utils.set_random_seed(s)

def build_cnn(L=604, n_classes=10):
    inp=Input(shape=(L,1),name="vibration_window")
    x=Conv1D(64,250,strides=2,padding="same",activation="relu",name="conv1")(inp)
    x=MaxPooling1D(2,name="pool1")(x); x=Conv1D(48,20,activation="relu",name="conv2")(x)
    x=MaxPooling1D(2,name="pool2")(x); x=Conv1D(36,16,activation="relu",name="conv3")(x)
    x=MaxPooling1D(2,name="pool3")(x); x=Conv1D(24,16,activation="relu",name="conv4")(x)
    x=Conv1D(8,7,activation="relu",name="conv5")(x); f=Flatten(name="flatten")(x)
    d=Dense(32,activation="sigmoid",name="dense32")(f)
    out=Dense(n_classes,activation="softmax",name="softmax")(d)
    m=Model(inp,out); m.compile(loss="sparse_categorical_crossentropy",optimizer="Adam",metrics=["accuracy"]); return m

def feats(model, layer, X):
    ex=Model(model.input, model.get_layer(layer).output)
    f=ex.predict(X, batch_size=2048, verbose=0)
    return f.reshape(f.shape[0], -1)

def make_svm(norm):
    if norm=="standardized":
        return make_pipeline(StandardScaler(), SVC(decision_function_shape="ovo", kernel="linear", C=1))
    return SVC(decision_function_shape="ovo", kernel="linear", C=1)

cv_rows, sel_rows = [], []
CVCSV = os.path.join(OUT,"cv_grid.csv"); SELCSV = os.path.join(OUT,"cv_selection.csv")

for seed in SEEDS:
    t0=time.perf_counter(); set_seeds(seed)
    xtr, xte, ytr, yte = build_windows(seed)
    # shuffle, so that the validation split of Keras is representative
    idx=np.random.permutation(len(xtr)); xtr, ytr = xtr[idx], ytr[idx]
    m=build_cnn()
    es=EarlyStopping(monitor="val_loss",patience=PATIENCE,restore_best_weights=True)
    h=m.fit(xtr,ytr,batch_size=BATCH,epochs=MAX_EPOCHS,validation_split=0.1,callbacks=[es],verbose=0)
    ep=len(h.history["loss"])
    _, cnn_te = m.evaluate(xte,yte,verbose=0)
    # features of all layers, extracted once
    F={ly:(feats(m,ly,xtr), feats(m,ly,xte)) for ly in LAYERS}
    best=(None,None,-1.0)
    for ly in LAYERS:
        ftr,_=F[ly]
        for norm in NORMS:
            skf=StratifiedKFold(n_splits=KFOLD, shuffle=True, random_state=seed)
            accs=[]
            tcv=time.perf_counter()
            for tri,vai in skf.split(ftr,ytr):
                svm=make_svm(norm); svm.fit(ftr[tri],ytr[tri])
                accs.append(metrics.accuracy_score(ytr[vai], svm.predict(ftr[vai]))*100)
            mu=float(np.mean(accs)); sd=float(np.std(accs,ddof=1))
            cv_rows.append({"seed":seed,"layer":ly,"normalization":norm,"cv_mean":mu,"cv_std":sd,
                            "cv_seconds":time.perf_counter()-tcv})
            if mu>best[2]: best=(ly,norm,mu)
    # selected configuration, trained on all training windows and evaluated on the test windows
    ly,norm,cvmu=best
    ftr,fte=F[ly]
    svm=make_svm(norm); svm.fit(ftr,ytr)
    te_acc=metrics.accuracy_score(yte, svm.predict(fte))*100
    # reference of the same run: SVM on dense32, the usual choice of the last hidden layer
    dtr,dte=F["dense32"]; svm_d=make_svm("raw"); svm_d.fit(dtr,ytr)
    dense_te=metrics.accuracy_score(yte, svm_d.predict(dte))*100
    sel_rows.append({"seed":seed,"selected_layer":ly,"selected_normalization":norm,
                     "cv_mean_of_selected":cvmu,"test_acc_selected":te_acc,
                     "test_acc_dense32_raw":dense_te,"test_acc_cnn_softmax":cnn_te*100,
                     "epochs":ep,"run_seconds":time.perf_counter()-t0})
    pd.DataFrame(cv_rows).to_csv(CVCSV,index=False); pd.DataFrame(sel_rows).to_csv(SELCSV,index=False)
    print(f"[seed {seed}] ep={ep} selected={ly}/{norm} cv={cvmu:.2f} test={te_acc:.2f} dense32={dense_te:.2f} cnn={cnn_te*100:.2f} ({time.perf_counter()-t0:.0f}s)", flush=True)
    del m,F,xtr,xte; tf.keras.backend.clear_session(); gc.collect()

df=pd.DataFrame(sel_rows)
print("\n=== SELECTION SUMMARY ===")
print(df["selected_layer"].value_counts().to_string())
print(f"test acc of CV-selected: {df.test_acc_selected.mean():.2f} +/- {df.test_acc_selected.std(ddof=1):.2f}")
print(f"test acc dense32 (default): {df.test_acc_dense32_raw.mean():.2f} +/- {df.test_acc_dense32_raw.std(ddof=1):.2f}")
print(f"test acc CNN softmax: {df.test_acc_cnn_softmax.mean():.2f} +/- {df.test_acc_cnn_softmax.std(ddof=1):.2f}")
print("DONE")

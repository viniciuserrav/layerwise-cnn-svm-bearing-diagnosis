# -*- coding: utf-8 -*-
"""Compare a random split with a leave-one-load-out split and test the effect of noise on the CWRU data.

    python code/crossload_snr.py            # complete experiment
    python code/crossload_snr.py --smoke    # short run, to test the installation

Each of the 40 records gives 200 windows of 604 samples. In the random split, 20% of the windows of all motor
loads are held out for the test. In the leave-one-load-out split, the windows of one motor load are held out.
Each split is repeated with three seeds. The network is trained with a batch size of 512 and early stopping,
with a patience of 25 epochs and at most 250 epochs. The noise test trains one network on the random split
and adds white Gaussian noise to the test windows only.

The CWRU files are read from the folder given by the environment variable ``BEARING_DATA_CWRU`` (default:
``data/cwru``). The results are written to ``outputs/`` after every training, so an interrupted run keeps the
trainings that have finished.
"""
import os, sys, time, gc
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np, pandas as pd, random
from scipy.io import loadmat
from sklearn.svm import SVC
from sklearn import metrics
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras.layers import Conv1D, Dense, Flatten, Input, MaxPooling1D
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping

DATASET = os.environ.get("BEARING_DATA_CWRU", "data/cwru")
OUT = "outputs"
os.makedirs(OUT, exist_ok=True)
WIN=604; NWIN=200
BASES=["B007","B014","B021","IR007","IR014","IR021","OR007@6","OR014@6","OR021@6","normal"]
LABELS=["B007","B014","B021","IR007","IR014","IR021","OR007","OR014","OR021","Normal"]
MAX_EPOCHS=250; BATCH=512; PATIENCE=25
SEEDS_A=[1,2,3]; SEEDS_B=[1,2,3]
SNRS=[np.inf,30,20,10,5,0,-5]
if "--smoke" in sys.argv:
    MAX_EPOCHS=4; PATIENCE=2; SEEDS_A=[1]; SEEDS_B=[1]; SNRS=[np.inf,0]

def load_de(stem):
    mat=loadmat(os.path.join(DATASET,stem+".mat")); k=[x for x in mat if x.endswith("_DE_time")][0]
    return np.asarray(mat[k],dtype=np.float32).reshape(-1)
def set_seeds(s):
    os.environ["PYTHONHASHSEED"]=str(s); random.seed(s); np.random.seed(s); tf.keras.utils.set_random_seed(s)
def build_cnn(L=604):
    inp=Input(shape=(L,1),name="vibration_window")
    x=Conv1D(64,250,strides=2,padding="same",activation="relu",name="conv1")(inp)
    x=MaxPooling1D(2,name="pool1")(x); x=Conv1D(48,20,activation="relu",name="conv2")(x)
    x=MaxPooling1D(2,name="pool2")(x); x=Conv1D(36,16,activation="relu",name="conv3")(x)
    x=MaxPooling1D(2,name="pool3")(x); x=Conv1D(24,16,activation="relu",name="conv4")(x)
    x=Conv1D(8,7,activation="relu",name="conv5")(x); x=Flatten(name="flatten")(x)
    d=Dense(32,activation="sigmoid",name="dense32")(x); out=Dense(10,activation="softmax",name="softmax")(d)
    m=Model(inp,out); m.compile(loss="sparse_categorical_crossentropy",optimizer="Adam",metrics=["accuracy"]); return m
def feats(model,layer,X):
    ex=Model(model.input,model.get_layer(layer).output); f=ex.predict(X,batch_size=2048,verbose=0); return f.reshape(f.shape[0],-1)
def train(xtr,ytr):
    # shuffle so the early-stopping validation_split is representative
    idx=np.random.permutation(len(xtr)); xtr,ytr=xtr[idx],ytr[idx]
    m=build_cnn()
    es=EarlyStopping(monitor="val_loss",patience=PATIENCE,restore_best_weights=True)
    h=m.fit(xtr,ytr,batch_size=BATCH,epochs=MAX_EPOCHS,validation_split=0.1,callbacks=[es],verbose=0)
    return m, len(h.history["loss"])
def eval_all(m,xtr,ytr,xte,yte):
    _,cnn=m.evaluate(xte,yte,verbose=0); out={"cnn_softmax":cnn*100}
    for layer in ["pool2","dense32"]:
        ftr,fte=feats(m,layer,xtr),feats(m,layer,xte)
        sv=SVC(decision_function_shape="ovo",kernel="linear",C=1); sv.fit(ftr,ytr)
        pred=sv.predict(fte); out[f"{layer}_linear_svm"]=metrics.accuracy_score(yte,pred)*100
        if layer=="pool2": out["_p2pred"]=pred
    return out

def bank():
    b={}
    for ci,base in enumerate(BASES):
        for L in range(4):
            sig=load_de(f"{base}_{L}"); b[(ci,L)]=sig[:NWIN*WIN].reshape(NWIN,WIN,1)
    return b

def save(rows):
    pd.DataFrame(rows).to_csv(os.path.join(OUT,"crossload_runs.csv"),index=False)

def add_awgn(X,snr,rng):
    if np.isinf(snr): return X
    Xf=X.reshape(X.shape[0],-1); Ps=np.mean(Xf**2,axis=1,keepdims=True)
    Pn=Ps/(10**(snr/10.0)); noise=rng.standard_normal(Xf.shape).astype(np.float32)*np.sqrt(Pn).astype(np.float32)
    return (Xf+noise).reshape(X.shape)

def main():
    B=bank(); rows=[]
    # Protocol A: random within-load
    for s in SEEDS_A:
        set_seeds(s)
        Xs=[B[(ci,L)] for ci in range(10) for L in range(4)]
        ys=[np.full(NWIN,ci) for ci in range(10) for L in range(4)]
        X=np.concatenate(Xs); y=np.concatenate(ys)
        xtr,xte,ytr,yte=train_test_split(X,y,test_size=0.2,stratify=y,random_state=s)
        t=time.perf_counter(); m,ep=train(xtr,ytr); r=eval_all(m,xtr,ytr,xte,yte)
        for k in ["cnn_softmax","pool2_linear_svm","dense32_linear_svm"]:
            rows.append({"protocol":"A_random_within_load","fold":"all","seed":s,"model":k,"test_accuracy_percent":r[k]})
        print(f"[A s{s}] ep={ep} cnn={r['cnn_softmax']:.2f} pool2={r['pool2_linear_svm']:.2f} dense32={r['dense32_linear_svm']:.2f} ({time.perf_counter()-t:.0f}s)",flush=True)
        save(rows); del m,X,y,xtr,xte; tf.keras.backend.clear_session(); gc.collect()
    # Protocol B: leave-one-load-out
    for ho in range(4):
        for s in SEEDS_B:
            set_seeds(s)
            trX=[B[(ci,L)] for ci in range(10) for L in range(4) if L!=ho]
            trY=[np.full(NWIN,ci) for ci in range(10) for L in range(4) if L!=ho]
            teX=[B[(ci,ho)] for ci in range(10)]; teY=[np.full(NWIN,ci) for ci in range(10)]
            xtr=np.concatenate(trX); ytr=np.concatenate(trY); xte=np.concatenate(teX); yte=np.concatenate(teY)
            t=time.perf_counter(); m,ep=train(xtr,ytr); r=eval_all(m,xtr,ytr,xte,yte)
            for k in ["cnn_softmax","pool2_linear_svm","dense32_linear_svm"]:
                rows.append({"protocol":"B_leave_one_load_out","fold":f"test_L{ho}","seed":s,"model":k,"test_accuracy_percent":r[k]})
            print(f"[B L{ho} s{s}] ep={ep} cnn={r['cnn_softmax']:.2f} pool2={r['pool2_linear_svm']:.2f} dense32={r['dense32_linear_svm']:.2f} ({time.perf_counter()-t:.0f}s)",flush=True)
            if s==SEEDS_B[0]:
                cm=metrics.confusion_matrix(yte,r["_p2pred"],labels=np.arange(10))
                pd.DataFrame(cm,index=LABELS,columns=LABELS).to_csv(os.path.join(OUT,f"cm_pool2svm_holdout_L{ho}.csv"))
            save(rows); del m,xtr,xte; tf.keras.backend.clear_session(); gc.collect()
    # noise test on a new network trained on the random split
    set_seeds(1)
    Xs=[B[(ci,L)] for ci in range(10) for L in range(4)]; ys=[np.full(NWIN,ci) for ci in range(10) for L in range(4)]
    X=np.concatenate(Xs); y=np.concatenate(ys)
    xtr,xte,ytr,yte=train_test_split(X,y,test_size=0.2,stratify=y,random_state=1)
    m,ep=train(xtr,ytr)
    sv=SVC(decision_function_shape="ovo",kernel="linear",C=1); sv.fit(feats(m,"pool2",xtr),ytr)
    rng=np.random.RandomState(123); snr_rows=[]
    for snr in SNRS:
        xn=add_awgn(xte,snr,rng); _,cnn=m.evaluate(xn,yte,verbose=0)
        p2=metrics.accuracy_score(yte,sv.predict(feats(m,"pool2",xn)))*100
        lab="inf" if np.isinf(snr) else str(int(snr))
        snr_rows.append({"snr_db":lab,"cnn_softmax":cnn*100,"pool2_linear_svm":p2})
        print(f"[SNR {lab}] cnn={cnn*100:.2f} pool2={p2:.2f}",flush=True)
    pd.DataFrame(snr_rows).to_csv(os.path.join(OUT,"snr_robustness.csv"),index=False)
    # summary
    df=pd.DataFrame(rows); g=df.groupby(["protocol","model"])["test_accuracy_percent"].agg(["mean","std","min","max","count"]).reset_index()
    g.to_csv(os.path.join(OUT,"crossload_summary.csv"),index=False)
    print("\n=== SUMMARY ==="); print(g.to_string(index=False)); print("DONE")

if __name__=="__main__": main()

"""Explanation- and selection-stability analysis (bootstrap).
For each bootstrap resample b: fit XGBoost on all variables and on the GA-selected subset,
compute mean |SHAP| (exact TreeSHAP) on the ORIGINAL data, and record the GA subset.
Usage: python stability.py DATASET B   (resumable; BUDGET env var = seconds)"""
import sys, os, time, pickle, numpy as np
from config import RES
from lib import *
import xgboost as xgb_lib
T0=time.time(); BUDGET=float(os.environ.get("BUDGET",230))
ds=sys.argv[1]; B=int(sys.argv[2]); X,y,_=load(ds); Xa=X.values; m=Xa.shape[1]; N=len(y)
for b in range(B):
    f=RES/f"stab_{ds}_{b}.pkl"
    if f.exists(): continue
    if time.time()-T0>BUDGET: print("budget; resume"); sys.exit(0)
    rng=np.random.RandomState(1000+b); idx=rng.randint(0,N,N)
    if len(np.unique(y[idx]))<2: continue
    p=Prep().fit(Xa[idx]); Xs=p.t(Xa[idx]); Xfull=p.t(Xa)
    def phi(model,cols): 
        C=model.get_booster().predict(xgb_lib.DMatrix(Xfull[:,cols]),pred_contribs=True)[:,:-1]; v=np.zeros(m); v[cols]=np.abs(C).mean(0); return v
    allc=list(range(m)); ma=xgb(b).fit(Xs,y[idx]); pa=phi(ma,allc)
    sel,_=ga_select(Xa[idx],y[idx],seed=b); sel=list(sel); mg=xgb(b).fit(Xs[:,sel],y[idx]); pg=phi(mg,sel)
    mask=np.zeros(m,int); mask[sel]=1
    pickle.dump(dict(phi_all=pa,phi_ga=pg,mask=mask),open(f,"wb")); print("done",ds,b,round(time.time()-T0,1))
print("ALL DONE",ds)

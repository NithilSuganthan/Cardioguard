"""Paired patient-level bootstrap tests between configurations with Holm correction.
Usage: python paired_tests.py DATASET B   -> results/paired_DATASET.json"""
import sys, json, numpy as np
from config import RES
from sklearn.metrics import roc_auc_score
ds=sys.argv[1]; B=int(sys.argv[2]); z=np.load(RES/f"oof_{ds}.npz"); y=z["y"]; N=len(y); R=3  # first 3 repetitions
P={k:z[k][:R] for k in ["XGB","XGB_GA","Hybrid"]}
pairs={"XGBGA-XGB":("XGB_GA","XGB"),"H-XGBGA":("Hybrid","XGB_GA"),"H-XGB":("Hybrid","XGB")}
rng=np.random.RandomState(7); D={k:{"auc":[],"acc":[]} for k in pairs}
for b in range(B):
    idx=rng.randint(0,N,N); yb=y[idx]
    if len(np.unique(yb))<2: continue
    m={c:(np.mean([roc_auc_score(yb,P[c][r][idx]) for r in range(R)]),np.mean([((P[c][r][idx]>=.5)==yb).mean()*100 for r in range(R)])) for c in P}
    for k,(a,c) in pairs.items(): D[k]["auc"].append(m[a][0]-m[c][0]); D[k]["acc"].append(m[a][1]-m[c][1])
out={}
for k in pairs:
    out[k]={}
    for met in ["auc","acc"]:
        a=np.array(D[k][met]); p=max(2*min((a<=0).mean(),(a>=0).mean()),1.0/len(a))
        out[k][met]=dict(mean=float(a.mean()),lo=float(np.percentile(a,2.5)),hi=float(np.percentile(a,97.5)),p_raw=float(p),n_boot=len(a))
json.dump(out,open(RES/f"paired_{ds}.json","w"),indent=1); print(ds,"done",len(a))

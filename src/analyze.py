import pickle, glob, numpy as np, json
from config import RES
import os; os.chdir(RES.parent)
RESDIR=str(RES)
from lib import load
from sklearn.metrics import roc_auc_score, accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score, brier_score_loss
CFG=["LR","SVM","RF","GB","ANFIS","XGB","XGB+GA","XGB+ANFIS","Hybrid"]
def collect(ds,nrep):
    X,y,_=load(ds); N=len(y); P={c:np.full((nrep,N),np.nan) for c in CFG}; metas=[]
    for k in range(nrep*5):
        d=pickle.load(open(f"results/{ds}_k{k}.pkl","rb")); r=k//5
        for c in CFG: P[c][r,d["te"]]=d["out"][c]
        metas.append(d["meta"])
    return X,y,P,metas
def mets(y,p):
    yh=(p>=0.5).astype(int)
    return dict(acc=accuracy_score(y,yh)*100,bacc=balanced_accuracy_score(y,yh)*100,prec=precision_score(y,yh,zero_division=0),rec=recall_score(y,yh),f1=f1_score(y,yh),auc=roc_auc_score(y,p),brier=brier_score_loss(y,np.clip(p,0,1)))
def avg(y,Pm,idx=None):  # Pm: nrep×N
    idx=np.arange(len(y)) if idx is None else idx
    ms=[mets(y[idx],Pm[r][idx]) for r in range(Pm.shape[0])]
    return {k:np.mean([m[k] for m in ms]) for k in ms[0]}
def boot(y,P,B=1000,seed=0):
    P={c:v[:3] for c,v in P.items()}
    rng=np.random.RandomState(seed); N=len(y); out={c:{k:[] for k in ["acc","bacc","f1","auc","brier"]} for c in CFG}; diffs={"H-XGB":{"auc":[],"acc":[]},"H-XGBGA":{"auc":[],"acc":[]},"XGBGA-XGB":{"auc":[],"acc":[]}}
    for b in range(B):
        idx=rng.randint(0,N,N)
        if len(np.unique(y[idx]))<2: continue
        m={c:avg(y,P[c],idx) for c in CFG}
        for c in CFG:
            for k in out[c]: out[c][k].append(m[c][k])
        for nm,(a,bb) in {"H-XGB":("Hybrid","XGB"),"H-XGBGA":("Hybrid","XGB+GA"),"XGBGA-XGB":("XGB+GA","XGB")}.items():
            diffs[nm]["auc"].append(m[a]["auc"]-m[bb]["auc"]); diffs[nm]["acc"].append(m[a]["acc"]-m[bb]["acc"])
    return out,diffs
import sys,os
R=json.load(open('results/summary.json')) if os.path.exists('results/summary.json') else {}
TODO=sys.argv[1:] 
for ds,nrep0 in [("HF",10),("UCI",10),("FRAM",3)]:
    if ds not in TODO: continue
    nrep=int(os.environ.get("REPS_"+ds,nrep0))
    X,y,P,metas=collect(ds,nrep); pt={c:avg(y,P[c]) for c in CFG}; bo,df=boot(y,P,B=100 if ds=="FRAM" else 200)
    ci={c:{k:[float(np.percentile(v,2.5)),float(np.percentile(v,97.5))] for k,v in bo[c].items()} for c in CFG}
    dd={}
    for nm,v in df.items():
        dd[nm]={}
        for k,a in v.items():
            a=np.array(a); dd[nm][k]=dict(mean=float(np.mean(pt["Hybrid"][k]-pt["XGB"][k]) if False else a.mean()),lo=float(np.percentile(a,2.5)),hi=float(np.percentile(a,97.5)),p=float(min(1,2*min((a<=0).mean(),(a>=0).mean()))))
    # fidelity of ANFIS to XGB (OOF class agreement and correlation) 
    fid=dict(agree=float(np.mean([( (P["ANFIS"][r]>=.5)==(P["XGB"][r]>=.5)).mean() for r in range(nrep)])*100),corr=float(np.mean([np.corrcoef(P["ANFIS"][r],P["XGB"][r])[0,1] for r in range(nrep)])))
    # feature selection stability
    from collections import Counter
    cnt=Counter(f for m in metas for f in m["selected"]); nsel=[len(m["selected"]) for m in metas]
    R[ds]=dict(N=int(len(y)),pos=float(y.mean()),m=int(X.shape[1]),nrep=nrep,pt=pt,ci=ci,diff=dd,fid=fid,sel_freq={k:v/len(metas) for k,v in cnt.most_common()},nsel_mean=float(np.mean(nsel)),nsel_sd=float(np.std(nsel)),majority=float(max(y.mean(),1-y.mean())*100),
        coefs=np.mean([m["coef"] for m in metas],axis=0).tolist())
    np.savez(f"results/oof_{ds}.npz",y=y,**{c.replace('+','_'):P[c] for c in CFG})
# LOSO
if 'LOSO' not in TODO: json.dump(R,open('results/summary.json','w'),indent=1); sys.exit(0)
X,y,site=load("UCI"); L={}
for s in ["Cleveland","Hungarian","Switzerland","VA Long Beach"]:
    d=pickle.load(open(f"results/UCI_loso_{s.replace(' ','')}.pkl","rb")); te=d["te"]; yt=y[te]
    L[s]=dict(n=int(len(te)),pos=float(yt.mean()),sel=d["meta"]["selected"],**{c:dict(auc=float(roc_auc_score(yt,d["out"][c])) if len(np.unique(yt))>1 else None,acc=float(accuracy_score(yt,d["out"][c]>=.5)*100)) for c in ["LR","RF","XGB","XGB+GA","Hybrid"]})
R["LOSO"]=L
json.dump(R,open("results/summary.json","w"),indent=1)
for ds in [d for d in ["HF","UCI","FRAM"] if d in TODO]:
    r=R[ds]; print(f"\n== {ds} N={r['N']} pos={r['pos']:.2f} majority={r['majority']:.1f} nsel={r['nsel_mean']:.1f}/{r['m']}")
    for c in CFG:
        p=r["pt"][c]; ci=r["ci"][c]; print(f"{c:10s} acc {p['acc']:.1f} [{ci['acc'][0]:.1f},{ci['acc'][1]:.1f}] bacc {p['bacc']:.1f} prec {p['prec']:.2f} rec {p['rec']:.2f} f1 {p['f1']:.2f} auc {p['auc']:.3f} [{ci['auc'][0]:.3f},{ci['auc'][1]:.3f}] brier {p['brier']:.3f}")
    for k,v in r["diff"].items(): print(k,{m:(round(x['mean'],3),round(x['lo'],3),round(x['hi'],3),round(x['p'],3)) for m,x in v.items()})
    print("fid",r["fid"],"coef",np.round(r["coefs"],2)); print({k:round(v,2) for k,v in list(r["sel_freq"].items())})
print(json.dumps(L,indent=0)[:1500])

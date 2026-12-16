import sys, os, time, pickle, numpy as np
from lib import *
from sklearn.model_selection import RepeatedStratifiedKFold
T0=time.time(); BUDGET=float(os.environ.get("BUDGET",230))
from config import RES
OUT=str(RES)+"/"

def components(Xtr,ytr,Xte,cols,feat,seed):
    cf=[cols[j] for j in feat]; A=Xtr[:,feat]; B=Xte[:,feat]
    names,ordr=top_k_by_gain(A,ytr,cf,k=min(4,len(feat)),seed=seed)
    skf=StratifiedKFold(5,shuffle=True,random_state=seed); ox=np.zeros(len(ytr)); oa=np.zeros(len(ytr))
    for tr,va in skf.split(A,ytr):
        ox[va]=xgb(seed).fit(A[tr],ytr[tr]).predict_proba(A[va])[:,1]
        oa[va]=ANFIS().fit(A[tr][:,ordr],ytr[tr]).predict(A[va][:,ordr])
    mx=xgb(seed).fit(A,ytr); ma=ANFIS().fit(A[:,ordr],ytr)
    px=mx.predict_proba(B)[:,1]; pa=ma.predict(B[:,ordr])
    st=LogisticRegression(C=1.0).fit(np.c_[ox,oa],ytr); ps=st.predict_proba(np.c_[px,pa])[:,1]
    return dict(xgb=px,anfis=pa,stack=ps,feat=cf,anfis_in=names,stack_coef=st.coef_[0].tolist())

def run_fold(X,y,tr,te,seed):
    cols=list(X.columns); Xa=X.values
    p=Prep().fit(Xa[tr]); Xtr=p.t(Xa[tr]); Xte=p.t(Xa[te]); ytr=y[tr]; out={}
    out["LR"]=LogisticRegression(max_iter=2000).fit(Xtr,ytr).predict_proba(Xte)[:,1]
    sv=SVC(probability=True,random_state=seed).fit(Xtr,ytr); out["SVM"]=sv.predict_proba(Xte)[:,1]
    out["RF"]=RandomForestClassifier(100,random_state=seed,n_jobs=1).fit(Xtr,ytr).predict_proba(Xte)[:,1]
    out["GB"]=GradientBoostingClassifier(random_state=seed).fit(Xtr,ytr).predict_proba(Xte)[:,1]
    allf=list(range(len(cols))); ca=components(Xtr,ytr,Xte,cols,allf,seed)
    out["XGB"]=ca["xgb"]; out["ANFIS"]=ca["anfis"]; out["XGB+ANFIS"]=ca["stack"]
    sel,_=ga_select(Xa[tr],ytr,seed)   # GA sees raw training data only (imputes/scales inside its own folds)
    cg=components(Xtr,ytr,Xte,cols,list(sel),seed)
    out["XGB+GA"]=cg["xgb"]; out["Hybrid"]=cg["stack"]; out["ANFIS+GA"]=cg["anfis"]
    meta=dict(selected=cg["feat"],anfis_in=cg["anfis_in"],coef=cg["stack_coef"])
    return out,meta

if __name__=="__main__":
    ds=sys.argv[1]; reps=int(sys.argv[2]); X,y,site=load(ds)
    if ds=="UCI" and len(sys.argv)>3 and sys.argv[3]=="loso":
        for s in ["Cleveland","Hungarian","Switzerland","VA Long Beach"]:
            f=OUT+f"UCI_loso_{s.replace(' ','')}.pkl"
            if os.path.exists(f): continue
            if time.time()-T0>BUDGET: print("budget"); sys.exit(0)
            te=np.where(site==s)[0]; tr=np.where(site!=s)[0]
            o,m=run_fold(X,y,tr,te,0); pickle.dump(dict(te=te,out=o,meta=m),open(f,"wb")); print("done",s,time.time()-T0)
        sys.exit(0)
    cv=RepeatedStratifiedKFold(n_splits=5,n_repeats=reps,random_state=42); 
    for k,(tr,te) in enumerate(cv.split(X,y)):
        f=OUT+f"{ds}_k{k}.pkl"
        if os.path.exists(f): continue
        if time.time()-T0>BUDGET: print("budget; resume"); sys.exit(0)
        o,m=run_fold(X,y,tr,te,k); pickle.dump(dict(k=k,te=te,out=o,meta=m),open(f,"wb")); print("done",ds,k,round(time.time()-T0,1))
    print("ALL DONE",ds)

import pickle, glob, json, itertools, numpy as np
from scipy.stats import kendalltau
from config import RES
from lib import load
out={}
def topk(v,k): return set(np.argsort(-v,kind="stable")[:k])
def jac(a,b): return len(a&b)/len(a|b)
for ds in ["HF","UCI","FRAM"]:
    X,y,_=load(ds); cols=list(X.columns); m=len(cols)
    D=[pickle.load(open(f,"rb")) for f in sorted(glob.glob(str(RES/f"stab_{ds}_*.pkl")))]; M=len(D)
    A=np.array([d["phi_all"] for d in D]); G=np.array([d["phi_ga"] for d in D]); S=np.array([d["mask"] for d in D])
    pairs=list(itertools.combinations(range(M),2)); k=3
    def stats(V):
        t=[kendalltau(V[i],V[j])[0] for i,j in pairs]; j3=[jac(topk(V[i],k),topk(V[j],k)) for i,j in pairs]
        top1=np.mean([np.argmax(V[i])==np.argmax(V[j]) for i,j in pairs]); return float(np.nanmean(t)),float(np.std(t)),float(np.mean(j3)),float(top1)
    ta=stats(A); tg=stats(G)
    # GA subset stability: mean pairwise Jaccard + Nogueira estimator
    jm=float(np.mean([jac(set(np.where(S[i])[0]),set(np.where(S[j])[0])) for i,j in pairs]))
    pf=S.mean(0); kbar=S.sum(1).mean(); var=(M/(M-1))*pf*(1-pf); nog=float(1-var.mean()/((kbar/m)*(1-kbar/m)))
    # agreement between all-variable and GA-model top-3 within resample, and reduction in size
    agree=float(np.mean([jac(topk(A[b],k),topk(G[b],k)) for b in range(M)]))
    out[ds]=dict(M=M,m=m,all_tau=ta[0],all_tau_sd=ta[1],all_top3=ta[2],all_top1=ta[3],ga_tau=tg[0],ga_tau_sd=tg[1],ga_top3=tg[2],ga_top1=tg[3],subset_jaccard=jm,nogueira=nog,size_mean=float(S.sum(1).mean()),size_sd=float(S.sum(1).std()),within_top3_agree=agree,
        top_all=[cols[i] for i in np.argsort(-A.mean(0))[:3]],sel_freq={cols[i]:float(pf[i]) for i in np.argsort(-pf)[:5]})
    print(ds,{k_:(round(v,3) if isinstance(v,float) else v) for k_,v in out[ds].items()})
json.dump(out,open(RES/"stability.json","w"),indent=1)

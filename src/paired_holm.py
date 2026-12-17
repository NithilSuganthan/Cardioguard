import json, numpy as np
from config import RES
S={}
for ds in ["HF","UCI","FRAM"]: S[ds]=json.load(open(RES/f"paired_{ds}.json"))
for met in ["auc","acc"]:
    items=[(ds,k) for ds in S for k in S[ds]]; ps=np.array([S[d][k][met]["p_raw"] for d,k in items]); order=np.argsort(ps); m=len(ps); adj=np.zeros(m); run=0
    for rank,i in enumerate(order): run=max(run,(m-rank)*ps[i]); adj[i]=min(1,run)
    for (d,k),a in zip(items,adj): S[d][k][met]["p_holm"]=float(a)
json.dump(S,open(RES/"paired_summary.json","w"),indent=1)
for d in S:
    for k in S[d]: print(d,k,{m:(round(S[d][k][m]["mean"],3),round(S[d][k][m]["lo"],3),round(S[d][k][m]["hi"],3),round(S[d][k][m]["p_raw"],4),round(S[d][k][m]["p_holm"],4)) for m in ("auc","acc")})

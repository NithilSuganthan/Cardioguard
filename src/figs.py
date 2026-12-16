import json, os, numpy as np, matplotlib; matplotlib.use("Agg")
from config import RES, FIG
os.chdir(RES.parent)
import matplotlib.pyplot as plt
from lib import *
from sklearn.metrics import roc_curve
R=json.load(open("results/summary.json")); OUT=str(FIG)+"/"
NAMES={"HF":"Heart failure (n=299)","UCI":"UCI heart disease (n=920)","FRAM":"Framingham (n=4,238)"}
plt.rcParams.update({"font.size":9,"font.family":"DejaVu Sans"})
# ---- Fig 2: ROC + AUC bars
fig,ax=plt.subplots(2,3,figsize=(11,6.6))
cols={"LR":"#7f7f7f","XGB":"#1f77b4","XGB+GA":"#2ca02c","Hybrid":"#d62728"}
for i,ds in enumerate(["HF","UCI","FRAM"]):
    z=np.load(f"results/oof_{ds}.npz"); y=z["y"]; a=ax[0,i]
    for c in ["LR","XGB","XGB_GA","Hybrid"]:
        fpr,tpr,_=roc_curve(y,z[c][0]); lab=c.replace("_","+"); a.plot(fpr,tpr,color=cols[lab],lw=1.6,label=f"{lab} (AUC {R[ds]['pt'][lab]['auc']:.2f})")
    a.plot([0,1],[0,1],"k--",lw=.7); a.set_title(NAMES[ds]); a.set_xlabel("False positive rate"); a.set_ylabel("True positive rate" if i==0 else ""); a.legend(loc="lower right",fontsize=7.5,frameon=False)
    CF=["LR","SVM","RF","GB","ANFIS","XGB","XGB+GA","XGB+ANFIS","Hybrid"]; b=ax[1,i]
    v=[R[ds]["pt"][c]["auc"] for c in CF]; lo=[R[ds]["pt"][c]["auc"]-R[ds]["ci"][c]["auc"][0] for c in CF]; hi=[R[ds]["ci"][c]["auc"][1]-R[ds]["pt"][c]["auc"] for c in CF]
    b.bar(range(9),v,yerr=[np.clip(lo,0,None),np.clip(hi,0,None)],color=["#bbbbbb"]*5+["#1f77b4","#2ca02c","#9467bd","#d62728"],capsize=2,lw=.5)
    b.set_xticks(range(9)); b.set_xticklabels(CF,rotation=45,ha="right",fontsize=7.5); b.set_ylim(0.5,1.0); b.set_ylabel("AUC" if i==0 else "")
fig.text(0.005,0.97,"a",fontsize=14,weight="bold"); fig.text(0.005,0.49,"b",fontsize=14,weight="bold")
plt.tight_layout(); plt.savefig(OUT+"fig2.png",dpi=200); plt.close()

# ---- explanation models on full data
expl={}
for ds in ["HF","UCI","FRAM"]:
    X,y,_=load(ds); cols_=list(X.columns); Xa=X.values; p=Prep().fit(Xa); Xs=p.t(Xa)
    sel,_=ga_select(Xa,y,0); sel=list(sel); cf=[cols_[j] for j in sel]
    m=xgb(0).fit(Xs[:,sel],y); C=m.get_booster().predict(__import__("xgboost").DMatrix(Xs[:,sel]),pred_contribs=True)
    names,ordr=top_k_by_gain(Xs[:,sel],y,cf,k=min(4,len(sel)),seed=0)
    an=ANFIS().fit(Xs[:,sel][:,ordr],y)
    expl[ds]=dict(X=X,y=y,Xs=Xs,sel=sel,cf=cf,m=m,C=C,names=names,ordr=ordr,an=an,p=p)
    print(ds,"GA full-data subset:",cf,"ANFIS inputs:",names)
# ---- Fig 3: global SHAP (3 panels) + HF patient waterfall
fig=plt.figure(figsize=(11,7)); gs=fig.add_gridspec(2,3,height_ratios=[1,1.05])
for i,ds in enumerate(["HF","UCI","FRAM"]):
    e=expl[ds]; mean=np.abs(e["C"][:,:-1]).mean(0); o=np.argsort(mean); a=fig.add_subplot(gs[0,i])
    a.barh([e["cf"][j] for j in o],mean[o],color="#1f77b4"); a.set_title(NAMES[ds],fontsize=9); a.set_xlabel("Mean |SHAP value| (log-odds)")
e=expl["HF"]; pr=e["m"].predict_proba(e["Xs"][:,e["sel"]])[:,1]; idx=int(np.argmin(np.abs(pr-0.75)+ (e['y']==0)*5)); c=e["C"][idx]; feats=e["cf"]
raw=e["X"].iloc[idx]; order=np.argsort(np.abs(c[:-1])); a=fig.add_subplot(gs[1,:]); base=c[-1]; cum=base
labels=[]; steps=[]
for j in order[::-1]: steps.append((feats[j],c[j])); 
for k,(f,v) in enumerate(steps):
    a.barh(k,v,left=cum,color="#d62728" if v>0 else "#1f77b4"); a.text(cum+v+(0.02 if v>0 else -0.02),k,f"{v:+.2f}",va="center",ha="left" if v>0 else "right",fontsize=8); cum+=v
a.set_yticks(range(len(steps))); a.set_yticklabels([f"{f} = {raw[f]:g}" for f,_ in steps]); a.invert_yaxis(); a.set_xlim(min(base,cum)-0.8,max(base,cum)+0.9); a.axvline(base,color="k",ls=":",lw=.8); a.axvline(cum,color="k",lw=.8)
a.set_xlabel(f"Model output (log-odds): baseline {base:+.2f} → {cum:+.2f} (predicted probability {1/(1+np.exp(-cum)):.2f})"); a.set_title("Patient-level explanation, heart failure dataset (example patient)",fontsize=9)
fig.text(0.005,0.97,"a",fontsize=14,weight="bold"); fig.text(0.005,0.5,"b",fontsize=14,weight="bold")
plt.tight_layout(); plt.savefig(OUT+"fig3.png",dpi=200); plt.close()
patient=dict(idx=idx,prob=float(1/(1+np.exp(-cum))),base=float(base),vals={f:float(raw[f]) for f in feats},contrib={f:float(c[feats.index(f)]) for f in feats},y=int(e["y"][idx]))
# ---- Fig 4: ANFIS MFs for HF ejection fraction (original units) + rule table
e=expl["HF"]; an=e["an"]; names=e["names"]; print("HF ANFIS inputs",names)
show=[n for n in names if n!='sex']; fig,axs=plt.subplots(1,len(show),figsize=(8,2.6)); axs=np.atleast_1d(axs)
Xraw=e["X"]; imp=e["p"].i.transform(Xraw.values); mu_=e["p"].s.mean_; sd_=e["p"].s.scale_; allc=list(Xraw.columns)
for a,nm in zip(axs,show):
    jj=names.index(nm)
    col=allc.index(nm); cc=an.c[jj]*sd_[col]+mu_[col]; ss=an.s[jj]*sd_[col]; xs=np.linspace(Xraw[nm].min(),min(Xraw[nm].max(),4.5) if nm=='serum_creatinine' else Xraw[nm].max(),200)
    o=np.argsort(cc)
    for q,lab in zip(o,["Low","High"]): a.plot(xs,np.exp(-(xs-cc[q])**2/(2*ss[q]**2)),label=lab)
    a.set_title('Serum creatinine' if nm=='serum_creatinine' else 'Ejection fraction',fontsize=9); a.set_xlabel("serum creatinine (mg/dL)" if nm=="serum_creatinine" else "ejection fraction (%)"); a.set_ylim(0,1.05); a.set_ylabel("Membership" if nm==show[0] else "")
axs[0].legend(frameon=False,fontsize=8); plt.tight_layout(); plt.savefig(OUT+"fig4.png",dpi=200); plt.close()
Xin=e["Xs"][:,e["sel"]][:,e["ordr"]]; Wn=an._w(Xin,an.c,an.s); out=an.predict(Xin); rules=[]
for r,comb in enumerate(an.rules):
    cov=Wn[:,r].mean(); avg=(Wn[:,r]*out).sum()/Wn[:,r].sum(); 
    # label: Low if MF index is the lower center
    lab=[]
    for jj,mi in enumerate(comb):
        o=np.argsort(an.c[jj]); lab.append(("Low" if mi==o[0] else "High")+" "+names[jj])
    rules.append(dict(rule=" AND ".join(lab),cov=float(cov),risk=float(avg)))
rules=sorted(rules,key=lambda d:-d["risk"]); json.dump(dict(patient=patient,rules=rules,hf_names=names,sel={k:v["cf"] for k,v in expl.items()},anfis_in={k:v["names"] for k,v in expl.items()},shap={k:dict(zip(v["cf"],map(float,np.abs(v["C"][:,:-1]).mean(0)))) for k,v in expl.items()}),open("results/expl.json","w"),indent=1)
print(json.dumps(patient,indent=0)); 
for r in rules[:3]+rules[-3:]: print(round(r["risk"],2),round(r["cov"],3),r["rule"])

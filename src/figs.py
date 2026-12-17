import json, os, numpy as np, matplotlib; matplotlib.use("Agg")
from config import RES, FIG
os.chdir(RES.parent)
import matplotlib.pyplot as plt
from lib import *
from sklearn.metrics import roc_curve
R=json.load(open("results/summary.json")); OUT=str(FIG)+"/"
NAMES={"HF":"Heart failure (n=299)","UCI":"UCI heart disease (n=920)","FRAM":"Framingham (n=4,238)"}
plt.rcParams.update({"font.size":7,"font.family":"DejaVu Sans","axes.linewidth":1.0,"xtick.major.width":1.0,"ytick.major.width":1.0,"ps.fonttype":42,"pdf.fonttype":42})
DPI=600
def save(fig,name):
    fig.savefig(OUT+name+".png",dpi=DPI); fig.savefig(OUT+name+".pdf"); fig.savefig(OUT+name+".eps")
# ---- Fig 2: ROC + AUC bars
fig,ax=plt.subplots(2,3,figsize=(7.1,4.6))
cols={"LR":"#7f7f7f","XGB":"#1f77b4","XGB+GA":"#2ca02c","Hybrid":"#d62728"}
for i,ds in enumerate(["HF","UCI","FRAM"]):
    z=np.load(f"results/oof_{ds}.npz"); y=z["y"]; a=ax[0,i]
    for c in ["LR","XGB","XGB_GA","Hybrid"]:
        fpr,tpr,_=roc_curve(y,z[c][0]); lab=c.replace("_","+"); a.plot(fpr,tpr,color=cols[lab],lw=1.6,label=f"{lab} (AUC {R[ds]['pt'][lab]['auc']:.2f})")
    a.plot([0,1],[0,1],"k--",lw=1.0); a.set_title(NAMES[ds]); a.set_xlabel("False positive rate"); a.set_ylabel("True positive rate" if i==0 else ""); a.legend(loc="lower right",fontsize=5.5,frameon=False)
    CF=["LR","SVM","RF","GB","ANFIS","XGB","XGB+GA","XGB+ANFIS","Hybrid"]; b=ax[1,i]
    v=[R[ds]["pt"][c]["auc"] for c in CF]; lo=[R[ds]["pt"][c]["auc"]-R[ds]["ci"][c]["auc"][0] for c in CF]; hi=[R[ds]["ci"][c]["auc"][1]-R[ds]["pt"][c]["auc"] for c in CF]
    colr=["#7f7f7f"]*5+["#1f77b4","#2ca02c","#9467bd","#d62728"]
    for q in range(9): b.errorbar(q,v[q],yerr=[[np.clip(lo[q],0,None)],[np.clip(hi[q],0,None)]],fmt="o",color=colr[q],ms=3.5,capsize=2,lw=1.0)
    b.set_xticks(range(9)); b.set_xticklabels(CF,rotation=45,ha="right",fontsize=5.5); b.set_ylim(0.5,1.0); b.grid(axis="y",lw=0.4,alpha=0.4); b.set_ylabel("AUC" if i==0 else "")
fig.text(0.005,0.97,"a",fontsize=7,weight="bold"); fig.text(0.005,0.49,"b",fontsize=7,weight="bold")
plt.tight_layout(); save(fig,"fig2"); plt.close()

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
fig=plt.figure(figsize=(7.1,5.4)); gs=fig.add_gridspec(2,3,height_ratios=[1,1.05])
for i,ds in enumerate(["HF","UCI","FRAM"]):
    e=expl[ds]; mean=np.abs(e["C"][:,:-1]).mean(0); o=np.argsort(mean); a=fig.add_subplot(gs[0,i])
    a.barh([e["cf"][j] for j in o],mean[o],color="#1f77b4"); a.set_title(NAMES[ds],fontsize=7); a.set_xlabel("Mean |SHAP value| (log-odds)")
e=expl["HF"]; pr=e["m"].predict_proba(e["Xs"][:,e["sel"]])[:,1]; idx=int(np.argmin(np.abs(pr-0.75)+ (e['y']==0)*5)); c=e["C"][idx]; feats=e["cf"]
raw=e["X"].iloc[idx]; order=np.argsort(np.abs(c[:-1])); a=fig.add_subplot(gs[1,:]); base=c[-1]; cum=base
labels=[]; steps=[]
for j in order[::-1]: steps.append((feats[j],c[j])); 
for k,(f,v) in enumerate(steps):
    a.barh(k,v,left=cum,color="#d62728" if v>0 else "#1f77b4"); a.text(cum+v+(0.02 if v>0 else -0.02),k,f"{v:+.2f}",va="center",ha="left" if v>0 else "right",fontsize=6.5); cum+=v
a.set_yticks(range(len(steps))); a.set_yticklabels([f"{f} = {raw[f]:g}" for f,_ in steps]); a.invert_yaxis(); a.set_xlim(min(base,cum)-0.8,max(base,cum)+0.9); a.axvline(base,color="k",ls=":",lw=.8); a.axvline(cum,color="k",lw=.8)
a.set_xlabel(f"Model output (log-odds): baseline {base:+.2f} → {cum:+.2f} (predicted probability {1/(1+np.exp(-cum)):.2f})"); a.set_title("Patient-level explanation, heart failure dataset (example patient)",fontsize=7)
fig.text(0.005,0.97,"a",fontsize=7,weight="bold"); fig.text(0.005,0.5,"b",fontsize=7,weight="bold")
plt.tight_layout(); save(fig,"fig3"); plt.close()
patient=dict(idx=idx,prob=float(1/(1+np.exp(-cum))),base=float(base),vals={f:float(raw[f]) for f in feats},contrib={f:float(c[feats.index(f)]) for f in feats},y=int(e["y"][idx]))
# ---- Fig 4: ANFIS MFs for HF ejection fraction (original units) + rule table
e=expl["HF"]; an=e["an"]; names=e["names"]; print("HF ANFIS inputs",names)
show=[n for n in names if n!='sex']; fig,axs=plt.subplots(1,len(show),figsize=(5.0,1.8)); axs=np.atleast_1d(axs)
Xraw=e["X"]; imp=e["p"].i.transform(Xraw.values); mu_=e["p"].s.mean_; sd_=e["p"].s.scale_; allc=list(Xraw.columns)
for a,nm in zip(axs,show):
    jj=names.index(nm)
    col=allc.index(nm); cc=an.c[jj]*sd_[col]+mu_[col]; ss=an.s[jj]*sd_[col]; xs=np.linspace(Xraw[nm].min(),min(Xraw[nm].max(),4.5) if nm=='serum_creatinine' else Xraw[nm].max(),200)
    o=np.argsort(cc)
    for q,lab in zip(o,["Low","High"]): a.plot(xs,np.exp(-(xs-cc[q])**2/(2*ss[q]**2)),label=lab)
    a.set_title('Serum creatinine' if nm=='serum_creatinine' else 'Ejection fraction',fontsize=7); a.set_xlabel("serum creatinine (mg/dL)" if nm=="serum_creatinine" else "ejection fraction (%)"); a.set_ylim(0,1.05); a.set_ylabel("Membership" if nm==show[0] else "")
axs[0].legend(frameon=False,fontsize=6.5); plt.tight_layout(); save(fig,"figS1"); plt.close()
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

# ---- Fig 5: stability
St=json.load(open("results/stability.json")); fig,ax=plt.subplots(1,3,figsize=(7.1,2.5)); xs=np.arange(3); lab=["Heart\nfailure","UCI","Framingham"]; ds_=["HF","UCI","FRAM"]; w=0.36
a=ax[0]; a.bar(xs-w/2,[St[d]["all_tau"] for d in ds_],w,yerr=[St[d]["all_tau_sd"] for d in ds_],color="#1f77b4",capsize=2,label="All variables"); a.bar(xs+w/2,[St[d]["ga_tau"] for d in ds_],w,yerr=[St[d]["ga_tau_sd"] for d in ds_],color="#d62728",capsize=2,label="GA-selected subset"); a.set_ylabel("Kendall's τ of SHAP rankings"); a.set_ylim(0,1); a.set_xticks(xs); a.set_xticklabels(lab); a.legend(frameon=False,fontsize=5.5,loc="upper right")
a=ax[1]; a.bar(xs-w/2,[St[d]["all_top3"] for d in ds_],w,color="#1f77b4"); a.bar(xs+w/2,[St[d]["ga_top3"] for d in ds_],w,color="#d62728"); a.set_ylabel("Top-3 variable overlap (Jaccard)"); a.set_ylim(0,1); a.set_xticks(xs); a.set_xticklabels(lab)
a=ax[2]; a.bar(xs-w/2,[St[d]["subset_jaccard"] for d in ds_],w,color="#7f7f7f",label="Mean pairwise Jaccard"); a.bar(xs+w/2,[St[d]["nogueira"] for d in ds_],w,color="#2ca02c",label="Nogueira stability"); a.set_ylabel("Stability of selected subset"); a.set_ylim(0,1); a.set_xticks(xs); a.set_xticklabels(lab); a.legend(frameon=False,fontsize=5.5,loc="upper right")
for i,t in enumerate("abc"): ax[i].text(-0.28,1.04,t,transform=ax[i].transAxes,fontsize=7,weight="bold")
plt.tight_layout(); save(fig,"fig4"); plt.close()

# ---- Fig 1: pipeline schematic (vector)
from matplotlib.patches import FancyBboxPatch
fig,a=plt.subplots(figsize=(5.0,6.0)); a.set_xlim(0,10); a.set_ylim(0,12.6); a.axis("off")
def box(x,y,w,h,t,c):
    a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.05,rounding_size=0.15",fc=c,ec="#333333",lw=0.7)); a.text(x+w/2,y+h/2,t,ha="center",va="center",fontsize=6.5)
def arr(x1,y1,x2,y2): a.annotate("",xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle="-|>",lw=0.8,color="#333333"))
box(1.5,11.2,7,1.2,"Three public cohorts\n(heart failure, UCI heart disease, Framingham)","#dbe9f6"); arr(5,11.2,5,10.5)
box(1.5,9.3,7,1.2,"Nested repeated cross-validation\nall learning steps use training folds only","#eeeeee"); arr(5,9.3,5,8.6)
box(1.5,7.5,7,1.1,"Preprocessing: median imputation, standardization","#e3f1dc"); arr(5,7.5,5,6.8)
box(1.5,5.6,7,1.2,"Genetic-algorithm feature selection\n(fitness: inner-CV AUC and subset size)","#fff2cc"); arr(3.2,5.6,2.4,4.9); arr(6.8,5.6,7.6,4.9)
box(0.3,3.7,4.3,1.2,"XGBoost\nrisk probability","#dbe9f6"); box(5.4,3.7,4.3,1.2,"ANFIS (top-4 variables)\nfuzzy rules","#ead9f2")
arr(3.4,3.7,3.4,3.1); arr(7.0,3.7,7.0,3.1)
box(2.6,1.9,5.8,1.2,"Logistic stacker on out-of-fold outputs\n(hybrid prediction)","#fde0dc")
arr(1.2,3.7,1.2,1.5); arr(5.5,1.9,5.5,1.5)
box(0.1,0.1,3.4,1.4,"TreeSHAP attribution\n(global, patient-level)","#ead9f2"); box(3.9,0.1,6.0,1.4,"Evaluation: accuracy, AUC, paired tests,\nleave-one-hospital-out, stability","#eeeeee")
fig.savefig(OUT+"fig1.png",dpi=DPI,bbox_inches="tight",pad_inches=0.05); fig.savefig(OUT+"fig1.pdf",bbox_inches="tight",pad_inches=0.05); fig.savefig(OUT+"fig1.eps",bbox_inches="tight",pad_inches=0.05); plt.close()

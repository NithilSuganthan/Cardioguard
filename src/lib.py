import numpy as np, pandas as pd, warnings, itertools
warnings.filterwarnings("ignore")
from scipy.optimize import minimize
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from config import DATA
def load(name):
    if name=="HF":
        d=pd.read_csv(DATA/"heart_failure_clinical_records_dataset.csv").drop(columns="time")
        y=d.pop("DEATH_EVENT").values; site=None
    elif name=="FRAM":
        d=pd.read_csv(DATA/"framingham.csv"); y=d.pop("TenYearCHD").values; site=None
    elif name=="UCI":
        cols=["age","sex","cp","trestbps","chol","fbs","restecg","thalach","exang","oldpeak","slope","ca","thal","num"]
        fs=[("Cleveland","processed.cleveland.data"),("Hungarian","processed.hungarian.data"),("Switzerland","processed.switzerland.data"),("VA Long Beach","processed.va.data")]
        parts=[]
        for s,f in fs:
            t=pd.read_csv(DATA/"uci"/f,header=None,names=cols,na_values="?"); t["site"]=s; parts.append(t)
        d=pd.concat(parts,ignore_index=True); d.loc[d.chol==0,"chol"]=np.nan
        y=(d.pop("num").values>0).astype(int); site=d.pop("site").values
    return d.astype(float), y, site

def xgb(seed=0): return XGBClassifier(n_estimators=100,max_depth=3,learning_rate=0.1,subsample=0.8,colsample_bytree=0.8,eval_metric="logloss",n_jobs=1,verbosity=0,random_state=seed)

class Prep:
    def fit(self,X): self.i=SimpleImputer(strategy="median").fit(X); self.s=StandardScaler().fit(self.i.transform(X)); return self
    def t(self,X): return self.s.transform(self.i.transform(X))

# ---------------- ANFIS (first-order Sugeno, Gaussian MFs, hybrid LSE + gradient-free MF tuning)
class ANFIS:
    def __init__(self,nmf=2,maxiter=15,lam=1e-2): self.nmf=nmf; self.maxiter=maxiter; self.lam=lam
    def _rules(self,k): return np.array(list(itertools.product(range(self.nmf),repeat=k)))
    def _mu(self,X,c,s):  # X N×k ; c,s k×nmf -> N×k×nmf
        return np.exp(-((X[:,:,None]-c[None])**2)/(2*s[None]**2))
    def _w(self,X,c,s):
        mu=self._mu(X,c,s); R=self.rules; W=np.ones((len(X),len(R)))
        for j in range(X.shape[1]): W*=mu[:,j,R[:,j]]
        W=W+1e-12; return W/W.sum(1,keepdims=True)
    def _design(self,X,c,s):
        Wn=self._w(X,c,s); A=np.hstack([np.ones((len(X),1)),X]); 
        return (Wn[:,:,None]*A[:,None,:]).reshape(len(X),-1)
    def _lse(self,Phi,y): 
        n=Phi.shape[1]; return np.linalg.solve(Phi.T@Phi+self.lam*np.eye(n),Phi.T@y)
    def fit(self,X,y):
        k=X.shape[1]; self.k=k; self.rules=self._rules(k)
        qs=np.linspace(0.2,0.8,self.nmf)
        c0=np.stack([np.quantile(X[:,j],qs) for j in range(k)]); s0=np.full((k,self.nmf),0.0)
        for j in range(k): s0[j,:]=max(np.std(X[:,j])/ (self.nmf) ,0.2)
        th0=np.concatenate([c0.ravel(),np.log(s0).ravel()])
        def unpack(th): return th[:k*self.nmf].reshape(k,self.nmf),np.exp(th[k*self.nmf:]).reshape(k,self.nmf)
        def loss(th):
            c,s=unpack(th); P=self._design(X,c,s); z=self._lse(P,y); r=P@z-y; return np.mean(r**2)
        res=minimize(loss,th0,method="L-BFGS-B",options={"maxiter":self.maxiter,"maxfun":self.maxiter*(len(th0)+1)})
        self.c,self.s=unpack(res.x); self.z=self._lse(self._design(X,self.c,self.s),y); return self
    def predict(self,X): return np.clip(self._design(X,self.c,self.s)@self.z,0,1)

def top_k_by_gain(Xs,y,cols,k=4,seed=0):
    m=xgb(seed).fit(Xs,y); imp=m.get_booster().get_score(importance_type="total_gain")
    g=np.array([imp.get(f"f{j}",0.0) for j in range(Xs.shape[1])]); order=np.argsort(-g)
    return [cols[j] for j in order[:k]], order[:k]

# ---------------- Genetic algorithm
def ga_select(X,y,seed,alpha=0.9,pop=16,gens=8,pc=0.8,elite=2):
    rng=np.random.RandomState(seed); m=X.shape[1]; cache={}
    skf=StratifiedKFold(3,shuffle=True,random_state=seed); folds=list(skf.split(X,y))
    def acc(ch):
        key=tuple(ch)
        if key in cache: return cache[key]
        idx=np.where(np.array(ch)==1)[0]; a=[]
        for tr,va in folds:
            p=Prep().fit(X[tr][:,idx]); mdl=xgb(seed).fit(p.t(X[tr][:,idx]),y[tr]); a.append(roc_auc_score(y[va],mdl.predict_proba(p.t(X[va][:,idx]))[:,1]))
        cache[key]=float(np.mean(a)); return cache[key]
    def fit_(ch): return alpha*acc(ch)+(1-alpha)*(1-sum(ch)/m)
    pm=1.0/m
    P=[(rng.rand(m)<0.6).astype(int) for _ in range(pop)]
    for ch in P:
        if ch.sum()==0: ch[rng.randint(m)]=1
    for g in range(gens):
        F=np.array([fit_(ch) for ch in P]); order=np.argsort(-F); newP=[P[i].copy() for i in order[:elite]]
        w=F-F.min()+1e-3; w=w/w.sum()
        while len(newP)<pop:
            a,b=P[rng.choice(pop,p=w)],P[rng.choice(pop,p=w)]
            if rng.rand()<pc: cut=rng.randint(1,m); c=np.concatenate([a[:cut],b[cut:]])
            else: c=a.copy()
            flip=rng.rand(m)<pm; c=np.where(flip,1-c,c)
            if c.sum()==0: c[rng.randint(m)]=1
            newP.append(c)
        P=newP
    F=np.array([fit_(ch) for ch in P]); best=P[int(np.argmax(F))]
    return np.where(best==1)[0], cache

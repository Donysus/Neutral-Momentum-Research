import numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
exec(open("common.py").read())
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression
d=pd.read_pickle("data/stage2.pkl"); W=decay(d["W_m"],10)
cs = r.where(univ).std(axis=1)*100                     # today's cross-sectional dispersion, known at close t
ld = np.log(cs).dropna()
p = pd.Series(np.nan,index=ld.index); trans={}
for yr in range(2013,2027):
    tr=ld[ld.index<f"{yr}-01-01"]
    fit=MarkovRegression(tr,k_regimes=2,switching_variance=True).fit(disp=False)
    hi=int(np.argmax([fit.params[f"const[{k}]"] for k in range(2)]))
    up=ld[ld.index<f"{yr+1}-01-01"]
    f=MarkovRegression(up,k_regimes=2,switching_variance=True).filter(fit.params)
    P=np.asarray(fit.regime_transition)[:,:,0]; pred=np.asarray(f.filtered_marginal_probabilities)@P.T
    s=pd.Series(pred[:,hi],index=up.index); p.loc[s.index[s.index.year==yr]]=s[s.index.year==yr]
    trans[yr]=(P[hi,hi], P[1-hi,1-hi])
print("stay probs (hi,lo) last fit", trans[2026], "expected hi-regime duration days", 1/(1-trans[2026][0]))
p=p.reindex(W.index).ffill()
ic=d["ic_m"]; reg=(p.reindex(ic.index)>0.5)
print("IC hi-disp regime", ic[reg].mean(), "lo", ic[~reg].mean(), "share hi", reg.mean())
var={}
var["base"]=W
lev=(cs.rolling(252).median()/cs.rolling(21).mean()).clip(0.25,2).reindex(W.index).fillna(1)
var["disp_scaled"]=W.mul(lev,axis=0)
for fl in [0.0,0.25,0.5]:
    var[f"mkv_disp_floor{fl}"]=W.mul((1-p).clip(fl,1).fillna(1),axis=0)
for k,Wx in var.items():
    g,n,to=pnl(Wx); s=[]
    for lo,hi in [("2013","2019"),("2020","2026")]:
        x=n.loc[lo:hi]; cum=(1+x).cumprod(); dd=(cum/cum.cummax()-1).min()
        s.append(f"SR {sh(x):5.2f} ret {x.mean()*252:6.2%} vol {x.std()*np.sqrt(252):5.2%} DD {dd:6.2%} TO {to.loc[lo:hi].mean():.3f} gross {Wx.abs().sum(1).loc[lo:hi].mean():.2f}")
    print(f"{k:20s} IS {s[0]} || OOS {s[1]}")
    var[k]=n
pd.DataFrame(var).to_pickle("data/stage3.pkl"); p.to_pickle("data/p_disp.pkl")

import numpy as np, pandas as pd, json, warnings
warnings.filterwarnings("ignore")
exec(open("common.py").read())
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
d=pd.read_pickle("data/stage2.pkl"); Wraw=d["W_m"]; ic=d["ic_m"]; W=decay(Wraw,10)
s3=pd.read_pickle("data/stage3.pkl")
g,n,to=pnl(W); out={}
for per,lo,hi in [("IS_2011_2019","2011","2019"),("OOS_2020_2026","2020","2026"),("FULL","2011","2026")]:
    x=n.loc[lo:hi]; i=ic.loc[lo:hi]; cum=(1+x).cumprod()
    out[per]=dict(net_sharpe=sh(x),gross_sharpe=sh(g.loc[lo:hi]),ann_ret=x.mean()*252,ann_vol=x.std()*np.sqrt(252),
      maxdd=(cum/cum.cummax()-1).min(),turnover=to.loc[lo:hi].mean(),corr_spy=x.corr(m.reindex(x.index)),
      ic=i.mean(),icir_daily=i.mean()/i.std(),icir_ann=i.mean()/i.std()*np.sqrt(252),ic_hit=(i>0).mean())
beta_exp=(Wraw*beta.reindex(Wraw.index).fillna(0)).sum(1)
out["neutrality"]=dict(max_abs_net=float(Wraw.sum(1).abs().max()),max_abs_beta=float(beta_exp.abs().max()),avg_names=float((Wraw!=0).sum(1).mean()))
disp=fwd.reindex(ic.index).where(univ.reindex(ic.index)).std(axis=1); q=pd.qcut(disp,5,labels=False)
gr=(Wraw*fwd.reindex(Wraw.index).fillna(0)).sum(1)
out["dispersion_quintiles"]=dict(ic=ic.groupby(q).mean().to_dict(),pnl_bps=(gr.groupby(q.reindex(gr.index)).mean()*1e4).to_dict())
out["markov_dispersion_gate_floor0.25_OOS_sharpe"]=sh(s3["mkv_disp_floor0.25"].loc["2020":"2026"])
json.dump(out,open("results.json","w"),indent=1,default=float)
print(json.dumps(out,indent=1,default=lambda v: round(float(v),4)))
fig,ax=plt.subplots(figsize=(8,3.2)); (1+n.loc["2011-07":]).cumprod().plot(ax=ax,lw=1.2,color="#1f4e79",label="net of 5 bps costs")
ax.axvline(pd.Timestamp("2020-01-01"),ls="--",c="grey"); ax.text(pd.Timestamp("2020-02-01"),ax.get_ylim()[1]*0.98,"holdout",va="top",fontsize=8,color="grey")
ax.set_title("Residual momentum, sector, beta and dollar neutral, gross 1x",fontsize=10); ax.legend(fontsize=8); ax.grid(alpha=.3); fig.tight_layout(); fig.savefig("equity_curve.png",dpi=130)

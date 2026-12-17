import numpy as np, pandas as pd, warnings, matplotlib
warnings.filterwarnings("ignore"); matplotlib.use("Agg"); import matplotlib.pyplot as plt
exec(open("common.py").read())
d=pd.read_pickle("data/stage2.pkl"); ic=d["ic_m"]; Wm=d["W_m"]
disp=fwd.reindex(ic.index).where(univ.reindex(ic.index)).std(axis=1); q=pd.qcut(disp,5,labels=False)
gr=(Wm*fwd.reindex(Wm.index).fillna(0)).sum(1)*1e4
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.linewidth":0.8,"xtick.direction":"in","ytick.direction":"in",
 "xtick.top":True,"ytick.right":True,"axes.grid":True,"grid.color":"#d9d9d9","grid.linewidth":0.5,"grid.linestyle":"--","axes.axisbelow":True})
O="figures/"
def bars(s,ylab,out):
    g=s.groupby(q.reindex(s.index)); mu=g.mean(); se=g.std()/np.sqrt(g.count())
    f,ax=plt.subplots(figsize=(6,4.5),dpi=200)
    ax.bar(mu.index,mu.values,width=.55,color=["#4d4d4d" if v>0 else "#b2182b" for v in mu],edgecolor="black",linewidth=.6,
           yerr=1.96*se.values,capsize=4,error_kw=dict(elinewidth=.8,ecolor="black"))
    ax.axhline(0,color="black",lw=.8); ax.set_xticks(range(5)); ax.set_xticklabels(["Q1\n(low)","Q2","Q3","Q4","Q5\n(high)"])
    ax.set_xlabel("Next-day cross-sectional return dispersion quintile"); ax.set_ylabel(ylab)
    ax.grid(axis="x",visible=False); f.tight_layout(); f.savefig(O+out)
bars(gr,"Mean gross P&L (bps per day)","pnl_by_dispersion.png")
bars(ic,"Mean daily Spearman rank IC","ic_by_dispersion.png")
c=(1+pd.read_pickle("data/stage3.pkl")["base"].loc["2011-07":]).cumprod()
f,ax=plt.subplots(figsize=(6,4.5),dpi=200); ax.plot(c.index,c.values,color="black",lw=.9)
ax.axvspan(pd.Timestamp("2020-01-01"),c.index[-1],color="#bdbdbd",alpha=.35,lw=0,label="Out-of-sample (2020 to 2026)")
ax.set_ylabel("Cumulative net return (growth of 1)"); ax.set_xlabel("Date"); ax.legend(loc="upper left",frameon=False,fontsize=9)
ax.set_xlim(c.index[0],c.index[-1]); f.tight_layout(); f.savefig(O+"growth.png")

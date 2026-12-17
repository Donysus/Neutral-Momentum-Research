"""Stage 2: dispersion diagnosis, combo signal, vol targeting, Markov regime on the strategy itself.
Selection on IS only."""
import numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
exec(open("common.py").read())
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

eps = r.sub(beta.shift(1).mul(m, axis=0))
eps_s = eps.sub(eps.T.groupby(sector.reindex(names)).transform("mean").T)
resmom = eps_s.rolling(231).sum().shift(21) / eps_s.rolling(231).std().shift(21)
rev21 = -eps_s.rolling(21).sum()

W_m = build(resmom); W_r = build(rev21)
ic_m = daily_ic(W_m)
disp = fwd.reindex(ic_m.index).where(univ.reindex(ic_m.index)).std(axis=1)
q = pd.qcut(disp, 5, labels=False)
print("resmom IC by next-day dispersion quintile:", ic_m.groupby(q).mean().round(4).to_dict())
print("IC acf lag1..5:", [round(ic_m.autocorr(k), 3) for k in range(1, 6)])

def combo(a, wa):
    C = wa * W_m.div(W_m.abs().sum(1), axis=0) + (1 - wa) * W_r.div(W_r.abs().sum(1), axis=0)
    return C.div(C.abs().sum(1), axis=0).fillna(0)

def voltarget(W, tgt=0.10, look=63):
    g = (W * fwd.reindex(W.index).fillna(0)).sum(axis=1)
    rv = g.rolling(look).std().shift(1) * np.sqrt(252)   # vol known at t (uses P&L through t-1... earned at t)
    lev = (tgt / rv).clip(0, 4).fillna(0)
    return W.mul(lev, axis=0)

def markov_gate(W, floor=0.25):
    g = (W * fwd.reindex(W.index).fillna(0)).sum(axis=1).shift(1).dropna() * 100  # P&L known at t
    p = pd.Series(np.nan, index=g.index)
    for yr in range(2013, 2027):
        tr = g[g.index < f"{yr}-01-01"]
        fit = MarkovRegression(tr, k_regimes=2, switching_variance=True).fit(disp=False)
        bad = int(np.argmin([fit.params[f"const[{k}]"] for k in range(2)]))
        up = g[g.index < f"{yr+1}-01-01"]
        f = MarkovRegression(up, k_regimes=2, switching_variance=True).filter(fit.params)
        fp = np.asarray(f.filtered_marginal_probabilities)
        P = fit.regime_transition                        # one-step-ahead: p(t+1|t) = P p(t|t)
        P = np.asarray(P)[:, :, 0]
        pred = fp @ P.T
        s = pd.Series(pred[:, bad], index=up.index); p.loc[s.index[s.index.year == yr]] = s[s.index.year == yr]
    return W.mul((1 - p).clip(floor, 1).reindex(W.index).fillna(1), axis=0), p

cands = {}
for wa in [1.0, 0.75, 0.5]:
    base = decay(combo(None, wa) if wa < 1 else W_m, 5 if wa < 1 else 10)
    cands[f"combo{wa}"] = base
    cands[f"combo{wa}_vt"] = voltarget(base)
    mg, _ = markov_gate(base); cands[f"combo{wa}_mkv"] = mg
    cands[f"combo{wa}_mkv_vt"] = voltarget(mg)
for k, Wx in cands.items():
    g, n, to = pnl(Wx)
    row = []
    for lo, hi in [("2013", "2019"), ("2020", "2026")]:
        row.append(f"SR {sh(n.loc[lo:hi]):5.2f} ret {n.loc[lo:hi].mean()*252:6.2%} TO {to.loc[lo:hi].mean():.3f}")
    print(f"{k:18s} IS13-19 {row[0]} || OOS {row[1]}", flush=True)
pd.to_pickle(dict(W_m=W_m, W_r=W_r, ic_m=ic_m), "data/stage2.pkl")

"""
Sector, beta and dollar neutral cross-sectional momentum with a Markov regime gate.
All construction is causal: weights at close t use data through t and earn r(t+1).
"""
import numpy as np, pandas as pd, warnings, json
from scipy.stats import spearmanr
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression
warnings.filterwarnings("ignore")

px = pd.read_pickle("data/close.pkl"); vol = pd.read_pickle("data/volume.pkl")
meta = pd.read_csv("data/constituents.csv"); meta["t"] = meta.Symbol.str.replace(".", "-", regex=False)
sector = meta.set_index("t")["GICS Sector"]
spy = px.pop("SPY"); vol = vol.drop(columns="SPY")
names = [c for c in px.columns if c in sector.index]; px, vol = px[names], vol[names]
r = px.pct_change(fill_method=None); m = spy.pct_change()
fwd = r.shift(-1)                                   # return earned by weights formed at t

# ---------- universe: 252d history, price > 5, top 400 by 63d dollar volume ----------
dv = (px * vol).rolling(63).mean()
hist = px.notna().rolling(260).sum() >= 252
univ = hist & (px > 5) & (dv.rank(axis=1, ascending=False) <= 400)

# ---------- rolling 252d beta vs SPY, shrunk toward 1 ----------
W = 252
X = r.fillna(0); Y = m.fillna(0)
cov = (X.mul(Y, axis=0)).rolling(W).mean() - X.rolling(W).mean().mul(Y.rolling(W).mean(), axis=0)
beta = cov.div(Y.rolling(W).var(ddof=0), axis=0)
beta = 0.67 * beta + 0.33 * 1.0

# ---------- raw signal: 12-1 momentum ----------
mom = np.log(px.shift(21) / px.shift(252))

sec_d = pd.get_dummies(sector.reindex(names)).astype(float)   # n x 11

def neutralize(sig_row, beta_row, mask):
    """rank -> OLS residual on [sector dummies, beta]. Residual is orthogonal to
    the sector dummies (each sector nets to zero, so dollar neutral) and to beta."""
    idx = mask & sig_row.notna() & beta_row.notna()
    s = sig_row[idx].rank(pct=True) - 0.5
    D = sec_d.loc[s.index]; D = D.loc[:, D.sum() > 1]
    Z = np.column_stack([D.values, beta_row[idx].values])
    coef, *_ = np.linalg.lstsq(Z, s.values, rcond=None)
    e = s.values - Z @ coef
    return pd.Series(e, s.index)

dates = px.index[px.index >= "2011-06-01"]
raw_w, ic_raw, ic_neu = {}, {}, {}
for d in dates:
    if univ.loc[d].sum() < 100: continue
    e = neutralize(mom.loc[d], beta.loc[d], univ.loc[d])
    w = e / e.abs().sum()                                     # gross = 1, net = 0
    raw_w[d] = w
    f = fwd.loc[d, w.index]; ok = f.notna()
    if ok.sum() > 50:
        ic_neu[d] = spearmanr(e[ok], f[ok])[0]
        s0 = mom.loc[d, w.index]; ic_raw[d] = spearmanr(s0[ok], f[ok])[0]
Wt = pd.DataFrame(raw_w).T.reindex(columns=names).fillna(0)
ic_neu, ic_raw = pd.Series(ic_neu), pd.Series(ic_raw)

# ---------- 21-day horizon IC (non-overlapping, monthly) ----------
fwd21 = px.shift(-21) / px - 1
ic21 = {}
for d in Wt.index[::21]:
    w = Wt.loc[d]; w = w[w != 0]; f = fwd21.loc[d, w.index]; ok = f.notna()
    if ok.sum() > 50: ic21[d] = spearmanr(w[ok], f[ok])[0]
ic21 = pd.Series(ic21)

# ---------- turnover control: 10-day linear decay of target weights ----------
def decay(Wd, k):
    out = sum(Wd.shift(i).fillna(0) * (k - i) for i in range(k)) / (k * (k + 1) / 2)
    return out.div(out.abs().sum(axis=1), axis=0).fillna(0)
Wd = decay(Wt, 10)

# ---------- Markov switching regime gate on SPY returns, annual causal refits ----------
mret = (m * 100).dropna()
p_hi = pd.Series(np.nan, index=mret.index)
for yr in range(2012, 2027):
    tr = mret[mret.index < f"{yr}-01-01"]
    fit = MarkovRegression(tr, k_regimes=2, switching_variance=True).fit(disp=False)
    hi = int(np.argmax([fit.params[f"sigma2[{k}]"] for k in range(2)]))
    upto = mret[mret.index < f"{yr+1}-01-01"]
    filt = MarkovRegression(upto, k_regimes=2, switching_variance=True).filter(fit.params)
    pf = pd.Series(np.asarray(filt.filtered_marginal_probabilities)[:, hi], index=upto.index)
    p_hi.loc[pf.index[pf.index.year == yr]] = pf[pf.index.year == yr]
gate = (1 - p_hi).clip(0.25, 1).reindex(Wd.index).ffill().fillna(1)   # never fully off
Wg = Wd.mul(gate, axis=0)

# ---------- P&L ----------
COST = 5e-4   # 5 bps one-way
def pnl(Wx):
    g = (Wx * fwd.reindex(Wx.index)[names].fillna(0)).sum(axis=1)
    to = Wx.diff().abs().sum(axis=1).fillna(0)
    return g, g - COST * to, to
def stats(x, lab):
    x = x.dropna(); a = x.mean() * 252; v = x.std() * np.sqrt(252)
    cum = (1 + x).cumprod(); dd = (cum / cum.cummax() - 1).min()
    return dict(name=lab, ann_ret=a, ann_vol=v, sharpe=a / v, maxdd=dd, n=len(x))

res, out = {}, []
for lab, Wx in [("daily_rebal", Wt), ("decay10", Wd), ("decay10_regime", Wg)]:
    g, n, to = pnl(Wx); res[lab] = n
    for per, lo, hi_ in [("IS 2011-2019", "2011", "2019"), ("OOS 2020-2026", "2020", "2026")]:
        s = stats(n.loc[lo:hi_], lab); s["period"] = per
        s["gross_sharpe"] = stats(g.loc[lo:hi_], lab)["sharpe"]
        s["daily_turnover"] = to.loc[lo:hi_].mean()
        s["corr_spy"] = n.loc[lo:hi_].corr(m.reindex(n.index).loc[lo:hi_])
        out.append(s)
tab = pd.DataFrame(out)
print(tab.round(3).to_string())

def icstats(s): return dict(mean=s.mean(), std=s.std(), icir=s.mean() / s.std(), hit=(s > 0).mean(), n=len(s))
print("raw mom daily IC", icstats(ic_raw))
print("neutral daily IC", icstats(ic_neu))
print("neutral 21d IC  ", icstats(ic21))
for per, lo, hi_ in [("IS", "2011", "2019"), ("OOS", "2020", "2026")]:
    print(per, "daily", icstats(ic_neu.loc[lo:hi_]), "21d", icstats(ic21.loc[lo:hi_]))

# ex-ante neutrality checks
net = Wt.sum(axis=1); bexp = (Wt * beta.reindex(Wt.index)[names].fillna(0)).sum(axis=1)
secexp = pd.DataFrame({s: Wt[[c for c in names if sector[c] == s]].sum(axis=1) for s in sector.unique()})
print("max |net|", net.abs().max(), "max |beta exp|", bexp.abs().max(), "max |sector exp|", secexp.abs().max().max())
print("avg names", (Wt != 0).sum(axis=1).mean(), "regime gate mean", gate.mean(), "share hi-vol (p>.5)", (p_hi > .5).mean())
# crash windows
for lo, hi_ in [("2020-02-19", "2020-03-23"), ("2020-11-01", "2021-03-31"), ("2022-01-01", "2022-12-31"), ("2025-03-01", "2025-05-31")]:
    print(lo, hi_, {k: round(((1 + v.loc[lo:hi_]).prod() - 1) * 100, 2) for k, v in res.items()})
pd.DataFrame(res).to_pickle("data/pnl.pkl"); p_hi.to_pickle("data/p_hi.pkl")
tab.to_csv("results.csv", index=False)

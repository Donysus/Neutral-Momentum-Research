from scipy.stats import spearmanr
px = pd.read_pickle("data/close.pkl"); vol = pd.read_pickle("data/volume.pkl")
meta = pd.read_csv("data/constituents.csv"); meta["t"] = meta.Symbol.str.replace(".", "-", regex=False)
sector = meta.set_index("t")["GICS Sector"]
spy = px.pop("SPY"); vol = vol.drop(columns="SPY")
names = [c for c in px.columns if c in sector.index]; px, vol = px[names], vol[names]
r = px.pct_change(fill_method=None); m = spy.pct_change(); fwd = r.shift(-1)
dv = (px * vol).rolling(63).mean()
univ = (px.notna().rolling(260).sum() >= 252) & (px > 5) & (dv.rank(axis=1, ascending=False) <= 400)
X = r.fillna(0); Y = m.fillna(0)
cov = X.mul(Y, axis=0).rolling(252).mean() - X.rolling(252).mean().mul(Y.rolling(252).mean(), axis=0)
beta = 0.67 * cov.div(Y.rolling(252).var(ddof=0), axis=0) + 0.33
sec_d = pd.get_dummies(sector.reindex(names)).astype(float)
DEC = {"rev_5d": 3, "rev_21d": 5}
COST = 5e-4

def neutralize(s_row, b_row, mask):
    idx = mask & s_row.notna() & b_row.notna() & np.isfinite(s_row)
    s = s_row[idx].rank(pct=True) - 0.5
    D = sec_d.loc[s.index]; D = D.loc[:, D.sum() > 1]
    Z = np.column_stack([D.values, b_row[idx].values])
    coef, *_ = np.linalg.lstsq(Z, s.values, rcond=None)
    return pd.Series(s.values - Z @ coef, s.index)

def build(S):
    out = {}
    for d in px.index[px.index >= "2011-06-01"]:
        if univ.loc[d].sum() < 100: continue
        e = neutralize(S.loc[d], beta.loc[d], univ.loc[d]); out[d] = e / e.abs().sum()
    return pd.DataFrame(out).T.reindex(columns=names).fillna(0)

def decay(W, k):
    if k <= 1: return W
    o = sum(W.shift(i).fillna(0) * (k - i) for i in range(k))
    return o.div(o.abs().sum(axis=1), axis=0).fillna(0)

def daily_ic(W):
    F = fwd.reindex(W.index)
    ic = {}
    for d in W.index:
        w = W.loc[d]; w = w[w != 0]; f = F.loc[d, w.index]; ok = f.notna()
        if ok.sum() > 50: ic[d] = spearmanr(w[ok], f[ok])[0]
    return pd.Series(ic)

def pnl(W):
    g = (W * fwd.reindex(W.index).fillna(0)).sum(axis=1); to = W.diff().abs().sum(axis=1).fillna(0)
    return g, g - COST * to, to

def sh(x): x = x.dropna(); return x.mean() / x.std() * np.sqrt(252)

def report(k, W, Wd):
    ic = daily_ic(W); g, n, to = pnl(Wd)
    for per, lo, hi in [("IS", "2011", "2019"), ("OOS", "2020", "2026")]:
        i = ic.loc[lo:hi]
        print(f"{k:12s} {per:3s} IC {i.mean():.4f} ICIR(d) {i.mean()/i.std():.3f} | gross SR {sh(g.loc[lo:hi]):.2f} net SR {sh(n.loc[lo:hi]):.2f} TO {to.loc[lo:hi].mean():.3f} annret {n.loc[lo:hi].mean()*252:.3%}", flush=True)

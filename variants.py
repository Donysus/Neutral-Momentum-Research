"""Signal variants, selected on IS (2011-2019) only. OOS is printed but not used for selection."""
import numpy as np, pandas as pd, warnings, sys
warnings.filterwarnings("ignore")
exec(open("common.py").read())

eps = r.sub(beta.shift(1).mul(m, axis=0))            # market-residual daily return
eps_s = eps.sub(eps.T.groupby(sector.reindex(names)).transform("mean").T)  # also strip sector mean
sig = {}
sig["mom_12_1"] = np.log(px.shift(21) / px.shift(252))
num = eps_s.rolling(231).sum().shift(21); den = eps_s.rolling(231).std().shift(21)
sig["resmom_12_1"] = num / den                       # Blitz-Huij-Martens style residual momentum
sig["rev_5d"] = -eps_s.rolling(5).sum()              # residual short-term reversal
sig["rev_21d"] = -eps_s.rolling(21).sum()

which = sys.argv[1:] or list(sig)
for k in which:
    W = build(sig[k]); Wd = decay(W, int(DEC.get(k, 10)))
    report(k, W, Wd)

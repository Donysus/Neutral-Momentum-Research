import pandas as pd, yfinance as yf
c=pd.read_csv('data/constituents.csv')
t=[s.replace('.','-') for s in c.Symbol]+['SPY']
d=yf.download(t,start='2010-01-01',end='2026-12-17',auto_adjust=True,progress=False,threads=True,group_by='column')
d['Close'].to_pickle('data/close.pkl'); d['Volume'].to_pickle('data/volume.pkl')
print(d['Close'].shape, d['Close'].dropna(axis=1,how='all').shape, d.index.min(), d.index.max())

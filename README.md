# Neutral Cross-Sectional Momentum: from raw signal to a sector, beta and dollar neutral book

Daily research pipeline on the 400 most liquid current S&P 500 names, Jul 2011 to Dec 2026.
Design choices were made on 2011 to 2019 only; 2020 to 2026 is a holdout.

## Pipeline (all causal: weights at close t earn the return of t+1)
1. **Signal.** 12-1 residual momentum: daily returns minus beta times SPY, minus the sector mean,
   summed over days t-252 to t-21 and divided by their volatility (Blitz, Huij and Martens style).
2. **Rank.** Cross-sectional percentile rank, centred at zero.
3. **Neutralize.** OLS of the ranked signal on 11 GICS sector dummies plus a 252-day beta
   (shrunk 0.67 toward 1). The residual is orthogonal to every regressor, so the book has zero net,
   zero beta and zero exposure to each sector by construction (max absolute exposure about 5e-15).
4. **Scale.** Weights equal the residual divided by the sum of absolute residuals: gross 1, net 0.
5. **Trade.** 10-day linear decay of target weights; 5 bps one-way cost on turnover.

## Results (net of costs)
| | IS 2011 to 2019 | Holdout 2020 to 2026 | Full |
|---|---|---|---|
| Mean daily rank IC | 0.012 | 0.017 | 0.014 |
| Annualized ICIR | 1.33 | 1.55 | 1.43 |
| Net Sharpe | 0.14 | 0.46 | 0.32 |
| Annual return, vol | 0.5%, 3.5% | 3.0%, 6.6% | 1.6%, 5.1% |
| Max drawdown | -7.0% | -9.7% | -9.7% |
| Daily turnover | 3.1% | 3.3% | 3.2% |
| Correlation to SPY | -0.08 | -0.05 | -0.06 |

## Main finding: why a 1.4 ICIR becomes a 0.3 Sharpe
IC is a rank correlation and weights every day equally; P&L is roughly IC times cross-sectional
dispersion. Sorting days by next-day dispersion:

| Dispersion quintile | 1 | 2 | 3 | 4 | 5 (highest) |
|---|---|---|---|---|---|
| Mean IC | 0.023 | 0.023 | 0.030 | 0.011 | **-0.016** |
| Gross P&L, bps per day | 2.3 | 2.4 | 4.2 | 1.2 | **-5.8** |

The worst fifth of days (crash and rebound days) erases most of the gain from the other four.
IC autocorrelation is near zero (lag 1: 0.02), so the annualized ICIR is not inflated by overlap.

## Regime gates tested and rejected
Two-state Markov-switching models (statsmodels), refit annually on expanding windows, using
one-step-ahead predicted probabilities (filtered probability times the transition matrix):
* SPY volatility regime gate on raw momentum: holdout Sharpe 0.39 to about 0.
* Cross-sectional dispersion regime gate (regime duration about 28 days): holdout Sharpe 0.46 to 0.21.
* Strategy P&L regime gate: holdout Sharpe 0.46 to 0.12.

The losses sit in single-day dispersion spikes, not in slow regimes a Markov chain can forecast.

## Known limitations
* **Survivorship bias.** The universe is today's S&P 500 list; names that left the index are missing.
* Yahoo Finance adjusted closes; no borrow cost or short constraints; close-to-close fills.
* A single factor. Expect a low Sharpe on its own; the value is the construction and diagnosis.

## Figures
![P&L by dispersion quintile](figures/pnl_by_dispersion.png)
![IC by dispersion quintile](figures/ic_by_dispersion.png)
![Growth of 1, net of costs](figures/growth.png)

## Run
```
pip install -r requirements.txt
mkdir -p data
curl -s https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv -o data/constituents.csv
python dl.py && python stage2.py && python stage3.py && python final.py && python figures.py
```
`pipeline.py` is the first pass (raw momentum, market-volatility Markov gate). `variants.py` compares candidate signals.

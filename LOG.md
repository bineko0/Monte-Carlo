# Day 1: Statistics

**Question:** is Bitcoin's average daily return different from 0? (1,613 days, 2018-08 to 2022-12, code in `notebooks/00_statistics.ipynb`)

**1. ADF: is there a stable mean to test?**
Model: `y_t = c + φ · y_(t-1) + e_t`. H0: φ = 1 (unit root, random walk). H1: φ < 1 (returns to a fixed mean).
- Log price: p = 0.691, can't reject H0. Price behaves like a random walk.
- Log return: p < 0.001, reject H0. No unit root, so I can treat the mean as constant.
- ADF does not check the variance, so it does not prove that returns are stationary.

**2. Histogram and QQ plot: what do returns look like?**
Very fat tails: kurtosis 23 (normal: 3). The t-test still works, because an average of 1,613 days is close to normal.

**3. t-test: is the mean 0?**
H0: mean = 0. Mean = 0.12% per day, t = 1.30, p = 0.194, 95% range -0.06% to +0.30%.
Can't reject H0. This does not prove that the mean is 0: at a Sharpe of 0.61, I need about 10 years of data to reach t = 1.96, and I have 4.4.

**4. Newey-West: can I trust the standard error (SE)?**
The normal SE assumes uncorrelated observations. Newey-West corrects the SE for correlation; the mean stays the same.

| Data | Normal SE | Newey-West SE | t |
|---|---|---|---|
| Daily return (7 lags) | 0.094% | 0.093% | 1.29 → 1.30 |
| 24h label on 15m bars (96 lags) | 0.009% | 0.075% | **12.53 → 1.58** |

Neighbouring 24h labels share 95 of their 96 steps, so the normal SE is far too small. Day 3 needs Newey-West for OLS. 96 lags is still a bit optimistic (192 lags: t = 1.43).

**Conclusion:** the mean return is positive, but the data can't separate it from 0.

# Day 2: Monte Carlo

**Question:** how much can each winning model lose in the 5% worst scenarios?

**1. New win rule** (`out_of_sample.py`)
- Reuse the IS and OOS results from Phase 1.
- Drop the condition "median OOS Sharpe > 0". A sub-cluster now wins if its median Sharpe falls by less than 50% from IS to OOS.
- Update the winning sub-clusters: 231 → 236.

**2. Trade statistics** (`trade_stats.py`)
- For each winning model, describe its OOS trades: number of trades, mean, std, skew, kurtosis, win rate, worst and best trade.

**3. Price scenarios** (`scenarios.py`)
- Simulate new price paths by joining random blocks of real OOS bars.
- Plot a small example (`plotting/scenarios.py`).

**4. Monte Carlo** (`montecarlo.py`, ongoing)

These functions (`path.py`) work on one model in one scenario, and use `numba` for speed:
- `sma_signal`, `rsi_signal`: recalculate the model's signals.
- `path_drawdown`: calculate its max drawdown, net of costs.

Then `tail` summarizes all scenarios of each model:
- MDD95: in 95 of 100 scenarios, the max drawdown is smaller than this.
- The average max drawdown of the 5% worst scenarios.

# Day 3: Finish Monte Carlo

Passes 1 and 2, the final models and the time check ran on `1h` only (round 1, the only `1h` round with winners). `15m` and `30m` are still to run.

**Briefly**: finish code for Monte Carlo, leave full run at home.

**1. Monte Carlo** (`montecarlo.py`)
- Pass 1: 2,000 scenarios for every winner. Keep the 10 best models of each winning sub-cluster.
- Pass 2: 100,000 new scenarios for these models. This gives the final MDD95.
- Add Buy & Hold on the same scenarios, to compare.
- Add time in the market and round trips of each model (`activity.py`).

**2. Final models** (`final_models.py`)
- Rank by MDD95, lowest first. Pick at most 5 models per round, one per sub-cluster, with equal weights.
- MDD95 of the 5 models: SMA 55-58%, RSI 78-85%, Buy & Hold 87%.

**3. Time check** (`rolling_time_check.py`)
- Question: is MDD95 low only because the model is rarely in the market?
- SMA: correlation -0.31. Final models are in the market 50% of the time, the same as all winners. So no.
- RSI: correlation +0.43. Final models are in the market 64% of the time, all winners 81%. So partly yes.

**4. Live** (`live.py`, `trials.py`)
- Trade the final models on each live chunk. Stay in cash if a round has no winner.
- Log every run: settings, net Sharpe and daily returns.
- Plot live equity and drawdown against Buy & Hold.
- The code is finished, but the live run is not done yet.

**5. Clean up**
- Remove the sweep, clustering, IS and OOS stages. They stay in Phase 1.

**Next: Machine Learning** (after the full Monte Carlo run)

Question: can indicators forecast the return of the next 24 hours, after costs?
- Prepare the data: 13 features, the 24h return label, and time splits without lookahead.
- Exercise 1: OLS, Ridge and LASSO.
- Exercise 2: Random Forest, and check overfitting.
- Exercise 3: compare all models, and correct the best Sharpe for the number of trials.
- Final test on 2023-2024, only once. Then write the report.

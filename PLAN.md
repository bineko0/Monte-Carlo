# Phase 2 Plan: Statistics and Machine Learning for Trading

Goal: finish the 3 required exercises in 5 working days, with results I can defend. A model that loses money but is tested correctly is a good result. A high Sharpe that I can't defend is not.

| Day | Date | Work | Finished at the end of the day |
|---|---|---|---|
| 1 | Mon 28 Dec | Setup, statistics basics | Phase 1 code runs here, `00_statistics.ipynb` |
| 2 | Tue 29 Dec | Features, label, time splits, trial log | Tested pipeline, no model yet |
| 3 | Wed 30 Dec | **Exercise 1**: OLS and LASSO | `01_regression_alpha.ipynb` |
| 4 | Thu 31 Dec | **Exercise 2**: Random Forest | `02_random_forest.ipynb` |
| 5 | Sat 2 Jan | **Exercise 3**: comparison, deflated Sharpe, final test | `reports/REPORT.md` |

Fri 1 Jan is counted as a holiday. If I work that day, Sat 2 Jan becomes the buffer.

## 1. Decisions, fixed before the first model

| Decision | Value | Why |
|---|---|---|
| Asset | BTCUSDT spot, `15m` bars, from Phase 1 | Data, costs and engine already exist, and `15m` gives the most rows for ML |
| Development data | 2018-08-01 to 2022-12-31 (154,944 bars). Jan-Jul 2018 is warm-up | Phase 1's train period. Every choice is made here |
| **Final test data** | **2023-01-01 to 2024-12-31 (70,176 bars), used once, on Day 5** | Phase 1's test period, so both phases can be compared directly |
| Label | Return over the next 24 hours: `Open[t+97] / Open[t+1] - 1` | The signal at the close of bar t is filled at the open of t+1, as in the Phase 1 engine. The average 24-hour move is 2.5%; a 15-minute move is only 0.24%, less than one round trip of costs |
| Horizon | h = 96 bars (24 hours) | Labels of neighbouring bars overlap, so purging is really needed. 154,944 bars are only about 1,614 independent days |
| Position | Long or flat (1 or 0) | The Phase 1 engine's trade list only works for 0 and 1, and results stay comparable |
| Costs | 15 bps per side, so 30 bps per round trip | Same as Phase 1 |
| ML model | Random Forest. XGBoost only if there is time | Fewer settings to tune means fewer trials, and one ML model is enough for the deliverable |
| Features | 13, fixed before any model: 9 indicators from my mentor's list + 4 from returns (section 2) | One indicator per idea. Changing the set after seeing results means new trials |
| Indicator settings | Textbook values, listed in section 2 | Phase 1's best settings were chosen on this same data, so using them would leak |

**Position rules** (both are tested, both count as trials)
- **P1**: long when the forecast is > 0, otherwise flat.
- **P2**: buy when the forecast is > 0.30% (one round trip of costs), sell when it is < 0.

The signal is updated every 15 minutes, so it can flip many times a day. P1 may lose a lot to costs, which is why P2 has a gap between buying and selling. Always report the number of round trips.

**Trial budget: 21 candidates**

| Family | Variants | Trials |
|---|---|---|
| Regression | OLS, Ridge, LASSO × expanding or rolling training window × P1 or P2 | 12 |
| Random Forest | `max_depth` 3 or 6 × `min_samples_leaf` 1,000 or 5,000 (about 10 or 50 days) × P1 or P2, expanding window | 8 |
| Bollinger Bands | Buy below the lower band, sell above the middle band | 1 |

Buy & Hold is the benchmark, not a trial. If I try anything else, it goes in the log and the number goes up.

## 2. Features

My mentor's list has 23 entries, but many measure the same thing. I compared the indicators with each other on the development data (`15m`, rank correlation, no future returns used, so this costs no trials). 11 of them fall into one group with an average correlation above 0.8. OLS can't separate such features, so I take **one per idea**.

| Idea | Feature | Formula (never a raw price level) |
|---|---|---|
| Trend direction | SMA 20/50 | SMA20 / SMA50 - 1 |
| Trend strength | ADX 14 | 0 to 100, no direction |
| Overbought / oversold | RSI 14 | 0 to 100 |
| Change in momentum | MACD 12/26/9 | (MACD - its signal line) / ATR14 |
| Squeeze or expansion | Bollinger width 20/2 | (upper - lower) / middle |
| Depth of recent falls | Ulcer Index 14 | from the 14-bar high, in % |
| Volume behind the move | MFI 14 | 0 to 100 |
| Buying or selling pressure | Chaikin Money Flow 20 | -1 to 1 |
| Volume trend | OBV | change over 96 bars (1 day) / total volume of those bars |
| Past returns | 1, 96 and 2,880 bars | log return (15 minutes, 1 day, 30 days) |
| Rolling volatility | 672 bars (7 days) | std of 15-minute log returns |

The highest correlation between two of these is 0.79 (1-day return and OBV). That is still enough to make single OLS coefficients unstable, which is why Ridge and LASSO are there too.

**Not used, and why**

| Indicator | Reason |
|---|---|
| Stochastic, CCI, Momentum, Keltner, Price Channels, Bollinger position, and price against its SMA, EMA, LWMA, KAMA or VWMA | Same group as RSI (above 0.8; Stochastic and Momentum above 0.7) |
| EMA 20/50, SMMA, Ichimoku cloud, rolling VWAP | Same group as SMA 20/50 (above 0.8; SMMA is in the RSI group) |
| ATR | 0.85 with Bollinger width. Only used to scale MACD |
| Parabolic SAR, ATR trailing stops | Exit rules more than forecasts |
| Ultimate, DPO, Mass, Fisher | One specialized oscillator (Ulcer) is enough |
| Anchored VWAP | The anchor is usually picked by looking back at the chart, which is lookahead |
| Market Breadth, Relative Strength Ratio | Need several coins, and I have one (question 2 in section 6) |

Bollinger Bands also stay as the rule-based strategy of Exercise 3.

## 3. How models are tested

```
2018-08         2020-01                       2022-12 | 2023-01        2024-12
[ first train  ][ 6 test folds of 6 months each      ]|[ final test, once     ]
```

- **Walk-forward** (the main result): train on the past, test on the next 6 months, move forward. The 6 test folds are joined into one curve, 2020-2022 (1,096 days, with both the 2020-21 rise and the 2022 fall). **Expanding** trains on everything before the fold; **rolling** trains on the last year only.
- **Fixed split**: train to 2021-12, test 2022. It stays inside the development data.
- **Purged K-fold** (5 folds): only for measuring overfitting on Day 4.
- **Purge**: drop the h = 96 training bars just before each test fold, because their labels end inside it.
- **Embargo** (K-fold only): after each test fold, drop 96 bars for the overlap plus 1,549 more (1% of the data, about 16 days).
- Scaling and LASSO's `alpha` are fitted on the training part only. The split that chooses `alpha` also needs the 96-bar purge.

## 4. Daily steps

### Day 1: Setup and statistics basics

**Setup**
- [x] `.gitignore`: the current line `.csv` only matches a file with exactly that name. Replace it with `data/`, `.venv/`, `__pycache__/`, `.ipynb_checkpoints/`. Don't use `*.csv`: the trial log must be in Git
- [x] Create `.venv` and `requirements.txt`: Phase 1's list plus `shap` and `ta` (`ta` is only for checking my indicators)
- [x] Copy `data_loader.py`, `costs.py`, `engine.py`, `metrics.py` and their tests from `../Backtest`, plus the cached `15m` file. `pytest` passes
- [x] Add `sortino` to `metrics.py`: mean / downside deviation × √365. Downside deviation is `sqrt(mean(min(r, 0)²))` over **all** days, not the std of the losing days

**`notebooks/00_statistics.ipynb`**
- [x] ADF on the log of **daily** closes, then on daily log returns (on 154,944 bars the test is slow and rejects almost everything). Expected: can't reject a unit root for price, reject it for returns
- [x] Histogram and QQ plot of returns against a normal and a Student-t; skew and kurtosis
- [x] t-test of the mean daily return, with normal errors and with Newey-West errors (7 lags)
- [ ] One short paragraph each on lookahead, survivorship (Bitcoin is itself a survivor) and data snooping

### Day 2: Features, label, splits, trial log

- [ ] `features.py`: the 13 features of section 2, one small function each, all known at the close of bar t. RSI comes from Phase 1's `compute_rsi`
- [ ] 318 development bars have no trades (High = Low, volume 0), so MFI and CMF divide by zero on some of them. Fill with the neutral value: MFI 50, CMF 0. Never fill backwards
- [ ] Check each indicator against the `ta` library, skipping the first 300 bars. They should match, except OBV: `ta` counts a bar with an unchanged close as buying, mine counts it as 0
- [ ] `make_label(prices, h)`. The last h + 1 = 97 rows have no label and are dropped
- [ ] `validation.py`: `walk_forward` (expanding or rolling) and `PurgedKFold`
- [ ] `trials.py`: `log_trial` adds one row to `reports/trials.csv` (id, time, model, settings, window, position rule, net Sharpe, note) and saves the daily net returns to `reports/trial_returns.csv`. Day 5 needs those returns
- [ ] Tests, the most important ones of this phase:
  - **No lookahead**: change every price after bar t, and the features up to t stay the same
  - If I ever add Ichimoku: its Chikou span is the close moved 26 bars back, so it contains the future
  - The label equals a value worked out by hand on 10 bars, with h = 2
  - No training label ends inside a test fold, for both split types
- [ ] Table: ADF p-value of each feature, taken once a day, and a correlation heatmap. Add raw SMA20 and raw OBV to the ADF table to show why price levels are not used

### Day 3: Exercise 1, regression alpha

- [ ] Bollinger Bands first. It needs no model, so it checks the whole path: signal → engine → metrics → trial log
- [ ] OLS on the first training window: coefficients with Newey-West errors (96 lags, because labels overlap). Which features matter?
- [ ] Ridge and LASSO, with `alpha` chosen by a time split inside each training window. Which indicators does LASSO keep in each fold? Do they change?
- [ ] Run the 12 regression trials. Each one is logged automatically
- [ ] Table over different time splits: fixed split, expanding, rolling, and each of the 6 folds. Columns: RMSE, R², net Sharpe
- [ ] `01_regression_alpha.ipynb`: idea, features, method, results, what failed

R² on test data compares the model with "always predict the training mean". Expect about 0, often below. If LASSO drops every feature, or P2 never trades, that is a result, not a bug: the forecast is smaller than the cost.

### Day 4: Exercise 2, Random Forest

- [ ] Run the 8 Random Forest trials with walk-forward, 200 trees, fixed `random_state`, `n_jobs=8`. P1 and P2 use the same forecasts, so only 4 settings are trained
- [ ] Overfitting, part 1: R² on train against R² on test, for each setting
- [ ] Overfitting, part 2: one deep forest (`min_samples_leaf` 5, 100 trees) scored by shuffled K-fold, purged K-fold and walk-forward. Expected: shuffled looks best, because neighbouring bars share most of their label. This is a demo, logged with a note and not a candidate
- [ ] Feature importance: permutation importance on **test** folds, next to the built-in importance. Do the folds agree?
- [ ] SHAP summary plot for one fold, on a random sample of 2,000 bars
- [ ] `02_random_forest.ipynb`: results, interpretation, and the trial log shown as a table

### Day 5: Exercise 3, comparison and final test

**On development data**
- [ ] Forecast against realized return: scatter plot, and average realized return per forecast decile
- [ ] In `00_statistics.ipynb` (moved from Day 1, needed for the deflated Sharpe) Monte Carlo: the best Sharpe of N random strategies over 3 years (as long as the 6 test folds), for N = 1, 10, 30, 100. Expected: about 0, 0.9, 1.2, 1.4, with no skill at all
- [ ] In `00_statistics.ipynb` (moved from Day 1) Bayes: if 1 idea in 20 works, a test finds it 80% of the time, and false alarms are 5%, then a "significant" backtest is real only 46% of the time
- [ ] `overfitting.py`: `deflated_sharpe`. Test it on the example of Bailey and López de Prado (2014): annual Sharpe 2.5 (250 days), T = 1250, skew -3, kurtosis 10, N = 100, variance of annual Sharpes 0.5 → threshold 0.1132, DSR 0.900
- [ ] `overfitting.py`: `pbo`, with 10 time blocks (252 combinations). Test: between 0.45 and 0.60 **on average over 200 random sets** (one set alone can give anything from 0.2 to 0.9), and near 0 when one strategy is clearly better (true Sharpe 3)
- [ ] Report N, the best net Sharpe, its DSR and the PBO
- [ ] Write down the chosen regression and the chosen forest (highest net Sharpe in each family), then **commit**

**Final test, once**
- [ ] Load 2023-2024. Continue the same walk-forward (refit every 6 months, same settings) for the chosen regression, the chosen forest, Bollinger and Buy & Hold
- [ ] Newey-West t-test on daily net returns. 2 years is short: a Sharpe below about 1.4 can't be significant
- [ ] Nothing is changed after this run, whatever it shows

**`reports/REPORT.md`** (2-3 pages)
- [ ] One table, development and final test side by side, with Phase 1's final results next to them: Sharpe, Sortino, max drawdown, return gross and net, round trips
- [ ] Equity and drawdown chart, forecast deciles, feature importance
- [ ] Number of trials, DSR, PBO, limitations, conclusion
- [ ] Fresh clone works from the README, `pytest` passes, pull request to `main`

**Two mistakes to avoid in the deflated Sharpe:** use the **daily** Sharpe, not the annual one, and normal kurtosis = 3 (`scipy.stats.kurtosis` gives 0 by default, so pass `fisher=False`).

## 5. Rules

1. Every run is logged, also the bad ones.
2. On Days 1-4, cut the data at 2022-12-31 right after loading. 2023-2024 is not plotted or scored before Day 5.
3. If test R² is above 2% or net Sharpe above 3, look for lookahead before celebrating.
4. **If I fall behind**, cut in this order: SHAP, Ridge, the rolling window, PBO. Never cut costs, purging, the trial log, the deflated Sharpe or the final test.

**Structure**

```
src/          data_loader, costs, engine, metrics (Phase 1)
              features, validation, models, strategies, trials, overfitting (new)
tests/        one file per module
notebooks/    00_statistics, 01_regression_alpha, 02_random_forest
reports/      REPORT.md, trials.csv, trial_returns.csv, figures/
```

| Deliverable | File |
|---|---|
| Regression-based Alpha Model | `notebooks/01_regression_alpha.ipynb` |
| ML Model Notebook, with trial log | `notebooks/02_random_forest.ipynb`, `reports/trials.csv` |
| Performance Report | `reports/REPORT.md` |

## 6. Questions for my mentor

1. Phase 1 Steps 13, 26 and 27 are still open. Finish them first, or after Phase 2?
=> Start now with Phase 2
2. Is one asset (BTCUSDT) enough, or do you expect several coins? Market Breadth and Relative Strength Ratio from your list need several
3. Is long or flat fine, or should the models also go short?
=> Star with long/flat first. If have time, built also short. 
4. Phase 1 already tested 213,100 RSI and SMA models on this data. Is it enough to deflate by Phase 2's 21 trials and name Phase 1 as a limitation?
5. I use 9 indicators from your list, one per idea, because many of the others are nearly the same. Is any indicator missing that you want to see?
No, it is fine with 9 indicators.

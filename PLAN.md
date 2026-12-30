# Phase 2 Plan: Statistics and Machine Learning for Trading

Goal: finish the Monte Carlo exercise and the 3 ML exercises, with results I can defend. A model that loses money but is tested correctly is a good result. A high Sharpe that I can't defend is not.

**Now: the Monte Carlo exercise (Part 1, Steps 0-6).** The ML exercises (Part 2, Steps 7-12) are paused until it is finished.

I work through the steps in order, one at a time, without fixed dates.

| Step | Work | Finished when |
|---|---|---|
| Done | Setup and statistics basics | `00_statistics.ipynb` (one item left, section 3) |
| | **Part 1: Monte Carlo exercise** (now) | |
| 0 | Reuse Phase 1's code and its IS and OOS tables | The copy gives Phase 1's 231 winners again |
| 1 | New win rule on OOS | 236 winners |
| 2 | Distribution of trade returns | One table and one chart per strategy |
| 3 | Price scenarios | Tests pass, and a known formula comes out |
| 4 | Worst-case drawdown of every winner | The reference round matches |
| 5 | Ranking and final models | `final_<walk>.csv` committed |
| 6 | Live run | Equity curves, `03_monte_carlo.ipynb` |
| | **Part 2: ML exercises** (paused) | |
| 7 | Features, label, time splits | Tested pipeline, no model yet |
| 8 | **Exercise 1**: OLS and LASSO | `01_regression_alpha.ipynb` |
| 9 | **Exercise 2**: Random Forest | `02_random_forest.ipynb` |
| 10 | **Exercise 3**: comparison, deflated Sharpe | Chosen models committed |
| 11 | Final test on 2023-2024, once | Results saved, nothing changed after |
| 12 | Report | `reports/REPORT.md` |

# Part 1: Monte Carlo exercise

## 1. Decisions, fixed before the first run

**The question:** how much can each winning model lose in the 5% worst scenarios? The models that lose the least go live.

```
Phase 1, reused                       new in Phase 2
IS ─> OOS ─> winning sub-clusters ─> trade returns ─> price scenarios ─> worst-case drawdown ─> ranking ─> live
```

Rules marked * are defaults that still need my mentor's OK (section 5).

| Decision | Value | Why |
|---|---|---|
| Starting point | Phase 1's rolling update: SMA and RSI on `15m`, `30m`, `1h` = 6 walk-forwards, chunks of 10,000 bars | The full run is saved in `../Backtest/reports/rolling`, so nothing slow is rerun |
| Rounds | All of them: 20 on `15m`, 9 on `30m`, 3 on `1h`. Live from 2019-04-19, 2019-11-14 and 2021-07-31, each to 2024-12-31 | A rolling update needs no train/test split: in every round, the live chunk is new to the models |
| Costs | 15 bps per side, so 30 bps per round trip | Same as Phase 1 |
| Winner on OOS | The sub-cluster's median Sharpe drops by less than 50%. Nothing else | My new rule. Step 1 shows what it changes |
| Scenario length * | 10,000 bars, one live chunk | A longer path has a deeper drawdown, so a scenario must be as long as the live chunk |
| Source of the scenarios * | The 10,000 real bars of the round's OOS chunk only. IS is not used | The models were clustered and chosen by their IS result, as in Step 2. OOS is also the newest data before live. The price: less variety, because a scenario is as long as its source, and one unusual OOS chunk shapes all scenarios of its round |
| Price model * | Random blocks of real bars, 500 bars long on average (stationary bootstrap) | SMA lives on trends, and blocks keep them. With normal returns or single shuffled bars, the SMA ranking only counts trades: rank correlation +0.73 to +0.96 on the 3 rounds tested. Step 4 checks it |
| Drift * | The average log return is removed | My t-test can't tell the average return from 0 (t = 1.30). On `1h` round 1, prices rose 336% in the OOS chunk; keeping that would assume it goes on |
| Start of a scenario * | The last 500 bars of the OOS chunk as warm-up. Each RSI model starts with its real last signal | The same situation as live: indicators are ready, and a model can already be long |
| Risk number | **MDD95**: in 95 of 100 scenarios the max drawdown is smaller than this. Net of costs, measured on every bar | It answers the question above. The average of the 5% worst scenarios is reported next to it |
| Number of scenarios * | 2,000 for every winner, then **100,000** for the 10 best models of each winning sub-cluster | 100,000 for all 139,605 winners would take 19 to 78 hours on this laptop. In a test on one round, 2,000 never put a true top-5 model below rank 7 |
| Same scenarios | All models of one timeframe and round get the same scenarios | A difference then comes from the models, not from luck |
| Final models * | Go down the MDD95 ranking, take at most one model per sub-cluster, stop at 5. Equal money each | The plain top 5 comes from only 1 to 3 sub-clusters: near copies such as SMA 21/163, 22/162, 22/160 |
| No winner in a round | Cash | As in Phase 1 |

**Trials:** 6, one per walk-forward. All 6 are reported and none is picked, so they don't count in the deflated Sharpe of Step 10. If I ever pick the best one, they do.

## 2. How models are tested: rounds of 3 chunks

```
chunk:        1        2        3        4
round 1:   [  IS  ][  OOS ][ LIVE ]
round 2:            [  IS  ][  OOS ][ LIVE ]
```

IS and OOS choose the winners. Only OOS is the source of the scenarios. The live chunk is only traded. The live chunks joined together are the result.

## 3. Steps

### Done: Setup and statistics basics

- [x] `.gitignore`, `.venv`, `requirements.txt`. `data_loader.py`, `costs.py`, `engine.py`, `metrics.py` and their tests copied from Phase 1. `pytest` passes
- [x] `sortino` in `metrics.py`
- [x] `00_statistics.ipynb`: ADF test, histogram and QQ plot with skew and kurtosis, t-test with normal and Newey-West errors. Results in `LOG.md`
- [ ] One short paragraph each on lookahead, survivorship (Bitcoin is itself a survivor) and data snooping

### Step 0: Reuse Phase 1

**Code**, from `../Backtest`, branch `Finish-Rolling-Update`:
- [x] Copy with their tests: `config`, `strategies`, `rolling`, `out_of_sample`, `portfolio`, `live`, `compare`, `save`, `plotting/` (`style`, `equity`, `live`), `stages/` (`rolling_live`, `rolling_live_plot`), `main.py`. Not `pairs.py` and `rolling_pairs.py`: Steps 3-5 replace them. Remove the stages that aren't copied from `main.py`
- [x] Take `setting.yaml` from `../Backtest` (`chunk_size` 10000, `min_round_trips` 4 on `1h`). The saved tables were made with these values

**Data**
- [x] Copy the `30m` and `1h` price files into `data/`
- [x] From `../Backtest/reports/rolling/`, copy `oos_clusters_*` and `members/oos_*` into `reports/rolling/`. Add `reports/rolling/members/` to `.gitignore`. The sweep tables (307 MB) and the IS tables stay in Backtest: only a rerun of IS or OOS needs them

**Only the rolling update**
- [x] `setting.yaml` keeps only what the rolling stages read: `data`, `plot`, `costs`, `sweep`, `rolling`. The train/test split and the fixed SMA and RSI of Phase 1's single backtest are gone
- [x] `shap` and `ta` removed from `requirements.txt`, because only the ML exercises need them. `scikit-learn` stays: the ML exercises need it

**Cleanup**
- [x] The sweep, IS and OOS stages are not rerun here, so they are removed with their code: `sweep`, `clustering`, `in_sample`, `rolling_sweep`, `rolling_is`, `rolling_oos`. They stay in `../Backtest`. `run_parallel` is now in `trade_stats.py`

**Finish**
- [x] `numba` in `requirements.txt` (it compiles the scenario loop), and installed
- [x] In `CLAUDE.md`, the rule about 2023-2024 is for the ML exercises only
- [x] Check: `pytest` passes, and the copied code gives the column "Won, old rule" of Step 1 from the saved models

### Step 1: New win rule on OOS

`drop = (median IS - median OOS) / |median IS|`. A sub-cluster wins if `drop < 0.5`. The old condition "median OOS > 0" is gone.

**This changes almost nothing, and I should know why.** If the median IS is above 0, losing less than half already keeps OOS above 0: IS 1.0 needs OOS above 0.5. So the old condition only mattered when the median IS was 0 or below. The only new winners are sub-clusters that lost money on IS **and** on OOS.

| Walk-forward | Sub-clusters | Won, old rule | Won, new rule | Models in the winners | Rounds with a winner |
|---|---|---|---|---|---|
| `sma_15m` | 216 | 46 | 46 | 16,888 | 5 of 20 |
| `rsi_15m` | 152 | 51 | 54 | 45,894 | 11 of 20 |
| `sma_30m` | 141 | 69 | 69 | 34,123 | 6 of 9 |
| `rsi_30m` | 73 | 36 | 38 | 30,722 | 5 of 9 |
| `sma_1h` | 39 | 23 | 23 | 8,821 | 1 of 3 |
| `rsi_1h` | 21 | 6 | 6 | 3,157 | 1 of 3 |
| **Total** | 642 | 231 | 236 | 139,605 | 29 of 64 |

On `1h`, only round 1 has a winner, so rounds 2 and 3 stay in cash.

The 5 new winners (see question 6 in section 5):

| Sub-cluster | Median Sharpe on IS | Median Sharpe on OOS | Models |
|---|---|---|---|
| `rsi_15m` round 5 | -0.65 | -0.77 | 397 |
| `rsi_15m` round 18 | -1.26 | -0.78 | 809 |
| `rsi_15m` round 19 | -2.00 | -2.10 | 873 |
| `rsi_30m` round 2 | -0.46 | -0.57 | 709 |
| `rsi_30m` round 9 | -0.50 | -0.18 | 842 |

- [x] `judge_subclusters` in `out_of_sample.py`: `won = drop < max_drop`. Its test changes: IS -0.4 and OOS -0.1 now wins
- [x] Recompute `won` from the saved `drop` column. No k-means is rerun. The counts match the table

### Step 2: Distribution of trade returns

Run every winner on its OOS chunk only, list its trades, and describe their net returns. Nothing is filtered here. This step shows what kind of risk each strategy takes.

Why not IS: the models were clustered and chosen by their IS result, so their IS trades look better than they should. OOS is cleaner but not clean, because it chose the winning sub-clusters. The price is fewer trades, so few RSI models reach 30.

- [x] `trade_stats.py`: `trade_returns(strategy, prices, start, end, cost_rate)` uses `run_on_chunk` and `extract_trades`. `describe(returns)` gives the number of trades, mean, std, skew, kurtosis (normal = 3, so `fisher=False`), win rate, worst and best trade
- [x] Test `describe` by hand: trades of -1%, -1%, -1%, +7% → mean 1%, win rate 25%, skew 1.15, kurtosis 2.33
- [x] Skew and kurtosis only for models with at least 30 trades. With fewer, one single trade decides them
- [x] Stage `rolling_trades`, on many cores with `run_parallel`. Time one round first
- [ ] Chart: histogram of the trade returns of one SMA winner and one RSI winner, each with a normal curve

Expected on OOS (medians over the winners; the last 4 columns only for models with at least 30 trades). Computed on 1,000 random winners per walk-forward, and on all 3,157 for `rsi_1h`, so the full run can differ a little:

| Walk-forward | Trades per model | Models with ≥ 30 trades | Skew | Kurtosis | Win rate | Worst trade |
|---|---|---|---|---|---|---|
| `sma_15m` | 46 | 97% | +1.9 | 7.1 | 36% | -5% |
| `sma_30m` | 44 | 90% | +2.2 | 8.3 | 34% | -6% |
| `sma_1h` | 54 | 100% | +2.1 | 7.9 | 35% | -10.5% |
| `rsi_15m` | 14 | 25% | -1.3 | 5.8 | 66% | -10% |
| `rsi_30m` | 14 | 26% | -1.4 | 6.8 | 65% | -11% |
| `rsi_1h` | 9 | 2% | -0.6 | 4.9 | 77% | -31% |

- **SMA**, positive skew: many small losses, a few big wins.
- **RSI**, negative skew: many small wins, a few big losses. It has no stop-loss, so one trade can lose almost a third.
- The RSI shape comes from the minority of models that trade often. On `rsi_1h` that is only 65 of 3,157 models, all from one round, so its last 4 columns are weak evidence.
- About 9 to 14 RSI trades say little about the worst case. That is why Step 3 makes new scenarios.

### Step 3: Price scenarios (`scenarios.py`)

One scenario = 10,000 bars glued together from random blocks of the round's OOS bars. Start at a random real bar and copy the bars that follow it. After each bar, jump to a new random bar with probability 1/500.

| Function | Input → output |
|---|---|
| `bar_returns(prices, start, end)` | → `gap` = Open / previous Close, `bar` = Close / Open. The engine needs both |
| `remove_drift(gap, bar)` | → `bar` × exp(-average log return) |
| `block_index(rng, n_history, n_bars, n_scenarios, mean_block)` | → one row per scenario: which real bar stands at each place |

- [x] Test `block_index` on 5 real bars (0 to 4), with jumps at places 0 and 3 to bars 3 and 1 → 3, 4, 0, 1, 2 (after the last bar comes the first)
- [x] Test the price: from 100, with `bar` 1.10, 0.90, 1.05 and no gaps → 110, 99, 103.95
- [x] Test: after `remove_drift`, the average log return is 0
- [x] Test: the same seed gives the same scenarios. Use `default_rng([seed, round, batch])`
- [x] **Known answer:** simulate normal returns with no drift, std σ = 0.5% per bar, T = 10,000 bars. The average drawdown of the log price must be about 1.24 × σ√T. Theory gives √(π/2) = 1.2533 for a price that moves continuously; bars miss the exact top and bottom
- [x] Chart: 20 scenarios next to the real path of the same OOS chunk

### Step 4: Worst-case drawdown of every winner (`path.py`, `montecarlo.py`)

A normal Python loop is far too slow here, so these functions are compiled with `numba`.

| Function | Input → output |
|---|---|
| `sma_signal`, `rsi_signal` | The same signals as `strategies.py`, on one scenario |
| `path_drawdown(signal, gap, bar, cost_rate)` | The Phase 1 engine on one scenario → max drawdown of the net equity, exit cost included |
| `simulate(models, start_signals, warm_up, gap, bar, index, cost_rate)` | → one drawdown per scenario and model |
| `tail(drawdowns, level=0.95)` | → MDD95, and the average of the worst 5% |

**Tests**
- [x] **The most important one:** on the real OOS chunk, `path_drawdown` equals `drawdown(equity_net).min()` of Phase 1's `run_on_chunk`, up to 1e-9, for 60 random winners per walk-forward. One known exception: when the two averages are equal, rounding decides the signal (SMA 6/80 on `15m`, 2019-01-23 12:45)
- [x] Equity 1, 1.1, 0.88, 1.0 → max drawdown 0.88 / 1.1 - 1 = -20%
- [x] `tail` of 1, 2, ..., 100 → 95.05 and 98
- [x] No lookahead: changing any price after the OOS chunk changes nothing

**Run** (stage `rolling_montecarlo`, saves `mc_<walk>.csv`)
- [x] Time one round first. Expected: 5 to 20 µs per model and scenario on 12 threads, so 20 to 95 minutes per pass for all rounds
- [x] Pass 1: 2,000 scenarios for every winner → the 10 best of each winning sub-cluster
- [x] Pass 2: 100,000 new scenarios for these → the final MDD95. Work in batches of 500 scenarios: 100,000 at once don't fit in memory
- [x] Save time in the market and round trips next to each MDD95, and Buy & Hold's MDD95 on the same scenarios
- [x] Precision: the largest error should fall from about 1 to 1.5 points with 2,000 scenarios to about 0.2 points with 100,000 (it shrinks with √N)
- [x] Check the price model on `sma_30m` round 3 (150 random winners, 400 scenarios): rank correlation between MDD95 and the number of trades. Expected: about +0.93 with normal returns, +0.95 with single shuffled bars, +0.8 with blocks. So on this round blocks help only a little. On `sma_30m` round 4 and `sma_1h` round 1 they help more: about +0.5 and +0.2

**Reference round: SMA on `30m`, round 4** (992 winners in 4 sub-clusters, scenarios from its OOS chunk, 2021-01-03 to 2021-07-30). The best model of each sub-cluster, with 100,000 scenarios:

| Model | Median drawdown | **MDD95** | Average of the worst 5% |
|---|---|---|---|
| 13/157 | 29% | **47.1%** | 52.0% |
| 21/163 | 30% | **47.7%** | 52.6% |
| 10/173 | 31% | **49.8%** | 54.9% |
| 10/158 | 32% | **50.9%** | 56.0% |
| Buy & Hold | 54% | **78.2%** | 82.3% |

Read it like this: in 95 of 100 scenarios, SMA 13/157 falls less than 47.1% from its peak. My numbers should be within 0.5 points of these; the seed is different, so they won't be identical.

### Step 5: Ranking and final models (`final_models.py`)

- [x] `pick_final(ranked, n_final)`: go down the ranking, lowest MDD95 first. Skip a model if its sub-cluster already has one. Stop at 5. Weight = 1 / number of final models
- [x] Test: ranking A1 40%, A2 41%, B1 43%, A3 44%, C1 47% (the letter is the sub-cluster) with `n_final` 2 → A1 and B1
- [x] Stage `rolling_final` saves `final_<walk>.csv`: parameters, sub-cluster, MDD95, average of the worst 5%, time in the market, round trips, weight
- [x] **Check what the ranking rewards.** A model that is rarely in the market has a small drawdown without being good. Rank correlation between MDD95 and time in the market, expected: on average about 0 for SMA (every model is in the market about half the time) and about +0.7 for RSI. In a quick test on all 29 rounds with a winner (20 models per sub-cluster, 204 scenarios), the chosen RSI models were in the market 39% of the time against 61% for all RSI winners, and only 6% in one round. See question 7 in section 5
- [x] **Commit** `mc_*` and `final_*` before Step 6. The commit time proves that the choice came first

### Step 6: Live run

- [x] `trials.py`: `log_trial` adds one row to `reports/trials.csv` (id, time, model, settings, window, position rule, net Sharpe, note) and saves the daily net returns to `reports/trial_returns.csv`. Step 10 needs those returns
- [x] Stage `rolling_live` reads `final_` instead of `portfolio_`. The rest of Phase 1's code stays: `live_round`, `join_live`, `compare_rows`
- [ ] **Run once.** Log 6 trials
- [ ] Charts: live equity and drawdown of each walk-forward against Buy & Hold
- [ ] Fill in the table (net of costs, daily drawdown, same dates for all three):

| Walk-forward | Live from | Phase 1 pairs: Sharpe, return, max DD | Buy & Hold: Sharpe, return, max DD | **Monte Carlo**: Sharpe, return, max DD |
|---|---|---|---|---|
| `sma_15m` | 2019-04-19 | -0.52, -55%, -61% | 1.10, +1,672%, -77% | |
| `rsi_15m` | 2019-04-19 | 0.57, +103%, -46% | 1.10, +1,672%, -77% | |
| `sma_30m` | 2019-11-14 | 0.94, +312%, -48% | 1.04, +962%, -77% | |
| `rsi_30m` | 2019-11-14 | 0.74, +150%, -48% | 1.04, +962%, -77% | |
| `sma_1h` | 2021-07-31 | -0.87, -53%, -60% | 0.70, +123%, -77% | |
| `rsi_1h` | 2021-07-31 | -0.53, -56%, -67% | 0.70, +123%, -77% | |

All live results end on 2024-12-31.

- [ ] **Were the scenarios realistic?** After the live run: count how often a final model's live drawdown (on every bar) is worse than its MDD95. About 5% is right. Models of one round share one market, so only the best model of each round counts: at most 29 independent cases. **Limit, fixed before the live run: 5 or more failing rounds of 29 means the scenarios are too mild** (1.4% chance if 5% is true)
- **Skipped: does the ranking work?** The rank correlation between MDD95 and the real live drawdown, over all winners of a round, is not computed. Name it as a limitation in the notebook and the report
- [ ] `03_monte_carlo.ipynb`: idea, method, trade distributions, scenarios, ranking, live result, what failed

---

## 4. Rules

1. Every run is logged, also the bad ones.
2. The Monte Carlo exercise uses the whole period, so no years are left over to check a later change. **All rules marked * must be final before Step 6.**
3. Monte Carlo settings may be compared on OOS only. Once the live chunks have been run, any change of a setting is a new trial.
4. ML exercises only: nothing from 2023-2024 is loaded into a plot, a test or a score before Step 11. Prices are cut at 2022-12-31 right after loading.
5. If test R² is above 2% or net Sharpe above 3, look for lookahead before celebrating.
6. **If something has to go** in the ML exercises, cut in this order: SHAP, Ridge, the rolling window, PBO. Never cut costs, purging, the trial log, the deflated Sharpe or the final test.

**Structure**

```
main.py, setting.yaml     run the rolling stages (Phase 1, Step 0)
src/          data_loader, costs, engine, metrics (Phase 1, already here)
              config, strategies, rolling, out_of_sample,
              portfolio, live, compare, save, plotting/, stages/ (Phase 1, Step 0)
              trade_stats, scenarios, path, montecarlo, final_models, trials (new, Steps 2-6)
              features, validation, models, overfitting (new, Steps 7-10)
tests/        one file per module
notebooks/    00_statistics, 01_regression_alpha, 02_random_forest, 03_monte_carlo
reports/      REPORT.md, trials.csv, trial_returns.csv, figures/, rolling/
```

| Deliverable | File |
|---|---|
| Monte Carlo drawdown study | `notebooks/03_monte_carlo.ipynb`, `reports/rolling/` |
| Regression-based Alpha Model | `notebooks/01_regression_alpha.ipynb` |
| ML Model Notebook, with trial log | `notebooks/02_random_forest.ipynb`, `reports/trials.csv` |
| Performance Report | `reports/REPORT.md` |

## 5. Questions for my mentor

**Answered**

1. Phase 1 Steps 13, 26 and 27 are still open. Finish them first, or after Phase 2?
   → Start now with Phase 2.
2. Is long or flat fine, or should the models also go short?
   → Start with long or flat. If there is time, also build short.
3. I use 9 indicators from your list, one per idea, because many of the others are nearly the same. Is any indicator missing that you want to see?
   → No, it is fine with 9 indicators.

**Open**

4. Is one asset (BTCUSDT) enough, or do you expect several coins? Market Breadth and Relative Strength Ratio from your list need several.
5. Phase 1 already tested 213,100 RSI and SMA models on this data. Is it enough to deflate by Phase 2's 21 trials and name Phase 1 as a limitation?
6. Without "median OOS > 0", the win rule only adds sub-clusters that lost money on IS and on OOS (Step 1). Did you want that, or a different measure of the drop, for example an absolute gap: IS - OOS < 0.5?
7. Ranking by drawdown prefers RSI models that are rarely in the market (Step 5). Should a final model also need a minimum time in the market, or should I rank by return divided by MDD95?
8. Do you agree with my defaults (marked * in section 1)? Mainly: scenarios from the OOS chunk only, blocks of real bars instead of normal returns, no drift, at most 5 final models and one per sub-cluster.

---

# Part 2: ML exercises (paused until Step 6 is finished)

## 6. Decisions

| Decision | Value | Why |
|---|---|---|
| Asset | BTCUSDT spot, `15m` bars, from Phase 1 | Data, costs and engine already exist, and `15m` gives the most rows for ML |
| Development data | 2018-08-01 to 2022-12-31 (154,944 bars). Jan-Jul 2018 is warm-up | Phase 1's train period. Every choice is made here |
| **Final test data** | **2023-01-01 to 2024-12-31 (70,176 bars), used once, in Step 11** | Phase 1's test period, so both phases can be compared directly |
| Label | Return over the next 24 hours: `Open[t+97] / Open[t+1] - 1` | The signal at the close of bar t is filled at the open of t+1, as in the Phase 1 engine. The average 24-hour move is 2.5%; a 15-minute move is only 0.24%, less than one round trip of costs |
| Horizon | h = 96 bars (24 hours) | Labels of neighbouring bars overlap, so purging is really needed. 154,944 bars are only about 1,614 independent days |
| Position | Long or flat (1 or 0) | The Phase 1 engine's trade list only works for 0 and 1, and results stay comparable |
| Costs | 15 bps per side, so 30 bps per round trip | Same as Phase 1, also in the Monte Carlo exercise |
| ML model | Random Forest. XGBoost only if there is time | Fewer settings to tune means fewer trials, and one ML model is enough for the deliverable |
| Features | 13, fixed before any model: 9 indicators from my mentor's list + 4 from returns (section 7) | One indicator per idea. Changing the set after seeing results means new trials |
| Indicator settings | Textbook values, listed in section 7 | Phase 1's best settings were chosen on this same data, so using them would leak |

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

## 7. Features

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
| Market Breadth, Relative Strength Ratio | Need several coins, and I have one (question 4 in section 5) |

Bollinger Bands also stay as the rule-based strategy of Exercise 3.

## 8. How models are tested: walk-forward

```
2018-08         2020-01                       2022-12 | 2023-01        2024-12
[ first train  ][ 6 test folds of 6 months each      ]|[ final test, once     ]
```

- **Walk-forward** (the main result): train on the past, test on the next 6 months, move forward. The 6 test folds are joined into one curve, 2020-2022 (1,096 days, with both the 2020-21 rise and the 2022 fall). **Expanding** trains on everything before the fold; **rolling** trains on the last year only.
- **Fixed split**: train to 2021-12, test 2022. It stays inside the development data.
- **Purged K-fold** (5 folds): only for measuring overfitting in Step 9.
- **Purge**: drop the h = 96 training bars just before each test fold, because their labels end inside it.
- **Embargo** (K-fold only): after each test fold, drop 96 bars for the overlap plus 1,549 more (1% of the data, about 16 days).
- Scaling and LASSO's `alpha` are fitted on the training part only. The split that chooses `alpha` also needs the 96-bar purge.

## 9. Steps

### Step 7: Features, label, time splits

- [ ] Put `ta` (Step 7) and `shap` (Step 9) back into `requirements.txt`
- [ ] `features.py`: the 13 features of section 7, one small function each, all known at the close of bar t. RSI comes from Phase 1's `compute_rsi`
- [ ] 318 development bars have no trades (High = Low, volume 0), so MFI and CMF divide by zero on some of them. Fill with the neutral value: MFI 50, CMF 0. Never fill backwards
- [ ] Check each indicator against the `ta` library, skipping the first 300 bars. They should match, except OBV: `ta` counts a bar with an unchanged close as buying, mine counts it as 0
- [ ] `make_label(prices, h)`. The last h + 1 = 97 rows have no label and are dropped
- [ ] `validation.py`: `walk_forward` (expanding or rolling) and `PurgedKFold`
- [ ] Tests, the most important ones of the ML exercises:
  - **No lookahead**: change every price after bar t, and the features up to t stay the same
  - If I ever add Ichimoku: its Chikou span is the close moved 26 bars back, so it contains the future
  - The label equals a value worked out by hand on 10 bars, with h = 2
  - No training label ends inside a test fold, for both split types
- [ ] Table: ADF p-value of each feature, taken once a day, and a correlation heatmap. Add raw SMA20 and raw OBV to the ADF table to show why price levels are not used

### Step 8: Exercise 1, regression alpha

- [ ] Bollinger Bands first. It needs no model, so it checks the whole path: signal → engine → metrics → trial log
- [ ] OLS on the first training window: coefficients with Newey-West errors (96 lags, because labels overlap). Which features matter?
- [ ] Ridge and LASSO, with `alpha` chosen by a time split inside each training window. Which indicators does LASSO keep in each fold? Do they change?
- [ ] Run the 12 regression trials. Each one is logged automatically
- [ ] Table over different time splits: fixed split, expanding, rolling, and each of the 6 folds. Columns: RMSE, R², net Sharpe
- [ ] `01_regression_alpha.ipynb`: idea, features, method, results, what failed

R² on test data compares the model with "always predict the training mean". Expect about 0, often below. If LASSO drops every feature, or P2 never trades, that is a result, not a bug: the forecast is smaller than the cost.

### Step 9: Exercise 2, Random Forest

- [ ] Run the 8 Random Forest trials with walk-forward, 200 trees, fixed `random_state`, `n_jobs=8`. P1 and P2 use the same forecasts, so only 4 settings are trained
- [ ] Overfitting, part 1: R² on train against R² on test, for each setting
- [ ] Overfitting, part 2: one deep forest (`min_samples_leaf` 5, 100 trees) scored by shuffled K-fold, purged K-fold and walk-forward. Expected: shuffled looks best, because neighbouring bars share most of their label. This is a demo, logged with a note and not a candidate
- [ ] Feature importance: permutation importance on **test** folds, next to the built-in importance. Do the folds agree?
- [ ] SHAP summary plot for one fold, on a random sample of 2,000 bars
- [ ] `02_random_forest.ipynb`: results, interpretation, and the trial log shown as a table

### Step 10: Exercise 3, comparison on development data

- [ ] Forecast against realized return: scatter plot, and average realized return per forecast decile
- [ ] In `00_statistics.ipynb`, luck alone: the best Sharpe of N random strategies over 3 years (as long as the 6 test folds), for N = 1, 10, 30, 100. Expected: about 0, 0.9, 1.2, 1.4, with no skill at all
- [ ] In `00_statistics.ipynb`, Bayes: if 1 idea in 20 works, a test finds it 80% of the time, and false alarms are 5%, then a "significant" backtest is real only 46% of the time
- [ ] `overfitting.py`: `deflated_sharpe`. Test it on the example of Bailey and López de Prado (2014): annual Sharpe 2.5 (250 days), T = 1250, skew -3, kurtosis 10, N = 100, variance of annual Sharpes 0.5 → threshold 0.1132, DSR 0.900
- [ ] `overfitting.py`: `pbo`, with 10 time blocks (252 combinations). Test: between 0.45 and 0.60 **on average over 200 random sets** (one set alone can give anything from 0.2 to 0.9), and near 0 when one strategy is clearly better (true Sharpe 3)
- [ ] Report N, the best net Sharpe, its DSR and the PBO
- [ ] Write down the chosen regression and the chosen forest (highest net Sharpe in each family), then **commit**

**Two mistakes to avoid in the deflated Sharpe:** use the **daily** Sharpe, not the annual one, and normal kurtosis = 3 (`scipy.stats.kurtosis` gives 0 by default, so pass `fisher=False`).

### Step 11: Final test on 2023-2024, once

- [ ] Load 2023-2024. Continue the same walk-forward (refit every 6 months, same settings) for the chosen regression, the chosen forest, Bollinger and Buy & Hold
- [ ] Newey-West t-test on daily net returns. 2 years is short: a Sharpe below about 1.4 can't be significant
- [ ] Nothing is changed after this run, whatever it shows

### Step 12: `reports/REPORT.md` (2-3 pages)

- [ ] One table, development and final test side by side, with Phase 1's final results next to them: Sharpe, Sortino, max drawdown, return gross and net, round trips. ML models and the 6 Monte Carlo walk-forwards (whole live span, and 2023-2024 only)
- [ ] Equity and drawdown chart, forecast deciles, feature importance, MDD95 against the real live drawdown
- [ ] Number of trials, DSR, PBO, limitations, conclusion. One limitation to name: Phase 1 and the Monte Carlo exercise already traded 2023-2024, so these years are not completely new to me
- [ ] Fresh clone works from the README, `pytest` passes, pull request to `main`

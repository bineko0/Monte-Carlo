"""Trade every winner on made-up price paths and measure how deep it falls"""
import numpy as np
from numba import njit, prange

from scenarios import bar_returns, block_index, remove_drift


@njit(cache=True)
def path_drawdown(signal, gap, bar, cost_rate):
    """Phase 1 engine on path: max dd of net equity, exit cost incl."""
    equity, peak, worst = 1.0, 1.0, 0.0
    prev = 0
    last = len(signal) - 1

    for t in range(len(signal)):
        position = signal[t-1] if t>0 else 0

        growth = 1.0
        if prev == 1:
            growth *= gap[t]            # receive gap return
        if position == 1:
            growth *= bar[t]            # receive bar return
        if position != prev:
            growth -= cost_rate         # make buy/sell => cost
        if t == last and position == 1:
            growth -= cost_rate         # auto close at end

        equity *= growth
        peak = max(peak, equity)
        worst = min(worst, equity /peak - 1)
        prev = position

    return worst


@njit(cache=True)
def sma_signal(close, first, fast, slow):
    signal = np.zeros(len(close) - first, dtype=np.int8)
    sum_fast, sum_slow = 0.0, 0.0

    for t in range(len(close)):
        sum_fast += close[t]
        sum_slow += close[t]
        if t >= fast:
            sum_fast -= close[t-fast]
        if t >= slow:
            sum_slow -= close[t-slow]

        ready = (t >= slow - 1)
        if t >= first and ready and sum_fast / fast > sum_slow / slow:
            signal[t - first] = 1                       # t = 2: 11.5 > 11 -> 1

    return signal



@njit(cache=True)
def rsi_signal(close, first, period, buy_below, sell_above, start):     
    signal = np.zeros(len(close) - first, dtype=np.int8)
    alpha = 1/period
    avg_gain, avg_loss = 0.0, 0.0
    state = start                                       # start = 0/1

    for t in range(1, len(close)):
        change = close[t] - close[t-1]
        gain, loss = max(change, 0.0), max(-change, 0.0)
        if t == 1:
            avg_gain, avg_loss = gain, loss 
        else:
            avg_gain = (1 - alpha) * avg_gain + alpha * gain
            avg_loss = (1 - alpha) * avg_loss + alpha * loss

        if t < first:
            continue
        if t >= period and avg_gain + avg_loss > 0:
            rsi = 100 * avg_gain / (avg_gain + avg_loss)
            if rsi < buy_below:
                state = 1
            elif rsi > sell_above:
                state = 0
        signal[t - first] = state                       # in between: keep the last decision

    return signal


@njit(cache=True)
def model_signal(model, close, first, start):
    """Signals of one model"""
    if len(model) == 2:
        return sma_signal(close, first, model[0], model[1])
    return rsi_signal(close, first, model[0], model[1], model[2], start)


@njit(parallel=True, cache=True)
def last_signals(models, close):
    """Last signal for each model in OOS"""
    signals = np.zeros(len(models), dtype=np.int8)
    for m in prange(len(models)):
        signals[m] = model_signal(models[m], close, 0, 0)[-1]                   # last signal for model n-th
    return signals


def prepare_round(models, prices, start, end, n_warm_up):
    prices = prices.loc[:end]
    close = prices["Close"].to_numpy()
    gap, bar = bar_returns(prices, start, end)
    return (last_signals(models, close),                                        # last signals from 2018->OOS
            close[-n_warm_up:],                                                 # last 500 bar OOS = 500 bar just before Live
            gap, 
            remove_drift(gap, bar))                                             # bar without drift


@njit(parallel=True, cache=True)
def simulate(models, start_signals, warm_up, gap, bar, index, cost_rate):       # index = table of 500 scenarios x 10,000 prices
    """Max DD as a loss above 0: one row per scenario, one column per model"""
    n_scenarios, n_bars = index.shape
    first = len(warm_up)                                                        # (500, 10 000)
    drawdowns = np.zeros((n_scenarios, len(models)))

    for s in prange(n_scenarios):                                      
        path_gap, path_bar = gap[index[s]], bar[index[s]]                       # gap[scenario 499], bar[scenario ] 
        close = np.empty(first + n_bars)
        close[:first] = warm_up                                                 # combine warm up into new price
        for t in range(n_bars):                                                 # construct all new prices
            close[first + t] = close[first + t - 1] * path_gap[t] * path_bar[t]

        for m in range(len(models)):                                            # for that scenario, run each model
            signal = model_signal(models[m], close, first, start_signals[m])
            drawdowns[s, m] = -path_drawdown(signal, path_gap, path_bar, cost_rate)

    return drawdowns

    # MaxDD          13/157  21/163  10/173  10/158
    # scenario 0   [[ 0.249   0.248   0.259   0.320 ]
    # scenario 1    [ 0.308   0.336   0.311   0.283 ]
    # scenario 2    [ 0.360   0.356   0.357   0.430 ]
    #             ...
    # scenario 499  [  ...     ...     ...     ...  ]]


def simulate_batches(models, inputs, batches, number, n_bars, montecarlo, cost_rate):                       # input = (start_signals, warm_up, gap, bar)
    """Drawdowns of all batches of one round, stacked: one row per scenario, one column per model"""
    n_history = len(inputs[2])                                                  # length of each scenario = 10,000
    parts = []
    for batch in batches:                                                       # batches = range(4)
        rng = np.random.default_rng([montecarlo["seed"], number, batch])
        index = block_index(rng, n_history, n_bars, montecarlo["batch_size"], montecarlo["mean_block"])     # index = table 500 scenarios x 10,000 prices
        parts.append(simulate(models, *inputs, index, cost_rate))
    return np.concatenate(parts)

    #                 13/157  21/163  10/173  10/158
    # scenario 0     [[ 0.249   0.248   0.259   0.320 ]
    # scenario 1      [ 0.308   0.336   0.311   0.283 ]
    # scenario 2      [ 0.360   0.356   0.357   0.430 ]
    # ...
    # scenario 1999   [ 0.386   0.402   0.443   0.375 ]]


def tail(drawdowns, level = 0.95):
    """For each model: MDD95 and average of worst 5% through all scenarios"""
    drawdowns = np.asanyarray(drawdowns)
    if drawdowns.min() < 0:
        raise ValueError("Drawdowns must be losses above 0, e.g. 0.20 for a fall of 20%")
    n_worst = max(1, round(len(drawdowns) * (1 - level)))                       # 2000 scenarios => return 100 scenarios as 5% worst
    worst = np.sort(drawdowns, axis = 0)[-n_worst:]                             # sort ascending => take last = largest
    return np.quantile(drawdowns, level, axis=0), worst.mean(axis=0)            # boundary for 5% worsts, avg of 5% worsts


def best_per_sub(table, n_best):
    """Best n_best (10) models with lowest MDD95 of each sub-cluster of each round"""
    ranked = table.sort_values("mdd95", kind="stable")
    return ranked.groupby(["round", "parent", "sub"]).head(n_best)

    #     fast  slow  round  parent  sub  mdd95  worst5
    # 0     13   157      4       2    0  0.470   0.512
    # 1     21   163      4       2    1  0.475   0.517
    # 2     10   173      4       2    0  0.502   0.549
    # 3     10   158      4       2    1  0.508   0.554
    # 4     15   150      4       2    0  0.490   0.530
    # 5     30   180      4       2    1  0.530   0.580
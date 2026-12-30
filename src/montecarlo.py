"""Trade every winner on made-up price paths and measure how deep it falls"""
import numpy as np
from numba import njit, prange

from activity import activity
from path import close_after_warm_up, model_signal, path_drawdown
from rolling import make_rounds
from scenarios import bar_returns, batch_index, remove_drift


@njit(parallel=True, cache=True)
def last_signals(models, close):
    """Last signal for each model in real OOS"""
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


def split_batches(montecarlo):
    """Batch numbers of pass 1 and pass 2, never overlap"""
    size = montecarlo["batch_size"]                                             # size = 500
    n_first = montecarlo["n_first"] // size                                     # 2,000 / 500 = 4 batch
    n_final = montecarlo["n_final"] // size                                     # 100,000 / 500 = 200 batch
    return range(n_first), range(n_first, n_first + n_final)                    # range(0,4)    range(4, 204)


@njit(parallel=True, cache=True)
def simulate(models, start_signals, warm_up, gap, bar, index, cost_rate):       # index = table of 500 scenarios x 10,000 prices
    """Max DD as a loss above 0: one row per scenario, one column per model"""
    n_scenarios, n_bars = index.shape
    first = len(warm_up)                                                        # (500, 10 000)
    drawdowns = np.zeros((n_scenarios, len(models)))

    for s in prange(n_scenarios):                                      
        path_gap, path_bar = gap[index[s]], bar[index[s]]                       # gap[scenario 499], bar[scenario 499] 
        close = close_after_warm_up(warm_up, path_gap, path_bar)                # 500 real closes + 10,000 new ones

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
        index = batch_index(montecarlo, number, batch, n_history, n_bars)       # table 500 scenarios x 10,000 bars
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


def measure_round(table, number, prices, chunks, ranges, batches, montecarlo, cost_rate):
    """Add risk, Buy & Hold's MDD95 and trading activity to the models of one round"""
    round_ = make_rounds(len(chunks))[number - 1]                               # {"round": 4, "is": 4, "oos": 5, "live": 6}
    start, end = chunks[round_["oos"] - 1]
    models = table[ranges].to_numpy()                                           # [[13, 157], [21, 163], ...]
    models = np.vstack([models, np.zeros_like(models[:1])])                     # + last row [0, 0] = Buy & Hold
    inputs = prepare_round(models, prices, start, end, montecarlo["warm_up"])
    n_bars = len(inputs[2])                                                     # 10,000

    drawdowns = simulate_batches(models, inputs, batches, number, n_bars, montecarlo, cost_rate)
    median_dd = np.median(drawdowns, axis=0)
    mdd95, worst5 = tail(drawdowns)
    index = batch_index(montecarlo, number, batches[0], n_bars, n_bars)         # 500 scenarios are enough for an average
    invested, trips = activity(models, *inputs, index)

    return table.assign(median_dd=median_dd[:-1], mdd95=mdd95[:-1], worst5=worst5[:-1],         # [:-1] = without Buy & Hold
                        hold_mdd95=mdd95[-1],                                                   # same for the whole round
                        time_invested=invested.mean(axis=0)[:-1],
                        round_trips=trips.mean(axis=0)[:-1])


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

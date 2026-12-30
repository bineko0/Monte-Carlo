"""Work on one price path: its close prices, the signals of a model on it, and its max drawdown"""

import numpy as np
from numba import njit


def close_path(gap, bar, first = 100):
    """Close prices of one path that start at first"""
    return first * np.cumprod(gap * bar, axis=-1)                           # axis=-1: along the bars, each scenario on its own


@njit(cache=True)
def close_after_warm_up(warm_up, gap, bar):
    """Real warm-up close prices first, then close prices of the path"""
    first = len(warm_up)
    close = np.empty(first + len(gap))
    close[:first] = warm_up                                                 # combine warm up into new price
    for t in range(len(gap)):                                               # construct all new close prices
        close[first + t] = close[first + t-1] * gap[t] * bar[t]
    return close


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
    if model[0] == 0:
        return np.ones(len(close) - first, dtype=np.int8)
    if len(model) == 2:
        return sma_signal(close, first, model[0], model[1])
    return rsi_signal(close, first, model[0], model[1], model[2], start)

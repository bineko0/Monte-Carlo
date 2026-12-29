"""Trade every winner on made-up price paths and measure how deep it falls"""
import numpy as np
from numba import njit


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

        ready = t >= slow - 1
        if t >= first and ready and sum_fast / fast > sum_slow / slow:
            signal[t - first] = 1                       # t = 2: 11.5 > 11 -> 1

    return signal



@njit(cache=True)
def rsi_signal(close, first, period, buy_below, sell_above, start):
    signal = np.zeros(len(close) - first, dtype=np.int8)
    alpha = 1/period
    avg_gain, avg_loss = 0.0, 0.0
    state = start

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


def tail(drawdowns, level = 0.95):
    """For each model: MDD95 and average of worst 5% through all scenarios"""
    drawdowns = np.asanyarray(drawdowns)
    if drawdowns.min() < 0:
        raise ValueError("Drawdowns must be losses above 0, e.g. 0.20 for a fall of 20%")
    n_worst = max(1, round(len(drawdowns) * (1 - level)))                       # 2000 scenarios => return 100 scenarios as 5% worst
    worst = np.sort(drawdowns, axis = 0)[-n_worst:]                             # sort ascending => take last = largest
    return np.quantile(drawdowns, level, axis=0), worst.mean(axis=0)            # boundary for 5% worsts, avg of 5% worsts
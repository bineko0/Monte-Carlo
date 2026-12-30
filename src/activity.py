"""Measure how much each model trades on the scenarios"""

import numpy as np
from numba import njit, prange

from path import close_after_warm_up, model_signal


@njit(cache=True)
def count_activity(signal):
    """Holding time + number of round trips"""
    held, entries, prev = 0, 0, 0
    for t in range(1, len(signal)):
        position = signal[t-1]
        held += position
        if position == 1 and prev == 0:
            entries += 1
        prev = position
    return held / len(signal), entries


@njit(parallel=True, cache=True)
def activity(models, start_signals, warm_up, gap, bar, index):
    """Time in market and round trips: one row per scenario, one column per model"""
    shape = (len(index), len(models))
    invested, trips = np.zeros(shape), np.zeros(shape)
    for s in prange(len(index)):
        close = close_after_warm_up(warm_up, gap[index[s]], bar[index[s]])          # gap[scenario 499], bar[scenario 499] 
        for m in range(len(models)):
            signal = model_signal(models[m], close, len(warm_up), start_signals[m])
            invested[s,m], trips[s,m] = count_activity(signal)
    return invested, trips



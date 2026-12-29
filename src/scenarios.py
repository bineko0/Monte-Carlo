"""Simulate made-up price paths (scenarios) from random blocks of real bars"""
import numpy as np


def bar_returns(prices, start, end):
    """Every bar from start to end as two price ratio"""
    gap = prices["Open"] / prices["Close"].shift(1)
    bar = prices["Close"] / prices["Open"]
    return gap.loc[start:end].to_numpy(), bar.loc[start:end].to_numpy()


def remove_drift(gap, bar):
    """Scale every bar by the same factor, so that the average log return becomes 0"""
    drift = np.log(gap * bar).mean()
    return bar * np.exp(-drift)


def close_path(gap, bar, first = 100):
    """Close prices of one path that start at first"""
    return first * np.cumprod(gap * bar, axis=-1)                           # axis=-1: along the bars, each scenario on its own


def follow_blocks(jump, target, n_history):
    """Which real bar stands at each place"""
    place = np.arange(jump.shape[1])                                        # place = [0, 1, 2, 3, 4]
    last_jump = np.maximum.accumulate(np.where(jump, place, 0), axis=1)     # [last jump at 0, 0, 0, last jump at 3, 3]
    first_bar = np.take_along_axis(target, last_jump, axis=1)               # [first bar = 3, 3, 3, 1, 1]
    return (first_bar + place - last_jump) % n_history                      # [3, 4, 0, 1, 2]


def block_index(rng, n_history, n_bars, n_scenarios, mean_block):
    """One row per scenario"""
    shape = (n_scenarios, n_bars)
    jump = rng.random(shape) < 1/mean_block                                 # assign each cell in block value in (0,1) if < 1/500 => jump
    jump[:,0] = True
    target = rng.integers(n_history, size=shape)                            # jump to what cell
    return follow_blocks(jump, target, n_history)
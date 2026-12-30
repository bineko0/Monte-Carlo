"""Stage: pass 1 of Monte Carlo, first MDD95 for every winner"""

import time

import numpy as np
import pandas as pd
from numba import set_num_threads

from costs import CostModel
from data_loader import load_prices
from montecarlo import best_per_sub, prepare_round, simulate_batches, tail
from out_of_sample import keep_winners
from rolling import make_chunks, make_rounds
from save import load_members, load_rolling_rows, save_members
from strategies import STRATEGIES


def first_round(winners, number, prices, chunks, ranges, montecarlo, cost_rate):
    """Add median_dd, mdd95, worst5 to all winners of one round"""
    round_ = make_chunks(len(chunks))[number-1]                                 # {"round": 4, "is": 4, "oos": 5, "live": 6}
    start, end = chunks[round_["oos"]-1]
    models = winners[ranges].to_numpy()                                         # [[13, 157], [21, 163], ...]
    
    inputs = prepare_round(models, prices, start, end, montecarlo["warm_up"])  
    batches = range(montecarlo["n_first"] // montecarlo["batch_size"])          # pass 1: 2000 with batch size 500
    drawdowns = simulate_batches(models, inputs, batches, number, len(inputs[2], montecarlo, cost_rate))
    mdd95, worst5 = tail(drawdowns)
    return winners.assign(median_dd=np.median(drawdowns, axis = 0),
                          mdd95=mdd95,
                          worst5=worst5)


def run(cfg):
    #1: Set up
    rolling, sweep, montecarlo = cfg["rolling"], cfg["sweep"], cfg["montecarlo"]
    names = [name for name in STRATEGIES if name in sweep]
    start, end = rolling["period"]
    cost_rate = CostModel(**cfg["costs"]).rate
    set_num_threads(sweep["n_jobs"])

    #2: For each data_frequency and strategy
    for data_frequency in rolling["data_frequency"]:
        prices = load_prices(**{**cfg["data"], "data_frequency": data_frequency})
        chunks = make_chunks(prices.loc[start:end].index, rolling["chunk_size"])
        for name in names:
            walk = f"{name}_{data_frequency}"
            winners = keep_winners(load_members(f"oos_{walk}"), load_rolling_rows(f"oos_clusters_{walk}"))
            print(f"{walk}: {len(winners)} winners")

            #3: One round: its winner through same scenarios
            tables = []
            for number, group in winners.groupby("round"):
                began = time.perf_counter()
                tables.append(first_round(group, number, prices, chunks, list(sweep[name]), montecarlo, cost_rate))
                print(f"  round {number}: {len(group)} models, {time.perf_counter() - began:.0f}s", flush=True)

            #4: Save every winner, print how many go to pass 2
            table = pd.concat(tables)
            path = save_members(table, f"mc_first_{walk}")
            print(f"  {len(best_per_sub(table, montecarlo['n_best']))} models go to pass 2, saved {path}")


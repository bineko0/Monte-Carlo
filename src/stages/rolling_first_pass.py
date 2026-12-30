"""Stage: pass 1 of Monte Carlo, first MDD95 for every winner"""

import time

import pandas as pd
from numba import set_num_threads

from costs import CostModel
from data_loader import load_prices
from out_of_sample import keep_winners
from montecarlo import best_per_sub, measure_round, split_batches
from rolling import make_chunks
from save import load_members, load_rolling_rows, save_members
from strategies import STRATEGIES


def run(cfg):
    #1: Set up
    rolling, sweep, montecarlo = cfg["rolling"], cfg["sweep"], cfg["montecarlo"]
    names = [name for name in STRATEGIES if name in sweep]
    start, end = rolling["period"]
    cost_rate = CostModel(**cfg["costs"]).rate
    set_num_threads(sweep["n_jobs"])
    batches, _ = split_batches(montecarlo)                          # only care about pass 1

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
                tables.append(measure_round(group, number, prices, chunks, list(sweep[name]), batches, montecarlo, cost_rate))
                print(f"  round {number}: {len(group)} models, {time.perf_counter() - began:.0f}s", flush=True)

            #4: Save every winner, print how many go to pass 2
            table = pd.concat(tables)
            path = save_members(table, f"mc_first_{walk}")
            print(f"  {len(best_per_sub(table, montecarlo['n_best']))} models go to pass 2, saved {path}")


"""Stage: pass 2 of Monte Carlo, final MDD95 of best models from winning sub-cluster"""

import time 

import pandas as pd
from numba import set_num_threads

from costs import CostModel
from data_loader import load_prices
from montecarlo import best_per_sub, measure_round, split_batches
from rolling import make_chunks
from save import load_members, save_rolling_rows
from strategies import STRATEGIES


def run(cfg):
    #1: Set up
    rolling, sweep, montecarlo = cfg["rolling"], cfg["sweep"], cfg["montecarlo"]
    names = [name for name in STRATEGIES if name in sweep]
    start, end = rolling["period"]
    cost_rate = CostModel(**cfg["costs"]).rate
    set_num_threads(sweep["n_jobs"])
    _, batches = split_batches(montecarlo)                      # 4...203: care only pass 2

    #2: For each data_frequency and strategy
    for data_frequency in rolling["data_frequency"]:
        prices = load_prices(**{**cfg["data"], "data_frequency": data_frequency})
        chunks = make_chunks(prices.loc[start:end].index, rolling["chunk_size"])
        for name in names:
            #3: Best 10 of each sub-cluster, keep their pass 1 number to compare
            walk = f"{name}_{data_frequency}"
            best = best_per_sub(load_members(f"mc_first_{walk}"), montecarlo["n_best"])
            best = best.rename(columns={"mdd95": "mdd95_first"})
            print(f"{walk}: {len(best)} models")

            #4: Measure them again, one round at a time
            tables = []
            for number, group in best.groupby("round"):
                began = time.perf_counter()
                tables.append(measure_round(group, number, prices, chunks, list(sweep[name]), batches, montecarlo, cost_rate))
                print(f"  round {number}: {len(group)} models, best MDD95 {tables[-1]['mdd95'].min():.1%}, "
                      f"Buy & Hold {tables[-1]['hold_mdd95'].iloc[0]:.1%}, {time.perf_counter() - began:.0f}s", flush=True)

            #5: Save the ranking of each round, lowest MDD95 first
            table = pd.concat(tables).sort_values(["round", "mdd95"])
            path = save_rolling_rows(table, f"mc_{walk}")
            change = 100 * (table["mdd95"] - table["mdd95_first"])          # in points: 47.0% -> 47.1% = +0.1
            print(f"  pass 2 - pass 1: mean {change.mean():+.2f}, largest {change.abs().max():.2f} points, saved {path}")
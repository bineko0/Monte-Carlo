"""Stage: describe the trades of every winner model on OOS chunk"""

import time
from functools import partial

import pandas as pd

from costs import CostModel
from data_loader import load_prices
from out_of_sample import keep_winners
from rolling import make_chunks
from save import load_members, load_rolling_rows, save_members, save_rolling_rows
from strategies import STRATEGIES
from sweep import run_parallel
from trade_stats import describe_model, oos_items, summarize_trades


def run(cfg):
    #1: Set up
    rolling, sweep = cfg["rolling"], cfg["sweep"]
    names = [name for name in STRATEGIES if name in sweep]          # names = ["sma", "rsi"]
    start, end = rolling["period"]
    cost_rate = CostModel(**cfg["costs"]).rate
    summary = []

    #2: For each data_frequency
    for data_frequency in rolling["data_frequency"]:
        prices = load_prices(**{**cfg["data"], "data_frequency": data_frequency})       # full history
        chunks = make_chunks(prices.loc[start:end].index, rolling["chunk_size"])
        job = partial(describe_model, prices=prices, cost_rate=cost_rate)

        #3: For each sma/rsi, all winners models in its own OOS chunk
        for name in names:
            walk = f"{name}_{data_frequency}"
            winners = keep_winners(load_members(f"oos_{walk}"), load_rolling_rows(f"oos_clusters_{walk}"))
            items = oos_items(winners, STRATEGIES[name], list(sweep[name]), chunks)
            print(f"{walk}: {len(items)} winners on {sweep['n_jobs']} processes...")
            began = time.perf_counter()
            rows = run_parallel(job, items, sweep["n_jobs"])

            #4: Save one row per winner
            table = winners.join(pd.DataFrame(rows))
            path = save_members(table, f"trades_{walk}")
            summary.append({"walk": walk, **summarize_trades(table)})
            print(f"  done in {time.perf_counter() - began:.0f}s, saved {path}")

    #5: The table of step 2
    save_rolling_rows(summary, "trades_summary")
    print(pd.DataFrame(summary).round(3).to_string(index=False))
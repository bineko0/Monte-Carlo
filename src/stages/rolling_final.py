"""Stage: choose the final models of every round from MC ranking"""

import pandas as pd

from final_models import pick_final
from save import load_rolling_rows, save_rolling_rows
from strategies import STRATEGIES

RISK = ["mdd95", "worst5", "time_invested", "round_trips", "weight"]


def run(cfg):
    #1: Set up
    rolling, sweep, max_final = cfg["rolling"], cfg["sweep"], cfg["montecarlo"]["max_final"]
    names = [name for name in STRATEGIES if name in sweep]              # ["sma", "rsi"]

    #2: For each walk-forward
    for data_frequency in rolling["data_frequency"]:
        for name in names:
            walk = f"{name}_{data_frequency}"
            ranked = load_rolling_rows(f"mc_{walk}")                    # pass 2: 10 best models of each subcluster

            #3: Choose inside each round
            final = pd.concat([pick_final(group, max_final) for _, group in ranked.groupby("round")])

            #4: Save only what the live run and the report need
            columns = ["round", *sweep[name], "parent", "sub", *RISK]   # *sweep["sma"] -> "fast", "slow"
            path = save_rolling_rows(final[columns], f"final_{walk}")

            sizes = final.groupby("round").size()
            print(f"{walk}: {len(final)} final models in {len(sizes)} rounds, "
                  f"MDD95 {final['mdd95'].min():.1%} to {final['mdd95'].max():.1%}, saved {path}")
            print(f"  models per round: {sizes.to_dict()}")
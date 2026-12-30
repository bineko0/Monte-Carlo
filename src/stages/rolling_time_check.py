"""Stage: check whether the ranking only rewards models that are rarely in the market"""

import pandas as pd

from final_models import compare_time
from save import load_members, load_rolling_rows, save_rolling_rows
from strategies import STRATEGIES


def run(cfg):
    #1: Set up
    rolling, sweep = cfg["rolling"], cfg["sweep"]
    names = [name for name in STRATEGIES if name in sweep]
    rows = []

    #2: One row per walk-forward and round
    for data_frequency in rolling["data_frequency"]:
        for name in names:
            walk = f"{name}_{data_frequency}"
            winners = load_members(f"mc_first_{walk}")                  # pass 1: every winner, not only the best 10
            final = load_rolling_rows(f"final_{walk}")
            for number, group in winners.groupby("round"):
                row = compare_time(group, final[final["round"] == number])
                rows.append({"strategy": name, "walk": walk, "round": number, **row})

    #3: Every round, then the average round of each strategy
    table = pd.DataFrame(rows)
    print(table.round(2).to_string(index=False))
    print(table.groupby("strategy")[["corr", "time_winners", "time_final"]].mean().round(2))
    print("Saved", save_rolling_rows(table, "time_check"))

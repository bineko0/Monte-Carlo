"""Stage: judge the saved sub-clusters again with the current win rule, without rerunning k-means"""
from out_of_sample import mark_winners
from save import load_rolling_rows, save_rolling_rows
from strategies import STRATEGIES


def run(cfg):
    #1: Set up
    rolling, sweep = cfg["rolling"], cfg["sweep"]
    names = [name for name in STRATEGIES if name in sweep]                  # names = ["sma", "rsi"]

    #2: For each walk-forward
    for data_frequency in rolling["data_frequency"]:
        for name in names:
            walk = f"{name}_{data_frequency}"
            clusters = load_rolling_rows(f"oos_clusters_{walk}")
            n_before = clusters["won"].sum()

            #3: New "won" from the saved "drop"
            clusters = mark_winners(clusters, rolling["max_drop"])
            clusters["k"] = clusters["k"].astype("Int64")                   # keep 4 as 4, not 4.0 (some k are empty)
            save_rolling_rows(clusters, f"oos_clusters_{walk}")

            #4: The row of this walk-forward in PLAN.md, Step 1
            winners = clusters[clusters["won"]]
            print(f"{walk}: {n_before} -> {len(winners)} winners of {len(clusters)} sub-clusters, "
                  f"{winners['size'].sum()} models, {winners['round'].nunique()} rounds with a winner")
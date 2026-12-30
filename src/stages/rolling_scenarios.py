"""Stage: example of chart of 20 scenarios of one round next to the real path"""

import matplotlib.pyplot as plt
import numpy as np

from data_loader import load_prices
from path import close_path
from plotting.scenarios import plot_scenarios
from plotting.style import apply_style
from rolling import make_chunks, make_rounds
from save import REPORTS_DIR, finish_figure
from scenarios import bar_returns, block_index, remove_drift

N_PATHS = 20                                                            # more lines hide each other


def run(cfg):
    #1: The real bars of this round: its OOS chunk only, never IS and never the live chunk
    rolling, montecarlo = cfg["rolling"], cfg["montecarlo"]
    data_frequency, number = montecarlo["example"]                      # "30m", 4
    
    prices = load_prices(**{**cfg["data"], "data_frequency": data_frequency})
    start, end = rolling["period"]
    chunks = make_chunks(prices.loc[start:end].index, rolling["chunk_size"])
    round_ = make_rounds(len(chunks))[number - 1]                       # {"round": 4, "is": 4, "oos": 5, "live": 6}
    oos_start, oos_end = chunks[round_["oos"] - 1]
    gap, bar = bar_returns(prices, oos_start, oos_end)                   # 10,000 bars

    #2: The scenarios, one live chunk long
    rng = np.random.default_rng([montecarlo["seed"], number, 0])        # batch 0
    index = block_index(rng, len(gap), rolling["chunk_size"], N_PATHS, montecarlo["mean_block"])
    paths = close_path(gap[index], remove_drift(gap, bar)[index])       # shape (20, 10000)

    #3: The real path of the same bars, with its drift
    real = close_path(gap, bar)
    print(f"{data_frequency} round {number}: real bars {oos_start:%Y-%m-%d} to {oos_end:%Y-%m-%d}")
    print(f"  scenarios end between {paths[:, -1].min():.0f} and {paths[:, -1].max():.0f}, "
          f"median {np.median(paths[:, -1]):.0f}; the real OOS chunk ends at {real[-1]:.0f}")

    #4: Draw
    apply_style()
    fig, ax = plt.subplots()
    plot_scenarios(ax, paths, real)
    ax.set_title(f"{data_frequency} round {number}: scenarios made of real blocks, {montecarlo['mean_block']} bars on average")
    finish_figure(fig, cfg, f"scenarios_{data_frequency}_round{number}", REPORTS_DIR/"rolling", dates=False)
    if cfg["plot"]["show"]:
        plt.show()
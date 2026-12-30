"""Stage: trade the final models on live chunk of every round, log the trial, and compare with Buy&Hold"""
from compare import buy_and_hold, compare_rows
from costs import CostModel
from data_loader import load_prices
from live import live_walk
from metrics import daily_returns
from rolling import make_chunks, make_rounds
from save import load_rolling_rows, save_equity, save_rolling_rows
from strategies import STRATEGIES
from trials import log_trial


def run(cfg):
    #1: Set up
    rolling, sweep = cfg["rolling"], cfg["sweep"]
    names = [name for name in STRATEGIES if name in sweep]                  # names = ["sma", "rsi"]
    start, end = rolling["period"]
    cost_rate = CostModel(**cfg["costs"]).rate
    settings = {**cfg["montecarlo"], "chunk_size": rolling["chunk_size"],
                "max_drop": rolling["max_drop"], "cost_rate": cost_rate}
    summary = []

    #2: All final models
    finals = {f"{name}_{data_frequency}": load_rolling_rows(f"final_{name}_{data_frequency}")
              for data_frequency in rolling["data_frequency"] for name in names}

    #3: For each data_frequency
    for data_frequency in rolling["data_frequency"]:
        prices = load_prices(**{**cfg["data"], "data_frequency": data_frequency})       # full history
        chunks = make_chunks(prices.loc[start:end].index, rolling["chunk_size"])
        rounds = make_rounds(len(chunks))

        #4: Buy&Hold from first live bar to last bar
        live_start, live_end = chunks[rounds[0]["live"] - 1][0], chunks[-1][1]
        benchmark = buy_and_hold(prices, live_start, live_end, cost_rate)
        save_equity(benchmark, f"buy_and_hold_{data_frequency}")
        spans = {"live": (live_start, live_end), "compare": rolling["compare"]}

        #5: For each strategy, trade every round and log the trial
        for name in names:
            walk = f"{name}_{data_frequency}"
            live, rows = live_walk(finals[walk], rounds, chunks, prices,
                                   STRATEGIES[name], list(sweep[name]), cost_rate)
            trial_id = log_trial(f"mc_{walk}", settings, "long/flat",
                                 daily_returns(live["equity_net"]), note="Monte Carlo live run")

            #6: Compare, save
            compared = compare_rows(walk, live, benchmark, spans)
            summary += compared
            save_rolling_rows(rows, f"live_{walk}")
            save_equity(live, walk)

            traded = sum(row["n_models"] > 0 for row in rows)
            print(f"trial {trial_id}, {walk}: traded {traded}/{len(rounds)} rounds, "
                  f"live net Sharpe {compared[0]['sharpe_net']:.2f} (Buy & Hold {compared[1]['sharpe_net']:.2f})")

    #7: One summary table for all walk-forwards
    print("Saved", save_rolling_rows(summary, "live_summary"))
    
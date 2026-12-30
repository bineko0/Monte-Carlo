"""List all trades of each model and describe how their net returns are distributed"""

from concurrent.futures import ProcessPoolExecutor

import pandas as pd
from scipy.stats import kurtosis, skew

from engine import extract_trades
from portfolio import run_on_chunk
from rolling import make_rounds

MIN_TRADES = 30                                         # with fewer, one single trade decides skew and kurtosis

def trade_returns(strategy, prices, start, end, cost_rate):
    """Net return of all trades of one model on one chunk"""
    result = run_on_chunk(strategy, prices, start, end, cost_rate)
    return extract_trades(prices.loc[start:end], result)["net_return"]      # [-0.01, -0.01, -0.01, 0.07]


def describe(returns):
    """One row for each model: how many trades, how good they are, and the shape of their distribution"""
    return {                                            # for [-0.01, -0.01, -0.01, 0.07]:
        "n_trades": len(returns),                       # 4
        "mean": returns.mean(),                         # 0.01
        "std": returns.std(),                           # 0.04
        "skew": skew(returns),                          # 1.15
        "kurtosis": kurtosis(returns, fisher=False),    # 2.33 (normal = 3)
        "win_rate": (returns > 0).mean(),               # 0.25
        "worst": returns.min(),                         # -0.01
        "best": returns.max(),                          # 0.07
    }


def oos_items(winners, model_class, params, chunks):
    """One item per winner: (strategy, start, end) of the OOS chunk of its own round"""
    spans = {round_["round"]: chunks[round_["oos"] - 1] for round_ in make_rounds(len(chunks))}
    models = [model_class(**row) for row in winners[params].to_dict("records")]                     # [SMACrossover(13, 170), ...]
    return [(model, *spans[round_]) for model, round_ in zip(models, winners["round"])]

    # (SMACrossover(13,170), a2, b2)    # round 1
    # (SMACrossover(20, 90), a2, b2)    # round 1, cùng ngày
    # (SMACrossover(13,170), a4, b4)    # round 3


def describe_model(item, prices, cost_rate):
    """One job for run_parallel: item = (strategy, start, end) of the OOS chunk -> one row of describe"""
    strategy, start, end = item
    return describe(trade_returns(strategy, prices.loc[:end], start, end, cost_rate))


def run_parallel(job, models, n_jobs):                              # 18 graders for 14 751 papers
    """job(model) for every model, on n_jobs processes; results in the same order as models

    Two Windows rules:
    - Windows starts each process as a fresh Python that imports main.py again, so the pool
      must only start from code under `if __name__ == "__main__":`
    - job must be a function defined at the top of a module (like describe_model, or a partial of it).
      A lambda or a function defined inside another function can't be sent to another process"""
    
    if n_jobs == 1:                                                 # 1 grader => run 1 core
        return [job(model) for model in models]                     
    chunksize = max(1, len(models) // (n_jobs*4))                   # stack of 204 papers => 72 stacks. once a grade finish, pick new stack
    with ProcessPoolExecutor(max_workers=n_jobs) as pool:           # pool = set of 18 graders
        return list(pool.map(job, models, chunksize=chunksize))     # wait then combine to original list


def summarize_trades(table):
    """One row per walk-forward: medians over its winners"""
    enough = table[table["n_trades"] >= MIN_TRADES]
    return {
        "models": len(table),
        "trades": table["n_trades"].median(),
        "share_enough": len(enough) / len(table),
        **enough[["skew", "kurtosis", "win_rate", "worst"]].median(), 
    }
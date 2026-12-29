"""Check the fast engine on real prices: random winners must fall exactly as deep as in Phase 1"""
from functools import cache

import pytest

from config import load_config
from costs import CostModel
from data_loader import load_prices
from metrics import drawdown
from montecarlo import path_drawdown, rsi_signal, sma_signal
from out_of_sample import keep_winners
from portfolio import run_on_chunk
from rolling import make_chunks
from save import REPORTS_DIR, load_members, load_rolling_rows
from scenarios import bar_returns
from strategies import STRATEGIES, SMACrossover
from trade_stats import oos_items

CFG = load_config()
COST_RATE = CostModel(**CFG["costs"]).rate                      # 0.0015
WARM_UP = 500
N_MODELS = 60
WALKS = [(name, freq) for name in ["sma", "rsi"] for freq in CFG["rolling"]["data_frequency"]]

pytestmark = pytest.mark.skipif(not (REPORTS_DIR/"rolling"/"members").exists(),
                                reason="members/ is not in git: copy it from ../Backtest")


@cache
def read_prices(data_frequency):
    """Read each price file only once for all tests"""
    return load_prices(**{**CFG["data"], "data_frequency": data_frequency})


def random_winners(name, data_frequency, n_models):
    """n random winners of one walk-forward: [(strategy, start, end) of its OOS chunk, ...]"""
    walk, rolling = f"{name}_{data_frequency}", CFG["rolling"]
    start, end = rolling["period"]
    chunks = make_chunks(read_prices(data_frequency).loc[start:end].index, rolling["chunk_size"])
    winners = keep_winners(load_members(f"oos_{walk}"), load_rolling_rows(f"oos_clusters_{walk}"))
    sample = winners.sample(n_models, random_state=0)
    return oos_items(sample, STRATEGIES[name], list(CFG["sweep"][name]), chunks)


def slow_drawdown(model, prices, start, end):
    """Phase 1: signal on the full history, pandas engine, drawdown on every bar"""
    return drawdown(run_on_chunk(model, prices, start, end, COST_RATE)["equity_net"]).min()


def fast_drawdown(model, prices, start, end):
    """Phase 2: signal from 500 warm-up bars and the start signal, compiled engine"""
    first = prices.index.get_loc(start)                         # position of the first bar of the chunk
    close = prices["Close"].iloc[first - WARM_UP:].loc[:end].to_numpy()             # 500 + 10,000 closes
    if isinstance(model, SMACrossover):
        signal = sma_signal(close, WARM_UP, *vars(model).values())
    else:
        before = model.generate_signals(prices.iloc[:first]).iloc[-1]               # its real last signal
        signal = rsi_signal(close, WARM_UP, *vars(model).values(), before)
    gap, bar = bar_returns(prices, start, end)
    return path_drawdown(signal, gap, bar, COST_RATE)


@pytest.mark.parametrize("name, data_frequency", WALKS)
def test_real_winners_fall_as_deep_as_in_phase_1(name, data_frequency):
    prices = read_prices(data_frequency)
    items = random_winners(name, data_frequency, N_MODELS)
    slow = [slow_drawdown(model, prices, start, end) for model, start, end in items]
    fast = [fast_drawdown(model, prices, start, end) for model, start, end in items]
    assert len(items) == N_MODELS and max(slow) < 0             # every model really traded and fell
    assert fast == pytest.approx(slow, abs=1e-9)


@pytest.mark.parametrize("name, data_frequency", WALKS)
def test_prices_after_the_chunk_change_nothing(name, data_frequency):
    prices = read_prices(data_frequency)
    for model, start, end in random_winners(name, data_frequency, 5):
        future = prices.copy()
        future.loc[future.index > end, ["Open", "Close"]] *= 0.1        # a crash right after the chunk
        assert fast_drawdown(model, future, start, end) == fast_drawdown(model, prices, start, end)
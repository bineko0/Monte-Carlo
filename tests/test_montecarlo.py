"""Check the Monte Carlo engine against hand examples and against the Phase 1 engine"""
import numpy as np
import pandas as pd
import pytest

from engine import run_backtest
from metrics import drawdown
from strategies import RSIStrategy, SMACrossover
from test_strategies import make_random_price
from montecarlo import (last_signals, path_drawdown, prepare_round, rsi_signal, simulate,
                        sma_signal, tail, best_per_sub, simulate_batches)
from portfolio import close_out, run_on_chunk
from scenarios import bar_returns, block_index


def test_drawdown_matches_hand_example():
    signal = np.array([1, 1, 1, 1])                             # position [0, 1, 1, 1]
    bar = np.array([1, 1.1, 0.8, 1 / 0.88])                     # equity [1, 1.1, 0.88, 1.0]
    assert path_drawdown(signal, np.ones(4), bar, 0.0) == pytest.approx(0.88 / 1.1 - 1)     # -20%


def test_example_of_the_engine():
    signal = np.array([0, 1, 1, 0, 0])                          # the 5 bars in the comments of engine.py
    gap = np.array([1, 1, 100 / 105, 1, 1.1])
    bar = np.array([1, 1.05, 1.1, 0.9, 100 / 108.9])
    assert path_drawdown(signal, gap, bar, 0.001) == pytest.approx(0.9891 / 1.099 - 1)      # -10%


def test_entry_and_exit_cost_are_part_of_the_drawdown():
    signal, bar = np.array([1, 1, 1]), np.array([1, 1, 0.9])
    assert path_drawdown(signal, np.ones(3), bar, 0.01) == pytest.approx(0.99 * 0.89 - 1)   # -11.89%, peak = start


def test_never_in_the_market_never_falls():
    assert path_drawdown(np.zeros(3, dtype=int), np.ones(3), np.array([1, 0.5, 0.5]), 0.01) == 0


@pytest.mark.parametrize("seed", range(20))
def test_same_drawdown_as_the_phase_1_engine(seed):
    rng, n = np.random.default_rng(seed), 500
    index = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")
    close = 100 * np.exp(rng.normal(0, 0.01, n).cumsum())
    open_ = np.roll(close, 1) * np.exp(rng.normal(0, 0.003, n))             # opens away from the previous close
    prices = pd.DataFrame({"Open": open_, "Close": close}, index=index)
    signal = pd.Series((rng.random(n) < 0.1).cumsum() % 2, index=index)     # flips on about 1 bar in 10

    slow = close_out(run_backtest(prices, signal, 0.0015), 0.0015)["equity_net"]
    gap, bar = bar_returns(prices, index[0], index[-1])
    assert path_drawdown(signal.to_numpy(), gap, bar, 0.0015) == pytest.approx(drawdown(slow).min(), abs=1e-12)


SMA_CLOSE = np.array([10.0, 11.0, 12.0, 11.0, 9.0, 8.0, 10.0, 13.0])    # hand examples of test_strategies.py
RSI_CLOSE = np.array([50.0, 48.0, 49.0, 45.0, 44.0, 47.0, 52.0])        # RSI from bar 3: 9.1, 7.5, 47.6, 74.8


def test_sma_signal_matches_hand_example():
    assert sma_signal(SMA_CLOSE, 0, 2, 3).tolist() == [0, 0, 1, 1, 0, 0, 0, 1]     # bar 6: 9 = 9 is not above
    assert sma_signal(SMA_CLOSE, 3, 2, 3).tolist() == [1, 0, 0, 0, 1]              # 3 warm-up bars: same signals


def test_rsi_signal_matches_hand_example():
    assert rsi_signal(RSI_CLOSE, 0, 3, 30, 70, 0).tolist() == [0, 0, 0, 1, 1, 1, 0]


def test_rsi_signal_keeps_its_start_signal_until_the_first_decision():
    assert rsi_signal(RSI_CLOSE, 5, 3, 30, 70, 1).tolist() == [1, 0]    # RSI 47.6: stay long, 74.8: sell
    assert rsi_signal(RSI_CLOSE, 5, 3, 30, 70, 0).tolist() == [0, 0]    # RSI 47.6: stay out


def test_rsi_signal_makes_no_decision_when_the_price_never_moves():
    assert rsi_signal(np.full(10, 100.0), 0, 3, 30, 70, 1)[1:].tolist() == [1] * 9      # 0 / 0: no RSI


@pytest.mark.parametrize("fast, slow", [(2, 3), (5, 20), (13, 157), (100, 200)])
def test_sma_signal_equals_phase_1(fast, slow):
    prices = make_random_price(3000)
    close = prices["Close"].to_numpy()
    full = SMACrossover(fast, slow).generate_signals(prices).to_numpy()
    assert full.min() == 0 and full.max() == 1                          # has both 0 and 1
    assert (sma_signal(close, 0, fast, slow) == full).all()
    assert (sma_signal(close[500:], 500, fast, slow) == full[1000:]).all()          # only 500 bars of warm-up


@pytest.mark.parametrize("period, buy_below, sell_above", [(2, 10, 90), (14, 30, 70), (30, 40, 60)])
def test_rsi_signal_equals_phase_1(period, buy_below, sell_above):
    prices = make_random_price(3000)
    close = prices["Close"].to_numpy()
    full = RSIStrategy(period, buy_below, sell_above).generate_signals(prices).to_numpy()
    assert full.min() == 0 and full.max() == 1
    assert (rsi_signal(close, 0, period, buy_below, sell_above, 0) == full).all()
    start = full[999]                                                   # the signal just before bar 1000
    assert (rsi_signal(close[500:], 500, period, buy_below, sell_above, start) == full[1000:]).all()


def test_tail_matches_hand_example():
    mdd95, worst = tail(np.arange(1, 101))                              # 1, 2, ..., 100
    assert (mdd95, worst) == (pytest.approx(95.05), pytest.approx(98))


def test_tail_keeps_models_apart():
    one = np.arange(1, 101)
    mdd95, worst = tail(np.column_stack([one, 2 * one[::-1]]))          # 100 scenarios, 2 models; order must not matter
    assert mdd95.tolist() == pytest.approx([95.05, 190.10])
    assert worst.tolist() == pytest.approx([98, 196])


def test_tail_of_a_model_that_rarely_falls():
    drawdowns = np.array([0.0] * 97 + [0.5] * 3)                        # it falls in 3 of 100 scenarios only
    mdd95, worst = tail(drawdowns)
    assert mdd95 == 0                                                   # MDD95 sees no risk at all
    assert worst == pytest.approx(0.3)                                  # (0 + 0 + 0.5 + 0.5 + 0.5) / 5


def test_tail_rejects_negative_drawdowns():
    with pytest.raises(ValueError):
        tail(np.array([-0.1, -0.2]))


def test_tail_gives_the_values_known_from_theory():
    mdd95, worst = tail(np.random.default_rng(0).exponential(1, size=100_000))
    assert mdd95 == pytest.approx(np.log(20), abs=0.05)                 # 3.00
    assert worst == pytest.approx(np.log(20) + 1, abs=0.05)             # 4.00


SMA_MODELS = np.array([[2, 5], [5, 20], [13, 50]])
RSI_MODELS = np.array([[2, 10, 90], [5, 35, 65], [14, 40, 60]])
BOTH = pytest.mark.parametrize("model_class, models", [(SMACrossover, SMA_MODELS), (RSIStrategy, RSI_MODELS)])


def make_open_close(n=1000, seed=0):
    """Random hourly prices whose open differs from the previous close"""
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(rng.normal(0, 0.01, n).cumsum())
    open_ = np.roll(close, 1) * np.exp(rng.normal(0, 0.003, n))
    index = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")
    return pd.DataFrame({"Open": open_, "Close": close}, index=index)


@BOTH
def test_simulate_on_the_real_order_of_bars_gives_phase_1(model_class, models):
    prices = make_open_close()
    start, end = prices.index[400], prices.index[-1]
    before = prices["Close"].to_numpy()[:400]                               # the history before the chunk
    gap, bar = bar_returns(prices, start, end)                              # with drift: the real bars
    index = np.arange(600)[None, :]                                         # one scenario: bar 0, 1, 2, ...
    fast = simulate(models, last_signals(models, before), before[-200:], gap, bar, index, 0.0015)

    results = [run_on_chunk(model_class(*map(int, model)), prices, start, end, 0.0015) for model in models]
    slow = [-drawdown(result["equity_net"]).min() for result in results]
    assert fast.shape == (1, 3) and min(slow) > 0
    assert fast[0].tolist() == pytest.approx(slow, abs=1e-12)


@BOTH
def test_simulate_keeps_scenarios_and_models_apart(model_class, models):
    prices = make_open_close()
    inputs = prepare_round(models, prices, prices.index[400], prices.index[-1], 200)
    index = block_index(np.random.default_rng(0), 600, 600, 8, 50)
    together = simulate(models, *inputs, index, 0.0015)
    assert len(np.unique(together)) > 8                                     # the 24 numbers are not all the same
    for s in range(8):
        for m in range(3):
            alone = simulate(models[[m]], inputs[0][[m]], *inputs[1:], index[[s]], 0.0015)
            assert together[s, m] == alone[0, 0]


@BOTH
def test_last_signals_are_the_ones_of_phase_1(model_class, models):
    prices = make_open_close()
    signals = [model_class(*map(int, model)).generate_signals(prices) for model in models]
    for n in range(100, 1000, 50):                                          # pretend the chunk ends at bar n
        assert last_signals(models, prices["Close"].to_numpy()[:n]).tolist() == [s.iloc[n - 1] for s in signals]


@BOTH
def test_prices_after_the_oos_chunk_change_nothing(model_class, models):
    prices, other = make_open_close(), make_open_close(seed=1)
    for n in range(300, 1000, 50):
        start, end = prices.index[n - 200], prices.index[n - 1]
        future = pd.concat([prices.iloc[:n], other.iloc[n:]])               # another world after the chunk
        for real, changed in zip(prepare_round(models, prices, start, end, 100),
                                 prepare_round(models, future, start, end, 100)):
            assert (real == changed).all()


def test_prepare_round_ends_on_the_last_oos_bar():
    prices = make_open_close()
    _, warm_up, gap, bar = prepare_round(SMA_MODELS, prices, prices.index[400], prices.index[699], 100)
    assert warm_up.tolist() == prices["Close"].iloc[600:700].tolist()       # the last 100 closes of the chunk
    assert len(gap) == len(bar) == 300
    assert np.log(gap * bar).mean() == pytest.approx(0, abs=1e-12)          # no drift


def test_simulate_uses_the_start_signals():
    models = np.array([[3, 1, 99], [3, 1, 99]])                             # thresholds never reached: no decision
    warm_up = np.array([100.0, 101, 100, 101, 100])                         # RSI in the middle
    bar = np.array([1, 1.1, 0.8, 1 / 0.88])
    drawdowns = simulate(models, np.array([1, 0]), warm_up, np.ones(4), bar, np.arange(4)[None, :], 0.0)
    assert drawdowns[0].tolist() == pytest.approx([0.20, 0])                # already long: -20%, flat: nothing


MONTECARLO = {"seed": 0, "batch_size": 5, "mean_block": 50}


def test_batches_are_reproducible_and_all_different():
    prices = make_open_close()
    inputs = prepare_round(SMA_MODELS, prices, prices.index[400], prices.index[-1], 200)
    run = lambda batches: simulate_batches(SMA_MODELS, inputs, batches, 4, 600, MONTECARLO, 0.0015)
    both = run(range(2))
    assert both.shape == (10, 3)                                            # 2 batches x 5 scenarios, 3 models
    assert (both == np.concatenate([run([0]), run([1])])).all()             # a batch does not depend on the others
    assert (run([0]) != run([1])).any()                                     # new batch, new scenarios


def test_best_per_sub_matches_hand_example():
    table = pd.DataFrame({"round": [1, 1, 1, 1, 2], "parent": [0, 0, 0, 2, 0], "sub": [0, 0, 0, 0, 0],
                          "mdd95": [0.50, 0.40, 0.45, 0.60, 0.70]})
    assert best_per_sub(table, 2)["mdd95"].tolist() == [0.40, 0.45, 0.60, 0.70]     # 0.50 is only third in its sub
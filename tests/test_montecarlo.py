"""Check the Monte Carlo engine against hand examples and against Phase 1"""
import numpy as np
import pandas as pd
import pytest

from metrics import drawdown
from montecarlo import (last_signals, prepare_round, simulate, tail, best_per_sub, simulate_batches,
                        measure_round, split_batches)
from portfolio import run_on_chunk
from scenarios import bar_returns, block_index
from strategies import RSIStrategy, SMACrossover, BuyAndHold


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


def test_pass_2_never_repeats_a_batch_of_pass_1():
    first, final = split_batches({"batch_size": 500, "n_first": 2000, "n_final": 100_000})
    assert (first, final) == (range(0, 4), range(4, 204))


def test_measure_round_uses_the_oos_chunk_of_its_round():
    prices = make_open_close()
    index = prices.index
    chunks = [(index[k], index[k + 199]) for k in range(0, 1000, 200)]      # 5 chunks of 200 bars -> 3 rounds
    table = pd.DataFrame(SMA_MODELS, columns=["fast", "slow"])
    settings = {**MONTECARLO, "warm_up": 100}
    result = measure_round(table, 2, prices, chunks, ["fast", "slow"], range(4), settings, 0.0015)

    inputs = prepare_round(SMA_MODELS, prices, index[400], index[599], 100)  # round 2: OOS = chunk 3
    drawdowns = simulate_batches(SMA_MODELS, inputs, range(4), 2, 200, settings, 0.0015)
    assert result["mdd95"].tolist() == tail(drawdowns)[0].tolist()
    assert result["median_dd"].tolist() == np.median(drawdowns, axis=0).tolist()
    hold = simulate_batches(np.array([[0, 0]]), inputs, range(4), 2, 200, settings, 0.0015)
    assert (result["hold_mdd95"] == tail(hold)[0][0]).all()                 # Buy & Hold: the same number in every row


@pytest.mark.parametrize("zeros", [[0, 0], [0, 0, 0]])
def test_a_model_of_zeros_is_buy_and_hold(zeros):
    prices = make_open_close()
    start, end = prices.index[400], prices.index[-1]
    warm_up = prices["Close"].to_numpy()[200:400]
    gap, bar = bar_returns(prices, start, end)
    fast = simulate(np.array([zeros]), np.array([0]), warm_up, gap, bar, np.arange(600)[None, :], 0.0015)
    slow = run_on_chunk(BuyAndHold(), prices, start, end, 0.0015)["equity_net"]
    assert fast[0, 0] == pytest.approx(-drawdown(slow).min(), abs=1e-12)
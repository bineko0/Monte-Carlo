"""Check the Monte Carlo engine against hand examples and against the Phase 1 engine"""
import numpy as np
import pandas as pd
import pytest

from engine import run_backtest
from metrics import drawdown
from montecarlo import path_drawdown, rsi_signal, sma_signal, tail
from strategies import RSIStrategy, SMACrossover
from test_strategies import make_random_price
from portfolio import close_out
from scenarios import bar_returns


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
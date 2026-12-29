"""Check the price scenarios against numbers worked out by hand"""
import numpy as np
import pandas as pd
import pytest

from scenarios import bar_returns, block_index, close_path, follow_blocks, remove_drift


def make_gap_prices():
    """4 daily bars; the open differs from the previous close, so gap and bar are both tested"""
    dates = pd.date_range("2020-01-01", periods=4, freq="D", tz="UTC")
    return pd.DataFrame({"Open": [100, 102, 110, 99], "Close": [100, 110, 99, 108.9]}, index=dates)


def test_bar_returns_matches_hand_example():
    prices = make_gap_prices()
    gap, bar = bar_returns(prices, prices.index[1], prices.index[3])
    assert gap.tolist() == pytest.approx([1.02, 1, 1])                  # 102/100: uses the close before start
    assert bar.tolist() == pytest.approx([110 / 102, 0.9, 1.1])


def test_real_bars_in_their_real_order_give_the_real_prices():
    prices = make_gap_prices()
    gap, bar = bar_returns(prices, prices.index[1], prices.index[3])
    assert close_path(gap, bar, first=100).tolist() == pytest.approx([110, 99, 108.9])


def test_close_path_matches_hand_example():
    path = close_path(np.ones(3), np.array([1.10, 0.90, 1.05]))
    assert path.tolist() == pytest.approx([110, 99, 103.95])


def test_remove_drift_makes_the_average_log_return_zero():
    gap, bar = np.array([1.02, 1, 1]), np.array([1.10, 0.90, 1.05])
    flat = remove_drift(gap, bar)
    assert np.log(gap * bar).mean() > 0.01                              # there was a drift
    assert np.log(gap * flat).mean() == pytest.approx(0, abs=1e-12)
    assert close_path(gap, flat)[-1] == pytest.approx(100)              # the path ends where it started
    assert (flat / bar).tolist() == pytest.approx([flat[0] / bar[0]] * 3)       # every bar has the same factor


def test_follow_blocks_matches_hand_example():
    jump = np.array([[True, False, False, True, False]])                # jumps at places 0 and 3
    target = np.array([[3, 9, 9, 1, 9]])                                # 9 = drawn, but never used
    assert follow_blocks(jump, target, 5).tolist() == [[3, 4, 0, 1, 2]]         # after bar 4 comes bar 0


def test_block_index_has_blocks_of_the_right_length():
    index = block_index(np.random.default_rng(0), 20_000, 10_000, 200, 500)
    assert index.shape == (200, 10_000)                                 # one row per scenario
    assert index.min() >= 0 and index.max() < 20_000                    # only real bars
    jumps = (index[:, 1:] != (index[:, :-1] + 1) % 20_000).mean()       # share of places where a new block starts
    assert jumps == pytest.approx(1 / 500, rel=0.1)


def test_block_index_with_mean_block_1_jumps_at_every_bar():
    index = block_index(np.random.default_rng(0), 20_000, 10_000, 10, 1)
    assert (index[:, 1:] == index[:, :-1] + 1).mean() < 0.001           # neighbours only by luck


def test_same_seed_gives_the_same_scenarios():
    def draw(seed, round_, batch):
        return block_index(np.random.default_rng([seed, round_, batch]), 100, 50, 3, 10)
    assert (draw(0, 4, 1) == draw(0, 4, 1)).all()
    assert (draw(0, 4, 1) != draw(0, 4, 2)).any()                       # another batch: other scenarios
    assert (draw(0, 4, 1) != draw(0, 5, 1)).any()                       # another round too


def log_drawdown(path, first=100):
    """The largest fall of the log price below its highest point so far, one number per scenario"""
    log_price = np.log(path / first)                                    # 0 = the start
    peak = np.maximum.accumulate(log_price, axis=-1).clip(min=0)        # the start is a peak too
    return (peak - log_price).max(axis=-1)


def test_close_path_keeps_scenarios_apart():
    bar = np.array([[1.10, 0.90], [0.80, 1.50]])                        # 2 scenarios of 2 bars
    path = close_path(np.ones((2, 2)), bar)
    assert path.ravel().tolist() == pytest.approx([110, 99, 80, 120])   # each one starts at 100
    assert log_drawdown(path).tolist() == pytest.approx([np.log(110 / 99), np.log(100 / 80)])


def test_normal_returns_give_the_drawdown_known_from_theory():
    sigma, n_bars = 0.005, 10_000
    bar = np.exp(np.random.default_rng(0).normal(0, sigma, size=(1_000, n_bars)))
    drawdown = log_drawdown(close_path(1, bar)).mean()                  # gap 1 = no gaps
    assert drawdown / (sigma * np.sqrt(n_bars)) == pytest.approx(1.24, abs=0.05)


def test_scenarios_from_a_history_with_drift_give_the_same_drawdown():
    rng, n_bars = np.random.default_rng(0), 10_000
    gap, bar = np.ones(20_000), np.exp(rng.normal(0.0002, 0.005, size=20_000))      # rises a lot: +639% per 10,000 bars
    bar = remove_drift(gap, bar)
    index = block_index(rng, 20_000, n_bars, 1_000, mean_block=1)       # single bars, because the theory has no blocks
    drawdown = log_drawdown(close_path(gap[index], bar[index])).mean()
    assert drawdown / (np.log(bar).std() * np.sqrt(n_bars)) == pytest.approx(1.24, abs=0.05)

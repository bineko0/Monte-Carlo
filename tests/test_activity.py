"""Check time in the market and round trips against a hand example and against Phase 1"""
import numpy as np
import pytest

from activity import activity, count_activity
from metrics import summarize
from montecarlo import last_signals
from portfolio import run_on_chunk
from scenarios import bar_returns
from test_montecarlo import BOTH, make_open_close


def test_count_activity_matches_hand_example():
    assert count_activity(np.array([0, 1, 1, 0, 1])) == (0.4, 1)            # the last signal is never traded


@BOTH
def test_activity_on_the_real_order_of_bars_gives_phase_1(model_class, models):
    prices = make_open_close()
    start, end = prices.index[400], prices.index[-1]
    before = prices["Close"].to_numpy()[:400]                               # the history before the chunk
    gap, bar = bar_returns(prices, start, end)
    index = np.arange(600)[None, :]                                         # one scenario: bar 0, 1, 2, ...
    invested, trips = activity(models, last_signals(models, before), before[-200:], gap, bar, index)

    rows = [summarize(run_on_chunk(model_class(*map(int, model)), prices, start, end, 0.0015)) for model in models]
    assert invested[0].tolist() == pytest.approx([row["time_invested"] for row in rows])
    assert trips[0].tolist() == [row["round_trips"] for row in rows]
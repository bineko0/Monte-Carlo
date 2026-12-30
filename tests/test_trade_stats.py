"""Check the trade list and its description against numbers worked out by hand"""
from functools import partial

import pandas as pd
import pytest

from portfolio import run_on_chunk
from rolling import make_chunks
from strategies import BuyAndHold, SMACrossover
from test_rolling import make_prices, make_random_prices        # same made-up prices as the chunk tests
from out_of_sample import keep_winners
from trade_stats import describe, describe_model, oos_items, run_parallel, summarize_trades, trade_returns


def test_describe_matches_hand_example():
    row = describe(pd.Series([-0.01, -0.01, -0.01, 0.07]))
    assert row["n_trades"] == 4
    assert row["mean"] == pytest.approx(0.01)
    assert row["std"] == pytest.approx(0.04)                    # sqrt(0.0048 / 3)
    assert row["skew"] == pytest.approx(1.1547, abs=1e-4)
    assert row["kurtosis"] == pytest.approx(2.3333, abs=1e-4)   # would be -0.67 without fisher=False
    assert row["win_rate"] == 0.25
    assert (row["worst"], row["best"]) == (-0.01, 0.07)


def test_trade_returns_pays_entry_and_exit():
    prices = make_prices([100, 110, 121, 121, 133.1, 133.1])
    days = prices.index
    returns = trade_returns(BuyAndHold(), prices, days[0], days[2], 0.0015)
    assert returns.tolist() == pytest.approx([1.0985 * (1.10 - 0.0015) - 1])    # +10% - entry cost, then +10% - exit cost


def test_trades_multiplied_together_give_the_equity_of_the_chunk():
    prices = make_random_prices()
    start, end = make_chunks(prices.index, 150)[1]
    model = SMACrossover(5, 20)
    returns = trade_returns(model, prices, start, end, 0.0015)
    assert len(returns) > 1
    equity = run_on_chunk(model, prices, start, end, 0.0015)["equity_net"].iloc[-1]
    assert (1 + returns).prod() == pytest.approx(equity)        # no trade is missing or counted twice


def test_keep_winners_uses_round_parent_and_sub_together():
    members = pd.DataFrame({"fast": [10, 11, 12], "round": [1, 1, 2], "parent": [0, 0, 0], "sub": [0, 1, 0]})
    clusters = pd.DataFrame({"round": [1, 1, 2], "parent": [0, 0, 0], "sub": [0, 1, 0], "won": [True, False, False]})
    assert keep_winners(members, clusters)["fast"].tolist() == [10]     # 12 is also sub 0, but of round 2, which lost


def test_oos_items_gives_every_winner_the_oos_chunk_of_its_round():
    chunks = [("a", "b"), ("c", "d"), ("e", "f"), ("g", "h")]           # 4 chunks -> rounds 1 and 2
    winners = pd.DataFrame({"fast": [5, 6], "slow": [20, 30], "round": [2, 1]})
    items = oos_items(winners, SMACrossover, ["fast", "slow"], chunks)
    assert [(vars(model), start, end) for model, start, end in items] == [
        ({"fast": 5, "slow": 20}, "e", "f"),                            # round 2: OOS is chunk 3
        ({"fast": 6, "slow": 30}, "c", "d")]                            # round 1: OOS is chunk 2


def test_two_processes_give_the_same_rows_as_one():
    prices = make_random_prices()
    start, end = make_chunks(prices.index, 150)[1]
    items = [(SMACrossover(fast, slow), start, end) for fast in [4, 5, 6] for slow in [19, 20, 21]]
    job = partial(describe_model, prices=prices, cost_rate=0.0015)
    one, two = run_parallel(job, items, 1), run_parallel(job, items, 2)
    assert len(one) == 9
    pd.testing.assert_frame_equal(pd.DataFrame(one), pd.DataFrame(two))     # same numbers, same row order


def test_summarize_trades_ignores_the_shape_of_models_with_few_trades():
    table = pd.DataFrame({"n_trades": [29, 30, 50], "skew": [9, 1, 2], "kurtosis": [99, 5, 7],
                          "win_rate": [1, 0.3, 0.5], "worst": [-0.9, -0.1, -0.2]})
    row = summarize_trades(table)
    assert (row["models"], row["trades"]) == (3, 30)                    # all 3 models
    assert row["share_enough"] == pytest.approx(2 / 3)                  # 30 counts, 29 does not
    assert [row[key] for key in ["skew", "kurtosis", "win_rate", "worst"]] == pytest.approx([1.5, 6, 0.4, -0.15])
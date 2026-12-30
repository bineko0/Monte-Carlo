"""Check the trial log on made-up daily returns"""
import json

import pandas as pd
import pytest

from trials import load_trial_returns, load_trials, log_trial


def make_daily(start, returns):
    """Daily net returns from this date on, in UTC like the real ones"""
    return pd.Series(returns, index=pd.date_range(start, periods=len(returns), tz="UTC"))


FIRST = make_daily("2020-01-03", [0.01, -0.01, 0.02, 0.0])
SECOND = make_daily("2020-01-01", [0.01, 0.02, 0.03])                   # starts earlier, ends earlier


def test_one_trial_matches_hand_example(tmp_path):
    assert log_trial("mc_sma_1h", {"seed": 0}, "long/flat", FIRST, "demo", tmp_path) == 1
    row = load_trials(tmp_path).iloc[0]
    assert (row["id"], row["model"], row["position_rule"], row["note"]) == (1, "mc_sma_1h", "long/flat", "demo")
    assert row["window"] == "2020-01-03 to 2020-01-06"
    assert row["sharpe_net"] == pytest.approx(7.40, abs=0.005)          # 0.5% / 1.291% * sqrt(365)
    assert json.loads(row["settings"]) == {"seed": 0}


def test_a_second_trial_is_added_and_the_first_one_stays(tmp_path):
    log_trial("a", {}, "long/flat", FIRST, folder=tmp_path)
    log_trial("a", {}, "long/flat", FIRST, folder=tmp_path)             # the same run again is a new row
    assert load_trials(tmp_path)["id"].tolist() == [1, 2]


def test_returns_are_lined_up_by_date(tmp_path):
    log_trial("a", {}, "long/flat", FIRST, folder=tmp_path)
    log_trial("b", {}, "long/flat", SECOND, folder=tmp_path)
    returns = load_trial_returns(tmp_path)
    assert returns.shape == (6, 2)                                      # 1 to 6 January, two trials
    assert returns.index.is_monotonic_increasing
    for column, daily in [("1", FIRST), ("2", SECOND)]:
        assert returns[column].dropna().tolist() == pytest.approx(daily.tolist())
    assert returns["1"].isna().sum() == 2                               # no return before its start: empty, not 0


def test_a_run_that_never_trades_is_logged_too(tmp_path):
    log_trial("cash", {}, "long/flat", FIRST * 0, folder=tmp_path)
    assert pd.isna(load_trials(tmp_path)["sharpe_net"].iloc[0])         # no risk: Sharpe undefined
    assert (load_trial_returns(tmp_path)["1"] == 0).all()
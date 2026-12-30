"""Check the choice of the final models against hand examples"""
import pandas as pd
import pytest

from final_models import pick_final, compare_time

RANKED = pd.DataFrame({"model": ["C1", "A2", "B1", "A1", "A3"],         # not sorted, on purpose
                       "parent": [0, 0, 0, 0, 0],
                       "sub": [2, 0, 1, 0, 0],                          # A = 0, B = 1, C = 2
                       "mdd95": [0.47, 0.41, 0.43, 0.40, 0.44]})


def test_pick_final_matches_hand_example():
    final = pick_final(RANKED, 2)
    assert final["model"].tolist() == ["A1", "B1"]                      # A2 is second, but A already has a model
    assert final["weight"].tolist() == [0.5, 0.5]


def test_fewer_sub_clusters_than_n_final_still_invest_all_the_money():
    final = pick_final(RANKED, 5)
    assert final["model"].tolist() == ["A1", "B1", "C1"]                # only 3 sub-clusters
    assert final["weight"].tolist() == pytest.approx([1/3, 1/3, 1/3])   # not 1/5


def test_same_sub_number_in_another_parent_is_another_sub_cluster():
    ranked = pd.DataFrame({"parent": [1, 2], "sub": [0, 0], "mdd95": [0.40, 0.41]})
    assert len(pick_final(ranked, 5)) == 2


def test_compare_time_matches_hand_example():
    winners = pd.DataFrame({"mdd95": [0.10, 0.20, 0.30, 0.40], "time_invested": [0.1, 0.3, 0.2, 0.6]})
    row = compare_time(winners, winners.head(2))
    assert row["corr"] == pytest.approx(0.8)                            # ranks 1 2 3 4 against 1 3 2 4
    assert row["time_winners"] == pytest.approx(0.3)
    assert row["time_final"] == pytest.approx(0.2)
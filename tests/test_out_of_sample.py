import pandas as pd
import pytest

from out_of_sample import judge_subclusters


def test_judge_subclusters_matches_hand_example():
    members = pd.DataFrame({
        "sub":        [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, -1],
        "is_sharpe":  [1.3, 1.5, 1.6, 1.2, 1.3, 1.4, 0.7, 0.8, 0.9, 0.2, 0.3, 0.4, 9],
        "oos_sharpe": [1.2, 1.3, 1.5, 0.1, 0.2, 0.4, 1.4, 1.5, 1.6, -0.2, -0.1, 0.0, 9],
    })
    clusters = judge_subclusters(members, max_drop=0.5)
    assert clusters["sub"].tolist() == [0, 1, 2, 3]                 # -1 is ignored
    assert clusters["size"].tolist() == [3, 3, 3, 3]
    assert clusters["drop"].tolist() == pytest.approx([0.2 / 1.5, 1.1 / 1.3, -0.7 / 0.8, 0.4 / 0.3])
    assert clusters["won"].tolist() == [True, False, True, False]   # 1 and 3 dropped too much


def test_judge_subclusters_max_drop_is_a_share_of_median_is():
    members = pd.DataFrame({                                        # one model per sub-cluster: it is the median
        "sub":        [0, 1, 2, 3, 4],
        "is_sharpe":  [1.5, 1.5, 0.6, -0.2, -0.4],
        "oos_sharpe": [0.8, 0.75, 0.2, 0.5, -0.1],
    })
    clusters = judge_subclusters(members, max_drop=0.5)
    assert clusters["won"].tolist() == [True, False, False, True, True]     # 1 lost exactly half: out. 4 loses money twice, but wins

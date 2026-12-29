"""Check the saved OOS tables: judged again from the saved models, they give the winners of PLAN.md, Step 1"""
import pandas as pd
import pytest

from config import load_config
from out_of_sample import judge_subclusters
from save import REPORTS_DIR, load_members, load_rolling_rows

WINNERS = {                         # new rule: (winners, models in the winners, rounds with a winner)
    "sma_15m": (46, 16888, 5),
    "rsi_15m": (54, 45894, 11),     # old rule: 51 winners
    "sma_30m": (69, 34123, 6),
    "rsi_30m": (38, 30722, 5),      # old rule: 36 winners
    "sma_1h": (23, 8821, 1),
    "rsi_1h": (6, 3157, 1),
}                                   # sum: (236, 139605, 29)
COLUMNS = ["round", "parent", "sub", "size", "median_is", "median_oos", "drop", "won"]

pytestmark = pytest.mark.skipif(not (REPORTS_DIR/"rolling"/"members").exists(),
                                reason="members/ is not in git: copy it from ../Backtest")


def judge_again(walk):
    """Judge every sub-cluster of one walk-forward again, from its saved models"""
    max_drop = load_config()["rolling"]["max_drop"]             # 0.5
    members = load_members(f"oos_{walk}")                       # one row per (model, round)
    tables = [judge_subclusters(models, max_drop).assign(round=round_, parent=parent)
              for (round_, parent), models in members.groupby(["round", "parent"])]
    return pd.concat(tables, ignore_index=True)[COLUMNS]


@pytest.mark.parametrize("walk", WINNERS)
def test_winners_match_the_plan(walk):
    clusters = judge_again(walk)
    winners = clusters[clusters["won"]]
    assert (len(winners), winners["size"].sum(), winners["round"].nunique()) == WINNERS[walk]


@pytest.mark.parametrize("walk", WINNERS)
def test_every_subcluster_matches_the_saved_table(walk):
    saved = load_rolling_rows(f"oos_clusters_{walk}")[COLUMNS]
    pd.testing.assert_frame_equal(judge_again(walk), saved, rtol=1e-9)
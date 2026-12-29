"""Check the copy: the saved models give Phase 1's 231 winning sub-clusters again"""
import pandas as pd
import pytest

from config import load_config
from out_of_sample import judge_subclusters
from save import REPORTS_DIR, load_members, load_rolling_rows

WINNERS = {"sma_15m": 46, "rsi_15m": 51, "sma_30m": 69,         # "Won, old rule" in PLAN.md, Step 1
           "rsi_30m": 36, "sma_1h": 23, "rsi_1h": 6}            # sum: 231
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
def test_number_of_winners_matches_phase_1(walk):
    assert judge_again(walk)["won"].sum() == WINNERS[walk]


@pytest.mark.parametrize("walk", WINNERS)
def test_every_subcluster_matches_the_saved_table(walk):
    saved = load_rolling_rows(f"oos_clusters_{walk}")[COLUMNS]
    pd.testing.assert_frame_equal(judge_again(walk), saved, rtol=1e-9)
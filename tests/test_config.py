import pytest

from config import load_config, apply_override


def test_load_config_has_main_sections():
    cfg = load_config()
    for key in ["data", "plot", "costs", "sweep", "rolling"]:
        assert key in cfg


def test_override_value_becomes_int():
    cfg = {"engine": {"shift": 1}}
    apply_override(cfg, "engine.shift=0")
    assert cfg["engine"]["shift"] == 0
    assert isinstance(cfg["engine"]["shift"], int)            # 0, not the string "0"


def test_override_changes_only_that_key():
    cfg = {"rsi": {"period": 14, "buy_below": 30, "sell_above": 70}}
    apply_override(cfg, "rsi.period=21")
    assert cfg == {"rsi": {"period": 21, "buy_below": 30, "sell_above": 70}}


def test_override_without_equals_raises():
    cfg = {"engine": {"shift": 1}}
    with pytest.raises(ValueError):                           # passes only if the line below raises ValueError
        apply_override(cfg, "engine.shift")


OLD_KEYS = {"top_share", "n_blocks", "n_models", "min_avg_corr", "oos_min_sharpe", "oos_min_ratio"}


def test_rolling_block_is_valid():
    r = load_config()["rolling"]                                  # KeyError here = block missing
    assert 0 < r["max_drop"] < 1                                  # a share of median IS, not a Sharpe
    assert not OLD_KEYS & set(r)                                  # no key is in both: the old rules are gone
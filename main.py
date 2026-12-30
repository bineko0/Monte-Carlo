"""Run one or more stages of the Monte Carlo exercise.

    python main.py rolling_sweep
    python main.py rolling_is
    python main.py rolling_oos

    python main.py rolling_judge            # return winning subcluster
    python main.py rolling_trades           # return stats for each model in winning subclusters
    python main.py rolling_scenarios        # plot example of a scenario
    python main.py rolling_first_pass       # run 139,605 models through 2000 scenario, then select top 10 for each subcluster
    python main.py rolling_montecarlo       # run 2360 models through 100,000 scenario
    python main.py rolling_final            # pick top 5 models
    python main.py rolling_time_check       # check 5 final models against its investment time

    python main.py rolling_live
    python main.py rolling_live_plot
    python main.py rolling_is rolling_oos --set sweep.n_jobs=6
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent/"src"))      # put src/ first in search list

from config import load_config
from stages import (rolling_sweep, rolling_is, rolling_oos, rolling_judge, rolling_trades,
                    rolling_scenarios, rolling_first_pass, rolling_montecarlo, rolling_final,
                    rolling_time_check, rolling_live, rolling_live_plot)

STAGES = {
    "rolling_sweep": rolling_sweep.run,
    "rolling_is": rolling_is.run,
    "rolling_oos": rolling_oos.run,
    "rolling_judge": rolling_judge.run,
    "rolling_trades": rolling_trades.run,
    "rolling_scenarios": rolling_scenarios.run,
    "rolling_montecarlo": rolling_montecarlo.run,
    "rolling_final": rolling_final.run,
    "rolling_time_check": rolling_time_check.run,
    "rolling_first_pass": rolling_first_pass.run,
    "rolling_live": rolling_live.run,
    "rolling_live_plot": rolling_live_plot.run,
}


def main():
    parser = argparse.ArgumentParser(description="Run stages of the Monte Carlo exercise")
    parser.add_argument("stages", nargs="+", choices=list(STAGES))
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()

    cfg = load_config(overrides=args.overrides)
    for name in args.stages:
        print(f"=== {name}")
        STAGES[name](cfg)                       # e.g. rolling_is.run(cfg)


if __name__ == "__main__":
    main()
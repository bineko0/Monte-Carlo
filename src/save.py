"""Read and write files in reports/: CSVs of each run and figures"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports"     # Backtest/reports, wherever you run from


def finish_figure(fig, cfg, name, folder=REPORTS_DIR, dates=True):
    """Tilt dates (if any); if not showing on screen, save to reports/figures/ and close"""
    if dates:
        fig.autofmt_xdate()
    if cfg["plot"]["show"]:
        return                                                  # the stage calls plt.show() once at the end
    figures_dir = folder/"figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    path = figures_dir/f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)                                              # free memory, since nothing will show it
    print("Saved", path)


def save_rolling_rows(rows, name, folder=REPORTS_DIR):
    """Save the rows of one walk-forward (choices or sets): list of dicts -> reports/rolling/<name>.csv"""
    rolling_dir = folder/"rolling"
    rolling_dir.mkdir(parents=True, exist_ok=True)
    path = rolling_dir/f"{name}.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def load_rolling_rows(name, folder=REPORTS_DIR):
    """Read back rows saved by save_rolling_rows; an all-cash walk-forward has an empty sets file"""
    try:
        return pd.read_csv(folder/"rolling"/f"{name}.csv")
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def save_members(table, name, folder=REPORTS_DIR):
    """Save the models of one walk-forward with their clusters: reports/rolling/members/<name>.csv"""
    members_dir = folder/"rolling"/"members"
    members_dir.mkdir(parents=True, exist_ok=True)
    path = members_dir/f"{name}.csv"
    table.to_csv(path, index=False)
    return path


def load_members(name, folder=REPORTS_DIR):
    """Read back one table saved by save_members"""
    return pd.read_csv(folder/"rolling"/"members"/f"{name}.csv")


def save_equity(result, name, folder=REPORTS_DIR):
    """Save the equity at the last bar of each day: reports/rolling/equity/<name>.csv"""
    equity_dir = folder/"rolling"/"equity"
    equity_dir.mkdir(parents=True, exist_ok=True)
    path = equity_dir/f"{name}.csv"
    result[["equity_gross", "equity_net"]].resample("1D").last().to_csv(path)     # keep the time index
    return path


def load_equity(name, folder=REPORTS_DIR):
    """Read back one table saved by save_equity"""
    return pd.read_csv(folder/"rolling"/"equity"/f"{name}.csv", index_col=0, parse_dates=True)

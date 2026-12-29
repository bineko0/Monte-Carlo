"""Price scenarios next to the real path"""
from matplotlib.ticker import LogLocator, NullFormatter


def plot_scenarios(ax, paths, real):
    """Each scenario as a thin grey line, the real path on top; all start at 100, on a log scale"""
    ax.plot(paths.T, color="grey", linewidth=0.7, alpha=0.7)            # .T: matplotlib draws one line per column
    ax.plot(real, color="orange", linewidth=2)

    ax.plot([], [], color="grey", label=f"{len(paths)} scenarios (drift removed)")      # one legend entry for all of them
    ax.plot([], [], color="orange", linewidth=2, label="Real OOS chunk (as it happened)")
    ax.axhline(100, color="white", linestyle="--", linewidth=0.8)       # the start
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(subs=[1, 2, 5]))              # 20, 50, 100, 200, 500
    ax.yaxis.set_major_formatter("{x:g}")                               # "50" instead of "5 x 10^1"
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set(xlabel="Bar", ylabel="Price (start = 100, log)", xlim=(0, len(real)))
    ax.legend(facecolor="black", labelcolor="white", loc="upper left")
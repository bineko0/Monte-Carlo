"""Choose the final models of one round: lowest MDD95 first, at most one model per sub-cluster"""


def pick_final(ranked, n_final):
    """Best model of each sub-cluster, at most n_final of them, with equal weights"""
    ranked = ranked.sort_values("mdd95", kind="stable")
    best = ranked.drop_duplicates(["parent", "sub"])                    # remain only top model of each subcluster
    final = best.head(n_final)
    return final.assign(weight=1 / len(final))


def compare_time(winners, final):
    """One round: does a low MDD95 only mean that a model is rarely in the market"""
    return {"winners"       : len(winners),
            "corr"          : winners["mdd95"].corr(winners["time_invested"], method="spearman"),
            "time_winners"  : winners["time_invested"].mean(),
            "time_final"    : final["time_invested"].mean()}
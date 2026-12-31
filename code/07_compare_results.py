"""
Step 7 - Main results: every method on the SAME test events (summers 2020-21).

Combines the ranks from step 5 (unsupervised rankers) and step 6 (pairwise classifiers)
Reports hit@10/50/100, median rank, MRR and mean percentile, with 95% bootstrap
confidence intervals (1,000 resamples of test events) for hit@50 and MRR.

Input : data/processed/ranks_unsupervised.csv, ranks_pairwise.csv, events.csv   (steps 2, 5, 6)
Output: outputs/tables/t16_main_results.csv, outputs/figures/fig11_main_results.png,
        outputs/figures/fig12_rank_cdf.png
Run   : python code/07_compare_results.py

AI Acknowledgement: Code written with Claude (Anthropic) based on design decisions I made or saw in the course demos. All code was reviewed and run by me.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common as K
import config as C
import plot_style as S

S.apply()
rng = np.random.default_rng(C.SEED)

# Display names for the tables and figures
LABELS = {
    "closest_overall": "Closest overall rating", "knn_unscaled": "kNN (unscaled)",
    "knn": "kNN (scaled)", "pca_knn": "PCA + kNN", "kmeans": "k-means roles",
    "gmm": "GMM roles", "logistic_regression": "Logistic regression", "naive_bayes": "Naive Bayes",
    "linear_svm": "Linear SVM", "decision_tree": "Decision tree",
    "random_forest": "Random forest", "adaboost": "AdaBoost",
    "gradient_boosting": "Gradient boosting", "mlp": "MLP (neural net)",
}

# Which family each method belongs to (used for grouping and colours)
UNSUPERVISED = {"closest_overall", "knn_unscaled", "knn", "pca_knn", "kmeans", "gmm"}
FAMILY = {k: ("Unsupervised similarity" if k in UNSUPERVISED else "Learned pairwise similarity")
          for k in LABELS}

# 95% bootstrap confidence interval: resample the test events with replacement 1,000 times,
# recompute the metric each time, and take the 2.5th and 97.5th percentiles.
def bootstrap_ci(r, stat, B=1000):
    idx = np.random.default_rng(C.SEED).integers(0, len(r), size=(B, len(r)))
    vals = stat(r[idx])
    return np.percentile(vals, [2.5, 97.5])

# Loads the TEST ranks from steps 5 and 6 and adds whether each replacement was internal, so results can also be split into internal vs external replacements.
def load_test_ranks():
    files = [C.PROC_DIR / "ranks_unsupervised.csv", C.PROC_DIR / "ranks_pairwise.csv"]
    R = pd.concat([pd.read_csv(f) for f in files if f.exists()])
    R = R[R.split == "test"]
    E = pd.read_csv(C.PROC_DIR / "events.csv")[["window_t", "club_team_id", "departed_id", "internal"]]
    return R.merge(E.drop_duplicates(["window_t", "club_team_id", "departed_id"]),
                   on=["window_t", "club_team_id", "departed_id"], how="left")


def main():
    R = load_test_ranks()
    rows = []
    # Random baseline: exact expected values for a random ranking (hit@k = k / pool size).
    sizes = R.groupby(["window_t", "club_team_id", "departed_id"]).pool_size.first().values
    rnd = K.random_summary(sizes)
    rnd.update({"family": "Baseline", "label": "Random (expected)"})
    rows.append(rnd)
    for m, g in R.groupby("method", sort=False):
        r, n = g["rank"].to_numpy(), g.pool_size.to_numpy()
        row = K.summarize(r, n, m)
        lo, hi = bootstrap_ci(r, lambda x: (x <= 50).mean(axis=1))
        mlo, mhi = bootstrap_ci(r, lambda x: (1 / x).mean(axis=1))
        ext = g[g.internal == False]
        row["external_hit@50"] = (ext["rank"] <= 50).mean()
        row["internal_hit@50"] = (g[g.internal == True]["rank"] <= 50).mean()
        row.update({"hit@50_lo": lo, "hit@50_hi": hi, "MRR_lo": mlo, "MRR_hi": mhi,
                    "config": g.config.iloc[0], "family": FAMILY.get(m, ""), "label": LABELS.get(m, m)})
        rows.append(row)
    # t16 (report Table 3), sorted by family and then MRR.
    T = pd.DataFrame(rows)
    order = ["Baseline", "Unsupervised similarity", "Learned pairwise similarity"]
    T["family"] = pd.Categorical(T.family, order, ordered=True)
    T = T.sort_values(["family", "MRR"])
    cols = ["family", "label", "config", "events", "hit@10", "hit@50", "hit@50_lo", "hit@50_hi",
            "hit@100", "median_rank", "MRR", "MRR_lo", "MRR_hi", "mean_percentile",
            "internal_hit@50", "external_hit@50"]
    T[cols].round(4).to_csv(C.TAB_DIR / "t16_main_results.csv", index=False)
    print(T[["label", "hit@10", "hit@50", "hit@100", "median_rank", "MRR", "internal_hit@50", "external_hit@50"]].round(3).to_string(index=False))

    # fig11 (report Figure 3): hit@50 per method with its 95% bootstrap interval, coloured by family.
    F = T.copy()
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    y = np.arange(len(F))
    col = [S.TEXT2 if f == "Baseline" else S.BLUE if f == "Unsupervised similarity" else S.ORANGE for f in F.family]
    ax.barh(y, F["hit@50"] * 100, color=col, height=0.62)
    err = np.vstack([(F["hit@50"] - F["hit@50_lo"]).fillna(0), (F["hit@50_hi"] - F["hit@50"]).fillna(0)]) * 100
    ax.errorbar(F["hit@50"] * 100, y, xerr=err, fmt="none", ecolor=S.TEXT, elinewidth=0.8, capsize=2)
    for yi, v, hi in zip(y, F["hit@50"], F["hit@50_hi"].fillna(F["hit@50"])):
        ax.text(hi * 100 + 0.8, yi, f"{v:.1%}", va="center", fontsize=7)
    ax.set_yticks(y, F.label)
    ax.set_xlabel("Hit@50: actual replacement among the top 50 of ~3,400 candidates (%)")
    ax.set_title("Test results (summers 2020-21, 1,328 departures), 95% bootstrap CI", loc="left")
    ax.grid(axis="y", visible=False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=S.TEXT2, label="Baseline"), Patch(color=S.BLUE, label="Unsupervised similarity"),
                       Patch(color=S.ORANGE, label="Learned pairwise similarity")], loc="lower right")
    ax.set_xlim(0, max(F["hit@50"]) * 100 * 1.22)
    fig.savefig(C.FIG_DIR / "fig11_main_results.png")
    plt.close(fig)

    # fig12: for four representative methods, the share of test events whose real replacement lands within each percentile of the ranking
    show = ["closest_overall", "knn", "logistic_regression", "gradient_boosting"]
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    ax.plot([0, 1], [0, 1], ls="--", lw=1.2, color=S.TEXT2, label="Random")
    for m, c in zip(show, [S.CATEGORICAL[3], S.BLUE, S.CATEGORICAL[2], S.ORANGE]):
        g = R[R.method == m]
        if len(g) == 0:
            continue
        p = np.sort(g["rank"] / g.pool_size)
        ax.plot(p, np.arange(1, len(p) + 1) / len(p), color=c, label=LABELS[m])
    ax.set_xlabel("Percentile rank of the actual replacement (0 = top of the list)")
    ax.set_ylabel("Share of test events")
    ax.set_title("Where the actual replacement lands in each method's ranking", loc="left")
    ax.legend(loc="lower right")
    fig.savefig(C.FIG_DIR / "fig12_rank_cdf.png")


if __name__ == "__main__":
    main()

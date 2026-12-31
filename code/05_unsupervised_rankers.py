"""
Step 5 - Unsupervised similarity rankers (no replacement labels used for fitting).

Each ranker scores every candidate in the pool by distance to the departing player.
Models (scaler, PCA, k-means, GMM, autoencoder) are FIT on training seasons only;
hyper-parameters are SELECTED by MRR on the validation window (summer 2019);
the selected configuration is then evaluated once on the test windows (2020-21).

Rankers
  closest_overall : |overall difference|                         (quality-only baseline)
  knn_unscaled    : Euclidean on raw attributes                   (ablation: no scaling)
  knn             : distance on standardized attributes; tuned metric & feature set
  pca_knn         : Euclidean in PCA space; tuned number of components
  kmeans          : same k-means cluster first, then distance; tuned k (k-means++)
  gmm             : Additional topic I explored: Gaussian mixture "soft roles" (Hellinger distance); tuned number of components

Input : data/processed/players_all.pkl, data/processed/events.csv   (steps 1-2
Output: data/processed/ranks_unsupervised.csv, outputs/tables/t11_unsup_tuning.csv,
        outputs/tables/t12_kmeans_k_selection.csv, outputs/figures/fig10_kmeans_k_selection.png
Run   : python code/05_unsupervised_rankers.py      (~3-5 min)

AI Acknowledgement: After looking through the course demo and the kNN colab, I wrote this code with Claude's (Anthropic) assistance, adapting it to my design choices. 
The code implements unsupervised rankers for player replacement prediction, using various distance metrics and dimensionality reduction techniques.

"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture


import common as K  # shared candidate pools, ranking and metrics (same for every method)
import config as C
import plot_style as S

warnings.filterwarnings("ignore", category=UserWarning)
S.apply()
rng = np.random.default_rng(C.SEED)

# Load data, fit the scaler on TRAINING seasons only, and build one candidate pool per season.
P, E = K.load()
scaler = K.fit_style_scaler(P)
ALL_W = C.TRAIN_WINDOWS + C.VAL_WINDOWS + C.TEST_WINDOWS
pools = K.build_pools(P, ALL_W, scaler)
ev_val = K.events_for(E, pools, C.VAL_WINDOWS) # 787 validation events (2019)
ev_test = K.events_for(E, pools, C.TEST_WINDOWS) # 1,328 test events (2020-21)
# All training-season players (58,312), used to fit PCA, k-means, GMM and the autoencoder
Ztrain = np.vstack([pools[t].Z for t in C.TRAIN_WINDOWS])
print(f"Validation events: {len(ev_val)}, test events: {len(ev_test)}, "
      f"training players for unsupervised fits: {len(Ztrain):,}")

# overall & age standardized with training statistics (for the 'style+' feature set)
tr_df = pd.concat([pools[t].df for t in C.TRAIN_WINDOWS])
OA_MU, OA_SD = tr_df[["overall", "age"]].mean().values, tr_df[["overall", "age"]].std().values


def embed_plus(pl):
    oa = (pl.df[["overall", "age"]].to_numpy(float) - OA_MU) / OA_SD
    return np.hstack([pl.Z, oa])

# Ranks the real replacement for every event. embed_fn turns each player into a vector;
# candidates are scored by distance to the departed player (smaller = more similar).
def evaluate(events, embed_fn, metric="euclidean", score_fn=None):
    """Rank the true replacement for every event. embed_fn(pool) -> matrix per player."""
    ranks, sizes = [], []
    cache = {}
    for ev in events.itertuples():
        pl = pools[ev.window_t]
        if ev.window_t not in cache:
            cache[ev.window_t] = embed_fn(pl)
        X = cache[ev.window_t]
        cand = pl.candidates(ev)
        d = pl.pos[ev.departed_id]
        if score_fn is not None:
            s = score_fn(pl, X, d, cand)
        else:
            s = cdist(X[d:d + 1], X[cand], metric=metric).ravel()
        ranks.append(K.rank_of(s, cand, pl.pos[ev.replacement_id], higher_better=False))
        sizes.append(len(cand))
    return np.array(ranks), np.array(sizes)


tuning_rows, configs = [], {}

# Grid search on the validation window: try every configuration, keep the best by MRR. Follows the same ideas as GridSeachCV in the LR tuning demo
def tune(name, grid, make):
    """grid: list of (label, params); make(params) -> (embed_fn, metric, score_fn)."""
    best = None
    for label, params in grid:
        emb, metric, sfn = make(params)
        r, n = evaluate(ev_val, emb, metric, sfn)
        row = K.summarize(r, n, name)
        row["config"] = label
        tuning_rows.append(row)
        print(f"  {name:16s} {label:28s} val MRR={row['MRR']:.4f} hit@50={row['hit@50']:.3f}")
        if best is None or row["MRR"] > best[0]:
            best = (row["MRR"], label, params)
    configs[name] = (best[1], make(best[2]))
    return best


# Baselines: closest overall rating (quality only, no style) and kNN on raw, unscaled attributes
def overall_score(pl, X, d, cand):
    return np.abs(pl.overall[cand] - pl.overall[d])


tune("closest_overall", [("|overall diff|", None)], lambda p: (lambda pl: None, None, overall_score))
tune("knn_unscaled", [("euclidean, raw attributes", None)], lambda p: (lambda pl: pl.raw, "euclidean", None))

# kNN on standardized attributes: 3 distance metrics x 2 feature sets = 6 configurations.
knn_grid = [(f"{m}, {fs}", (m, fs)) for fs in ["style", "style+overall+age"]
            for m in ["euclidean", "cityblock", "cosine"]]
tune("knn", knn_grid, lambda p: ((lambda pl: pl.Z) if p[1] == "style" else embed_plus, p[0], None))

# PCA + kNN: PCA fit on training players, distance in the first k components.
pca_full = PCA(n_components=20, random_state=C.SEED).fit(Ztrain)
tune("pca_knn", [(f"{k} components", k) for k in [2, 5, 10, 15, 20]],
     lambda k: ((lambda pl, k=k: pca_full.transform(pl.Z)[:, :k]), "euclidean", None))

# --- k-means (k-means++, n_init=10 as in the course demo) ------------------------
sub = Ztrain[rng.choice(len(Ztrain), size=min(8000, len(Ztrain)), replace=False)]
ksel = []
km_models = {}
for k in range(2, 21):
    km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=C.SEED).fit(Ztrain)
    km_models[k] = km
    ksel.append({"k": k, "inertia": km.inertia_,
                 "silhouette": silhouette_score(sub, km.predict(sub), random_state=C.SEED)})
ksel = pd.DataFrame(ksel)
ksel.round(4).to_csv(C.TAB_DIR / "t12_kmeans_k_selection.csv", index=False)

# Ranking with k-means: candidates in the departed player's cluster always come first
def km_make(k):
    km = km_models[k]

    def emb(pl):
        return np.column_stack([km.predict(pl.Z), pl.Z])

    def score(pl, X, d, cand):
        lab, Z = X[:, 0], X[:, 1:]
        return (lab[cand] != lab[d]) * 1e6 + np.linalg.norm(Z[cand] - Z[d], axis=1)
    return emb, None, score

# Selected: k = 10.
tune("kmeans", [(f"k={k}", k) for k in [4, 6, 8, 10, 12, 15, 20]], km_make)


gmm_models = {}

# Gaussian mixture "soft roles": each player gets a probability of belonging to each component (e.g. 60% winger, 40% forward).
# Note: During code review for this project, I realized that GMM and the distance metric used here (Hellinger) was not covered in the course materials. 
# I read up on it and I decided to use it as an example of additional learning. GMM is a weak method here and the explanation is in the report. 
def gmm_make(n):
    if n not in gmm_models:
        gmm_models[n] = GaussianMixture(n_components=n, covariance_type="full",
                                        random_state=C.SEED, max_iter=200).fit(Ztrain)
    g = gmm_models[n]

    def emb(pl):
        return np.column_stack([np.sqrt(g.predict_proba(pl.Z)), pl.Z])

    def score(pl, X, d, cand):
        sp, Z = X[:, :n], X[:, n:]
        hell = np.sqrt(np.clip(1 - sp[cand] @ sp[d], 0, 1))         # Hellinger distance
        return hell + 1e-6 * np.linalg.norm(Z[cand] - Z[d], axis=1)  # tie-break
    return emb, None, score


tune("gmm", [(f"{n} components", n) for n in [4, 6, 8, 10, 15, 20]], gmm_make)


# Save every configuration tried 
pd.DataFrame(tuning_rows).round(4).to_csv(C.TAB_DIR / "t11_unsup_tuning.csv", index=False)

# Final evaluation: each method's SELECTED configuration on validation and test.
rows = []
for split, evs in [("val", ev_val), ("test", ev_test)]:
    for name, (label, (emb, metric, sfn)) in configs.items():
        r, n = evaluate(evs, emb, metric, sfn)
        for ev, rk, sz in zip(evs.itertuples(), r, n):
            rows.append({"split": split, "method": name, "config": label, "window_t": ev.window_t,
                         "club_team_id": ev.club_team_id, "departed_id": ev.departed_id,
                         "rank": rk, "pool_size": sz})
pd.DataFrame(rows).to_csv(C.PROC_DIR / "ranks_unsupervised.csv", index=False)

# fig10: elbow and silhouette plots for choosing k (as in the course k-means demo).
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
axes[0].plot(ksel.k, ksel.inertia / 1e3, marker="o", ms=4, color=S.BLUE)
axes[0].set_xlabel("Number of clusters k"); axes[0].set_ylabel("Inertia (thousands)")
axes[0].set_title("Elbow method", loc="left")
axes[1].plot(ksel.k, ksel.silhouette, marker="o", ms=4, color=S.BLUE)
axes[1].set_xlabel("Number of clusters k"); axes[1].set_ylabel("Silhouette score")
axes[1].set_title("Silhouette score", loc="left")
fig.suptitle("Choosing k for player roles (k-means++ on training seasons)", x=0.02, ha="left",
             fontweight="bold", fontsize=10)
fig.tight_layout()
fig.savefig(C.FIG_DIR / "fig10_kmeans_k_selection.png")

# Console summary used for quick checks.
print("\nSelected configurations:")
for name, (label, _) in configs.items():
    print(f"  {name:16s} -> {label}")
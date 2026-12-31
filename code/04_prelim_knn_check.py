"""
Step 4 - PRELIMINARY feasibility check (not the final evaluation).

For every evaluable outfield event, rank the candidate pool by simple distance and
record where the actual replacement lands. This only answers "is there signal?"
before investing in the full model comparison; the final experiments use a proper
chronological train/validation/test protocol (step 5 onwards).

Rankers: random (expected rank), |overall difference|, kNN on standardized style
attributes, and kNN on style attributes + overall + age.

Output: outputs/tables/t10_prelim_ranking_check.csv, outputs/figures/fig09_prelim_rank_cdf.png
Run   : python code/04_prelim_knn_check.py

AI Acknolwedgement: Code written with Claude's (Anthropic) assistance based on kNN Colab Demo from class and adapted to my design choices.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

import config as C
import plot_style as S

S.apply()
P = pd.read_pickle(C.PROC_DIR / "players_all.pkl")
E = pd.read_csv(C.PROC_DIR / "events.csv") 
ev = E[E.evaluable & E.position_group.ne("GK")].copy() # Evaluable outfield events only (goalkeepers use different attributes)

ranks = {"Random (expected)": [], "Closest overall rating": [],
         "kNN: style attributes": [], "kNN: style + overall + age": []}
pct = {k: [] for k in ranks}
pool_n = []

for t in sorted(ev.window_t.unique()):
    # Candidate pool for this season t, with attributes standardized so each attribute has equal weight in the distance (same idea as scaling in the KNN demo)
    pool_t = P[(P.version == t) & P.in_pool_league].dropna(subset=C.STYLE_ATTRS).set_index("sofifa_id")
    feats_style = StandardScaler().fit_transform(pool_t[C.STYLE_ATTRS])
    feats_full = StandardScaler().fit_transform(pool_t[C.STYLE_ATTRS + ["overall", "age"]])
    pos = {pid: i for i, pid in enumerate(pool_t.index)}
    groups = pool_t.eligible_groups.str.split("|")
    for r in ev[ev.window_t == t].itertuples():
        if r.departed_id not in pos or r.replacement_id not in pos:
            continue
        # Candidates = players who can play the position group, minus the departed player
        mask = groups.apply(lambda s: r.position_group in s).values.copy()
        mask[pos[r.departed_id]] = False
        cand = np.where(mask)[0]
        tgt = pos[r.replacement_id]
        if tgt not in set(cand):
            continue
        d_i = pos[r.departed_id]
        n = len(cand)
        # Smaller score = more similar to the departed player
        scores = {
            "Closest overall rating": np.abs(pool_t.overall.values[cand] - pool_t.overall.values[d_i]),
            "kNN: style attributes": np.linalg.norm(feats_style[cand] - feats_style[d_i], axis=1),
            "kNN: style + overall + age": np.linalg.norm(feats_full[cand] - feats_full[d_i], axis=1),
        }
        tpos = np.where(cand == tgt)[0][0]
        for k, s in scores.items():
            # rank with ties counted at their average position (fair for coarse scores)
            rk = (s < s[tpos]).sum() + ((s == s[tpos]).sum() + 1) / 2
            ranks[k].append(rk)
            pct[k].append(rk / n)
        pool_n.append(n)
        ranks["Random (expected)"].append((n + 1) / 2)
        pct["Random (expected)"].append(0.5)


# Summary metrics per ranker.
# hit@k = share of events with the real replacement in the top k; MRR = mean of 1/rank.
# For a random ranking these have exact expected values (hit@k = k / pool size).
rows = []
pool_n = np.array(pool_n)
for k in ranks:
    rk = np.array(ranks[k])
    if k.startswith("Random"):   # exact expectations for a uniformly random ranking
        rows.append({"ranker": k, "events": len(rk), "median_rank": np.median(rk),
                     "median_percentile": 0.5, "hit@10": np.mean(10 / pool_n),
                     "hit@50": np.mean(50 / pool_n), "hit@100": np.mean(100 / pool_n),
                     "MRR": np.mean([np.sum(1 / np.arange(1, n + 1)) / n for n in pool_n])})
        continue
    rows.append({"ranker": k, "events": len(rk), "median_rank": np.median(rk),
                 "median_percentile": np.median(pct[k]),
                 "hit@10": np.mean(rk <= 10), "hit@50": np.mean(rk <= 50),
                 "hit@100": np.mean(rk <= 100), "MRR": np.mean(1 / rk)})
# t10 result: every ranker beats random (hit@50 1.5%)
# Conclusion: there is signal, but plain similarity will not be enough -> steps 5-6.
res = pd.DataFrame(rows)
res.round(4).to_csv(C.TAB_DIR / "t10_prelim_ranking_check.csv", index=False)

# fig09: cumulative share of events vs percentile rank. A curve above the dashed diagonal means the ranker beats random.
fig, ax = plt.subplots(figsize=(6.2, 3.2))
cols = [S.TEXT2, S.CATEGORICAL[3], S.BLUE, S.ORANGE]
for (k, p), c in zip(pct.items(), cols):
    if k.startswith("Random"):
        ax.plot([0, 1], [0, 1], color=c, lw=1.2, ls="--", label=k)
        continue
    x = np.sort(p)
    ax.plot(x, np.arange(1, len(x) + 1) / len(x), color=c, label=k)
ax.set_xlabel("Percentile rank of the actual replacement in the pool (0 = top)")
ax.set_ylabel("Share of events")
ax.set_title("Preliminary check: every ranker beats chance, but the top of the list is hard", loc="left")
ax.legend(loc="lower right")
fig.savefig(C.FIG_DIR / "fig09_prelim_rank_cdf.png")

# Console summary used for quick checks.
print(res.round(3).to_string(index=False))

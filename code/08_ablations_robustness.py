"""
Step 8 - Ablations, robustness checks and error analysis (all on the test windows,
with hyper-parameters fixed to those selected on validation in steps 5-6; nothing
here is used to choose a model).

 A. Feature-group ablation for the learned rankers (logistic regression, gradient
    boosting): which information drives the ranking - style, quality/age/cost, or
    club/league context?
 B. A hand-written context rule (no learning) as an extra baseline.
 C. Breakdown by replacement route (internal/external), position group and window.
 D. Restricted "affordable" pool: candidates worth <= 1.5x the club's most valuable
    starter (own players always kept).
 E. Error analysis: how hits (rank <= 50) differ from misses (rank > 500).
 F. Learning curve of gradient boosting vs number of trees (course boosting demo).


Input : data/processed/players_all.pkl, events.csv, outputs/tables/t13_pairwise_tuning.csv
Output: outputs/tables/t17-t21, outputs/figures/fig13-fig15
Run   : python code/08_ablations_robustness.py     (~10 min)

AI Acknowledgement: Code written with Claude (Anthropic) based on design decisions I made or approved; I reviewed, ran and reproduced all results.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ast
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import common as K
import config as C
import plot_style as S

warnings.filterwarnings("ignore")
S.apply()

# Same data, scaler (fit on training seasons only) and candidate pools as steps 5-6.
P, E = K.load()
scaler = K.fit_style_scaler(P)
ALL_W = C.TRAIN_WINDOWS + C.VAL_WINDOWS + C.TEST_WINDOWS
pools = K.build_pools(P, ALL_W, scaler)
ev_tr = K.events_for(E, pools, C.TRAIN_WINDOWS + C.VAL_WINDOWS)   # refit data, as in step 6
ev_val = K.events_for(E, pools, C.VAL_WINDOWS)
ev_te = K.events_for(E, pools, C.TEST_WINDOWS)

# Re-use the hyper-parameters selected on validation in step 6 (no new tuning here).
tuning = pd.read_csv(C.TAB_DIR / "t13_pairwise_tuning.csv")
best = {m: ast.literal_eval(g.sort_values("MRR").params.iloc[-1]) for m, g in tuning.groupby("method")}


NF = len(K.PAIR_FEATURE_NAMES)
idx = {n: i for i, n in enumerate(K.PAIR_FEATURE_NAMES)}
G_STYLE = K.STYLE_IDX
G_QUAL = [idx[n] for n in ["overall_diff", "abs_overall_diff", "age_diff", "value_vs_club_max", "cand_age"]]
G_CTX = [idx[n] for n in ["same_club", "same_league"]]
GROUPS = {"Style only": G_STYLE, "Quality/age/cost only": G_QUAL, "Context only (same club/league)": G_CTX,
          "Style + quality": G_STYLE + G_QUAL, "Quality + context": G_QUAL + G_CTX,
          "All features": list(range(NF))}


# Training pairs: 1 real replacement + 50 random negatives per event (same as step 6).
def sample_pairs(events, seed):
    r = np.random.default_rng(seed)
    X, y = [], []
    for ev in events.itertuples():
        pl = pools[ev.window_t]
        cand = pl.candidates(ev)
        tgt = pl.pos[ev.replacement_id]
        negs = r.choice(cand[cand != tgt], size=C.NEG_PER_EVENT, replace=False)
        X.append(K.pair_features(pl, ev, np.concatenate([[tgt], negs])))
        y.append(np.r_[1, np.zeros(len(negs))])
    return np.vstack(X), np.concatenate(y)


# Ranks the real replacement for every event with any scoring function (higher = better).
def rank_all(scorer, events, cols=None, restrict=False):
    """scorer(X) -> higher = better. Returns per-event dataframe of ranks."""
    out = []
    for ev in events.itertuples():
        pl = pools[ev.window_t]
        cand = pl.candidates(ev)
        tgt = pl.pos[ev.replacement_id]
        if restrict:
            cmax = pl.club_max_logv.get(ev.club_team_id, np.inf)
            own = (pl.club[cand] == ev.club_team_id) | (pl.loaned_from[cand] == ev.club_name)
            cand = cand[(pl.logv[cand] <= cmax + np.log10(1.5)) | own]
            if tgt not in set(cand):
                out.append({"in_pool": False, "rank": np.nan, "pool_size": len(cand)})
                continue
        X = K.pair_features(pl, ev, cand)
        s = scorer(X if cols is None else X[:, cols], pl, ev, cand)
        out.append({"in_pool": True, "rank": K.rank_of(s, cand, tgt, True), "pool_size": len(cand)})
    return pd.DataFrame(out)

# Ranking metrics over the events where the real replacement is in the pool, plus coverage.
def summ(df, name):
    d = df[df.in_pool]
    row = K.summarize(d["rank"], d.pool_size, name)
    row["coverage"] = df.in_pool.mean()
    return row

# Training pairs from 2015-19 (train + validation, as in step 6's final refit).
Xtr, ytr = sample_pairs(ev_tr, C.SEED)
make_lr = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, solver="liblinear",
                                                                     **best["logistic_regression"]))
make_gb = lambda: GradientBoostingClassifier(random_state=C.SEED, **best["gradient_boosting"])


def model_scorer(m):
    return lambda X, pl, ev, cand: m.predict_proba(X)[:, 1]

 # kNN on scaled style (higher = closer)
def knn_scorer(X, pl, ev, cand):           
    d = pl.pos[ev.departed_id]
    return -np.linalg.norm(pl.Z[cand] - pl.Z[d], axis=1)


# A. feature-group ablation: one model per feature group, evaluated on the test events
abl, fitted = [], {}
for gname, cols in GROUPS.items():
    for mname, make in [("Logistic regression", make_lr), ("Gradient boosting", make_gb)]:
        m = make().fit(Xtr[:, cols], ytr)
        fitted[(gname, mname)] = (m, cols)
        res = rank_all(model_scorer(m), ev_te, cols)
        row = summ(res, mname)
        row["features"] = gname
        abl.append(row)
        print(f"A  {gname:34s} {mname:20s} MRR={row['MRR']:.4f} hit@50={row['hit@50']:.3f}", flush=True)
A = pd.DataFrame(abl)
A.round(4).to_csv(C.TAB_DIR / "t17_feature_ablation.csv", index=False)

# B. Hand-written rule, no learning: own club first, then same league, then closest rating.
def rule_scorer(X, pl, ev, cand):
    return 2 * X[:, idx["same_club"]] + X[:, idx["same_league"]] - X[:, idx["abs_overall_diff"]] / 100


rule = summ(rank_all(rule_scorer, ev_te), "Rule: same club > same league > closest rating")
print("B ", {k: round(v, 4) for k, v in rule.items() if k in ("MRR", "hit@50")})

# C. Per-event ranks of gradient boosting (all features) and style kNN, then results split by internal/external replacement, position group and test year.
gb_full, cols_full = fitted[("All features", "Gradient boosting")]
res_gb = pd.concat([ev_te[["window_t", "position_group", "internal", "route", "league_name", "club_name",
                           "departed_name", "replacement_name", "departed_overall", "repl_overall_t",
                           "departed_age", "repl_age_t", "repl_league_t", "departed_value_eur",
                           "repl_value_eur_t"]].reset_index(drop=True),
                    rank_all(model_scorer(gb_full), ev_te, cols_full)], axis=1)
res_knn = rank_all(knn_scorer, ev_te)
res_gb["rank_knn"] = res_knn["rank"].values
res_gb.to_csv(C.PROC_DIR / "test_event_ranks_gb_knn.csv", index=False)

brk = []
for col in ["internal", "position_group", "window_t"]:
    for val, g in res_gb.groupby(col):
        brk.append({"breakdown": col, "value": val, "events": len(g),
                    "GB_hit@50": (g["rank"] <= 50).mean(), "GB_MRR": (1 / g["rank"]).mean(),
                    "kNN_hit@50": (g.rank_knn <= 50).mean(), "kNN_MRR": (1 / g.rank_knn).mean()})
B = pd.DataFrame(brk)
B.round(4).to_csv(C.TAB_DIR / "t18_breakdowns.csv", index=False)

# D. Affordable pool vs full pool for kNN, gradient boosting and logistic regression.
rp = []
for name, sc, cols in [("kNN (scaled style)", knn_scorer, None), ("Gradient boosting (all features)", model_scorer(gb_full), cols_full),
                       ("Logistic regression (all features)", model_scorer(fitted[("All features", "Logistic regression")][0]), cols_full)]:
    for restrict in [False, True]:
        row = summ(rank_all(sc, ev_te, cols, restrict), name)
        row["pool"] = "affordable (<=1.5x club's top value)" if restrict else "full"
        row["median_pool_size"] = np.nan
        rp.append(row)
D = pd.DataFrame(rp)
pool_sz = rank_all(knn_scorer, ev_te, None, True)
D.loc[D.pool.str.startswith("aff"), "median_pool_size"] = pool_sz.pool_size.median()
D.loc[D.pool.eq("full"), "median_pool_size"] = res_knn.pool_size.median()
D.round(4).to_csv(C.TAB_DIR / "t19_restricted_pool.csv", index=False)
print(D[["method", "pool", "coverage", "hit@50", "MRR", "median_pool_size"]].round(3).to_string(index=False))

# E. Error analysis: compare hits (rank <= 50) with bad misses (rank > 500).
res_gb["outcome"] = np.where(res_gb["rank"] <= 50, "hit (rank <= 50)",
                             np.where(res_gb["rank"] > 500, "miss (rank > 500)", "middle"))
res_gb["overall_gap"] = res_gb.repl_overall_t - res_gb.departed_overall
res_gb["age_gap"] = res_gb.repl_age_t - res_gb.departed_age
res_gb["changed_league"] = res_gb.repl_league_t != res_gb.league_name
err = res_gb[res_gb.outcome != "middle"].groupby("outcome").agg(
    events=("rank", "size"), internal_share=("internal", "mean"), changed_league_share=("changed_league", "mean"),
    median_overall_gap=("overall_gap", "median"), median_age_gap=("age_gap", "median"),
    median_departed_overall=("departed_overall", "median"))
err.round(3).to_csv(C.TAB_DIR / "t20_error_analysis.csv")
print(err.round(3).to_string())
worst = res_gb[res_gb.outcome.str.startswith("miss")].sort_values("departed_overall", ascending=False).head(12)
worst[["window_t", "club_name", "departed_name", "replacement_name", "route", "repl_league_t",
       "departed_overall", "repl_overall_t", "rank"]].to_csv(C.TAB_DIR / "t21_example_misses.csv", index=False)

# F. Overfitting check 
Xv, yv = sample_pairs(ev_val, C.SEED + 1)
Xt_only, yt_only = sample_pairs(K.events_for(E, pools, C.TRAIN_WINDOWS), C.SEED)
gb_curve = GradientBoostingClassifier(random_state=C.SEED, n_estimators=300,
                                      max_depth=best["gradient_boosting"]["max_depth"],
                                      learning_rate=best["gradient_boosting"]["learning_rate"]).fit(Xt_only, yt_only)
tr_auc = [roc_auc_score(yt_only, p[:, 1]) for p in gb_curve.staged_predict_proba(Xt_only)]
va_auc = [roc_auc_score(yv, p[:, 1]) for p in gb_curve.staged_predict_proba(Xv)]

# Figures
# fig13 (Fig 5): hit@50 per feature group, with the rule as a dashed line.
fig, ax = plt.subplots(figsize=(6.4, 3.4))
order = list(GROUPS)
y = np.arange(len(order))
for off, (mname, col) in zip([-0.2, 0.2], [("Logistic regression", S.BLUE), ("Gradient boosting", S.ORANGE)]):
    v = [A[(A.features == g) & (A.method == mname)]["hit@50"].iloc[0] * 100 for g in order]
    ax.barh(y + off, v, 0.38, color=col, label=mname)
    for yi, vi in zip(y + off, v):
        ax.text(vi + 0.8, yi, f"{vi:.0f}%", va="center", fontsize=7)
ax.axvline(rule["hit@50"] * 100, color=S.TEXT2, ls="--", lw=1)
ax.text(rule["hit@50"] * 100 + 0.8, -0.85, f"hand-written rule {rule['hit@50']:.0%}", fontsize=7, color=S.TEXT2)
ax.set_yticks(y, order)
ax.invert_yaxis()
ax.set_xlabel("Test hit@50 (%)")
ax.set_title("Feature-group ablation: what the learned rankers rely on", loc="left")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
ax.grid(axis="y", visible=False)
fig.savefig(C.FIG_DIR / "fig13_feature_ablation.png"); plt.close(fig)

# fig14 (report Figure 6): kNN vs gradient boosting by replacement route and position group.
fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9), gridspec_kw={"width_ratios": [1, 2.4]})
bi = B[B.breakdown == "internal"].copy()
bi["value"] = bi.value.map({True: "Internal", False: "External", 1: "Internal", 0: "External"})
x = np.arange(len(bi))
axes[0].bar(x - 0.2, bi["kNN_hit@50"] * 100, 0.38, color=S.BLUE, label="kNN (style)")
axes[0].bar(x + 0.2, bi["GB_hit@50"] * 100, 0.38, color=S.ORANGE, label="Gradient boosting")
axes[0].set_xticks(x, [f"{v}\n(n={n})" for v, n in zip(bi.value, bi.events)])
axes[0].set_ylabel("Test hit@50 (%)"); axes[0].set_title("By replacement route", loc="left")
axes[0].grid(axis="x", visible=False)
bp = B[B.breakdown == "position_group"].set_index("value").reindex([g for g in C.GROUP_ORDER if g != "GK"]).reset_index()
x = np.arange(len(bp))
axes[1].bar(x - 0.2, bp["kNN_hit@50"] * 100, 0.38, color=S.BLUE, label="kNN (style)")
axes[1].bar(x + 0.2, bp["GB_hit@50"] * 100, 0.38, color=S.ORANGE, label="Gradient boosting")
axes[1].set_xticks(x, [f"{v}\n(n={n})" for v, n in zip(bp.value, bp.events)])
axes[1].set_title("By position group", loc="left"); axes[1].legend(loc="upper right", fontsize=7)
axes[1].grid(axis="x", visible=False)
fig.tight_layout(); fig.savefig(C.FIG_DIR / "fig14_breakdowns.png"); plt.close(fig)

# fig15 (report Figure 4): training vs validation AUC as trees are added.
fig, ax = plt.subplots(figsize=(6.2, 2.8))
ax.plot(range(1, len(tr_auc) + 1), tr_auc, color=S.BLUE, label="Training pairs (2015-18)")
ax.plot(range(1, len(va_auc) + 1), va_auc, color=S.ORANGE, label="Validation pairs (2019)")
ax.axvline(best["gradient_boosting"]["n_estimators"], color=S.TEXT2, ls="--", lw=1)
ax.text(best["gradient_boosting"]["n_estimators"] + 4, min(va_auc) + 0.002, "selected", fontsize=7, color=S.TEXT2)
ax.set_xlabel("Number of boosting stages (trees)"); ax.set_ylabel("Pair-level ROC-AUC")
ax.set_title("Gradient boosting: training vs validation as trees are added", loc="left")
ax.legend(loc="lower right")
fig.savefig(C.FIG_DIR / "fig15_boosting_curve.png"); plt.close(fig)
print("done")

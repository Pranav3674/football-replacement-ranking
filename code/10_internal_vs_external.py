"""
Step 10 - Supporting analysis: will the club replace a departing starter from inside
(own squad / reserves / loan return) or outside? Binary classification on labelled events.

Features (all from season t): departed player's overall, age, log value; club squad depth
at the position (number of eligible own players, best own option's rating and its gap to
the departed player); club strength (mean starter rating, top player value); position
group and league (one-hot); league-average internal rate is NOT used (would leak labels).

Split: chronological as everywhere else (train 2015-18, validation 2019, test 2020-21).
Metrics follow the course evaluation demos: accuracy vs. a majority-class dummy,
precision, recall, F1, ROC-AUC, average precision, confusion matrix.

Input : data/processed/players_all.pkl, events.csv   (steps 1-2)
Output: outputs/tables/t24_internal_external_results.csv, outputs/figures/fig16_internal_external.png
Run   : python code/10_internal_vs_external.py

AI Acknowledgement: Code written with Claude (Anthropic) based on design decisions I made or saw in the course demos. All code was reviewed and run by me.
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
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

import common as K
import config as C
import plot_style as S

warnings.filterwarnings("ignore")
S.apply()
P, E = K.load()
# Labelled events only (a replacement was found); target y = 1 if internal, 0 if external.
ev = E[E.labelled].copy()
ev["y"] = ev.internal.astype(bool).astype(int)

# Squad-depth features, computed per transfer window from season t only.-
P["grp_list"] = P.eligible_groups.str.split("|")
feat = []
for t, evt in ev.groupby("window_t"):
    a = P[P.version == t]
    by_club = {c: g for c, g in a.groupby("club_team_id")}
    starters = a[a.is_starter]
    club_mean = starters.groupby("club_team_id").overall.mean()
    club_top = starters.groupby("club_team_id").value_eur.max()
    for r in evt.itertuples():
        g = by_club.get(r.club_team_id, a.iloc[:0])
        own = g[(g.sofifa_id != r.departed_id) & g.grp_list.apply(lambda s: r.position_group in s)]
        loaned_out = a[(a.club_loaned_from == r.club_name) & a.grp_list.apply(lambda s: r.position_group in s)]
        # Best own option's rating; 40 (the bottom of the rating scale) if the club has no other player at that position
        best = max(own.overall.max() if len(own) else 40, loaned_out.overall.max() if len(loaned_out) else 40)
        feat.append({"idx": r.Index, "n_own_options": len(own) + len(loaned_out), "best_own_overall": best,
                     "gap_to_best_own": r.departed_overall - best,
                     "club_mean_starter_overall": club_mean.get(r.club_team_id, np.nan),
                     "club_top_value_log": np.log10(club_top.get(r.club_team_id, 1e5) + 1e4)})
F = pd.DataFrame(feat).set_index("idx")
ev = ev.join(F)
ev["departed_value_log"] = np.log10(ev.departed_value_eur.fillna(0) + 1e4)
num = ["departed_overall", "departed_age", "departed_value_log", "n_own_options", "best_own_overall",
       "gap_to_best_own", "club_mean_starter_overall", "club_top_value_log"]

# Feature matrix: 8 numeric features + one-hot position group and league.
X = pd.concat([ev[num], pd.get_dummies(ev.position_group, prefix="grp"),
               pd.get_dummies(ev.league_name, prefix="lg")], axis=1).astype(float).fillna(0)
y = ev.y.values
# Chronological split masks (train 2015-18, validation 2019, test 2020-21).
tr, va, te = (ev.window_t.isin(w).values for w in (C.TRAIN_WINDOWS, C.VAL_WINDOWS, C.TEST_WINDOWS))
print(f"Events: train {tr.sum()}, val {va.sum()}, test {te.sum()}; internal share train {y[tr].mean():.2f}")

# Models and grids. The dummy always predicts the majority class (external), as in the Evaluation demo
MODELS = {
    "Majority-class dummy": (lambda p: DummyClassifier(strategy="most_frequent"), {}),
    "Logistic regression": (lambda p: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, solver="liblinear", **p)),
                            {"C": [0.001, 0.01, 0.1, 1, 10, 100], "penalty": ["l1", "l2"]}),
    "Decision tree": (lambda p: DecisionTreeClassifier(random_state=C.SEED, **p), {"max_depth": [2, 3, 5, 8], "min_samples_leaf": [10, 50]}),
    "Random forest": (lambda p: RandomForestClassifier(random_state=C.SEED, n_jobs=-1, **p),
                      {"n_estimators": [200], "max_depth": [4, 8, None], "min_samples_leaf": [5, 20]}),
    "Gradient boosting": (lambda p: GradientBoostingClassifier(random_state=C.SEED, **p),
                          {"n_estimators": [100, 200], "max_depth": [2, 3], "learning_rate": [0.05, 0.1]}),
}
# Grid search on validation ROC-AUC, refit on train + validation, setting the probability threshold to 0.5.
rows, fitted = [], {}
for name, (make, grid) in MODELS.items():
    best = None
    for p in ParameterGrid(grid):
        m = make(p).fit(X[tr], y[tr])
        s = m.predict_proba(X[va])[:, 1]
        auc = roc_auc_score(y[va], s) if len(set(s)) > 1 else 0.5
        if best is None or auc > best[0]:
            best = (auc, p)
    m = make(best[1]).fit(X[tr | va], y[tr | va])          # refit on train+val
    s = m.predict_proba(X[te])[:, 1]
    pred = (s >= 0.5).astype(int)
    fitted[name] = (m, pred)
    rows.append({"model": name, "params": str(best[1]), "val_ROC_AUC": best[0],
                 "test_accuracy": accuracy_score(y[te], pred), "test_precision": precision_score(y[te], pred, zero_division=0),
                 "test_recall": recall_score(y[te], pred), "test_F1": f1_score(y[te], pred),
                 "test_ROC_AUC": roc_auc_score(y[te], s) if len(set(s)) > 1 else 0.5,
                 "test_avg_precision": average_precision_score(y[te], s)})
# t24 results
T = pd.DataFrame(rows)
T.round(4).to_csv(C.TAB_DIR / "t24_internal_external_results.csv", index=False)
print(T.drop(columns="params").round(3).to_string(index=False))

best_name = T.iloc[1:].sort_values("test_ROC_AUC").model.iloc[-1]
lr = fitted["Logistic regression"][0][-1]
coef = pd.Series(lr.coef_.ravel(), index=X.columns)
coef[num].sort_values().round(3).to_csv(C.TAB_DIR / "t25_internal_external_lr_coefs.csv")
print("\nLR standardized coefficients (numeric features):\n", coef[num].sort_values().round(3).to_string())

# fig16 (report Figure 7): test confusion matrix (as in the Evaluation demos) and the logistic regression coefficients.
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1, 1.5]})
cm = confusion_matrix(y[te], fitted[best_name][1])
axes[0].imshow(cm, cmap="Blues")
for (i, j), v in np.ndenumerate(cm):
    axes[0].text(j, i, f"{v}", ha="center", va="center", color="white" if v > cm.max() / 2 else S.TEXT, fontsize=10)
axes[0].set_xticks([0, 1], ["External", "Internal"]); axes[0].set_yticks([0, 1], ["External", "Internal"])
axes[0].set_xlabel("Predicted"); axes[0].set_ylabel("Actual"); axes[0].grid(False)
axes[0].set_title(f"{best_name}: test confusion matrix", loc="left", fontsize=9)
c = coef[num].sort_values()
axes[1].barh(range(len(c)), c.values, color=[S.ORANGE if v > 0 else S.BLUE for v in c.values], height=0.6)
axes[1].set_yticks(range(len(c)), [n.replace("_", " ") for n in c.index], fontsize=7)
axes[1].axvline(0, color=S.AXIS, lw=1)
axes[1].set_xlabel("Standardized coefficient (+ = more likely internal)")
axes[1].set_title("Logistic regression: what predicts an internal replacement", loc="left", fontsize=9)
axes[1].grid(axis="y", visible=False)
fig.tight_layout(); fig.savefig(C.FIG_DIR / "fig16_internal_external.png")

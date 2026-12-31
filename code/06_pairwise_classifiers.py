"""
Step 6 - Learned similarity: classifiers on (departed player, candidate) pairs.

Training data: for every training event (summers 2015-2018) the pair
(departed, actual replacement) is a positive; NEG_PER_EVENT randomly sampled
candidates from the same pool are negatives (negative sampling: using all ~3,400
candidates per event would give ~10M rows with a 1:3400 imbalance).

Each classifier outputs a score for every candidate; candidates are ranked by score.
Hyper-parameters: grid search (same grids/logic as the course GridSearchCV demo),
but the selection metric is MRR on full candidate pools of the validation window
(summer 2019) instead of k-fold accuracy, because (a) seasons must not be shuffled
and (b) the task is ranking. The selected model is refit on train+validation pairs
and evaluated once on the test windows (2020-21).

Input : data/processed/players_all.pkl, data/processed/events.csv   (steps 1-2)
Output: data/processed/ranks_pairwise.csv, outputs/tables/t13_pairwise_tuning.csv,
        outputs/tables/t14_pair_level_metrics.csv, outputs/tables/t15_feature_importance.csv
Run   : python code/06_pairwise_classifiers.py      

I Acknowledgement: Code written with Claude (Anthropic) based on design decisions I made or approved; I reviewed, ran and reproduced all results.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import ParameterGrid
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

import common as K #shared candidate pools, pair features, ranking and metrics
import config as C

warnings.filterwarnings("ignore")
rng = np.random.default_rng(C.SEED)


# Load data, fit the scaler on training seasons only, build the candidate pools and the train (2,827), validation (787) and test (1,328) events.
P, E = K.load()
scaler = K.fit_style_scaler(P)
ALL_W = C.TRAIN_WINDOWS + C.VAL_WINDOWS + C.TEST_WINDOWS
pools = K.build_pools(P, ALL_W, scaler)
ev_train = K.events_for(E, pools, C.TRAIN_WINDOWS)
ev_val = K.events_for(E, pools, C.VAL_WINDOWS)
ev_test = K.events_for(E, pools, C.TEST_WINDOWS)
ev_val_tune = ev_val.sample(n=min(400, len(ev_val)), random_state=C.SEED)  # speeds up the grid search


# Builds the training rows: per event, 1 positive (the real replacement) + 50 random negatives from the same pool. 
def sample_pairs(events, neg=C.NEG_PER_EVENT, seed=C.SEED):
    r = np.random.default_rng(seed)
    X, y, g = [], [], []
    for i, ev in enumerate(events.itertuples()):
        pl = pools[ev.window_t]
        cand = pl.candidates(ev)
        tgt = pl.pos[ev.replacement_id]
        negs = r.choice(cand[cand != tgt], size=min(neg, len(cand) - 1), replace=False)
        idx = np.concatenate([[tgt], negs])
        X.append(K.pair_features(pl, ev, idx))
        y.append(np.r_[1, np.zeros(len(negs))])
        g.append(np.full(len(idx), i))
    return np.vstack(X), np.concatenate(y), np.concatenate(g)

# The ranking score of a candidate = the model's predicted probability of being the replacement
def score_model(model):
    if hasattr(model, "predict_proba"):
        return lambda X: model.predict_proba(X)[:, 1]
    return model.decision_function

# Scores every candidate of each event (no sampling here) and records the rank of the real replacement 
def rank_events(model, events, cols=None):
    f = score_model(model)
    ranks, sizes = [], []
    for ev in events.itertuples():
        pl = pools[ev.window_t]
        cand = pl.candidates(ev)
        X = K.pair_features(pl, ev, cand)
        if cols is not None:
            X = X[:, cols]
        ranks.append(K.rank_of(f(X), cand, pl.pos[ev.replacement_id], higher_better=True))
        sizes.append(len(cand))
    return np.array(ranks), np.array(sizes)


# 8 Model families and grids 
# Selected values (report Table 2): LR C=0.1 L1; NB 1e-3; SVM C=0.1; tree depth 12, leaf 100;
# RF 100 trees depth 14; AdaBoost 200, lr 0.5; GB 100 trees depth 2; MLP (64,32) tanh 1e-4.
MODELS = {
    "logistic_regression": (lambda p: make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, solver="liblinear", **p)),
                            {"C": [0.001, 0.01, 0.1, 1, 10, 100, 1000], "penalty": ["l1", "l2"]}),
    "naive_bayes": (lambda p: GaussianNB(**p), {"var_smoothing": [1e-9, 1e-7, 1e-5, 1e-3]}),
    "linear_svm": (lambda p: make_pipeline(StandardScaler(), LinearSVC(dual=False, max_iter=5000, **p)),
                   {"C": [0.001, 0.01, 0.1, 1, 10]}),
    "decision_tree": (lambda p: DecisionTreeClassifier(random_state=C.SEED, **p),
                      {"max_depth": [3, 5, 8, 12], "min_samples_leaf": [20, 100]}),
    "random_forest": (lambda p: RandomForestClassifier(random_state=C.SEED, n_jobs=-1, **p),
                      {"n_estimators": [100, 300], "max_depth": [8, 14], "min_samples_leaf": [20]}),
    "adaboost": (lambda p: AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1),
                                              random_state=C.SEED, **p),
                 {"n_estimators": [50, 100, 200], "learning_rate": [0.5, 1.0]}),
    "gradient_boosting": (lambda p: GradientBoostingClassifier(random_state=C.SEED, **p),
                          {"n_estimators": [100, 200], "max_depth": [2, 3], "learning_rate": [0.1]}),
    "mlp": (lambda p: make_pipeline(StandardScaler(), MLPClassifier(early_stopping=True, max_iter=300,
                                                                    random_state=C.SEED, **p)),
            {"hidden_layer_sizes": [(32,), (64, 32)], "alpha": [1e-4, 1e-2], "activation": ["relu", "tanh"]}),
}


def main():
    Xtr, ytr, _ = sample_pairs(ev_train)
    Xva, yva, _ = sample_pairs(ev_val, seed=C.SEED + 1)
    print(f"Training pairs: {len(Xtr):,} ({int(ytr.sum())} positives); "
          f"val events {len(ev_val)} (tuning on {len(ev_val_tune)}); test events {len(ev_test)}")

    # Grid search: fit on training pairs, rank the validation events, keep the best MRR.
    # Same logic as GridSearchCV in the LR tuning demo, with 2019 as one validation fold.
    tuning, selected = [], {}
    for name, (make, grid) in MODELS.items():
        best = None
        for params in ParameterGrid(grid):
            t0 = time.time()
            m = make(params).fit(Xtr, ytr)
            r, n = rank_events(m, ev_val_tune)
            row = K.summarize(r, n, name)
            row["params"] = str(params)
            row["fit_and_score_sec"] = round(time.time() - t0, 1)
            tuning.append(row)
            print(f"  {name:20s} {str(params):70s} val MRR={row['MRR']:.4f} hit@50={row['hit@50']:.3f} "
                  f"({row['fit_and_score_sec']}s)", flush=True)
            if best is None or row["MRR"] > best[0]:
                best = (row["MRR"], params)
        selected[name] = best[1]
    pd.DataFrame(tuning).round(4).to_csv(C.TAB_DIR / "t13_pairwise_tuning.csv", index=False)

    # Final models: refit each selected configuration on train + validation pairs, then evaluate ONCE on the test windows (2020-21).
    Xall, yall = np.vstack([Xtr, Xva]), np.concatenate([ytr, yva])
    Xte, yte, _ = sample_pairs(ev_test, seed=C.SEED + 2)
    rows, pair_rows, imp = [], [], {}
    for name, params in selected.items():
        t0 = time.time()
        m = MODELS[name][0](params).fit(Xall, yall)

        s = score_model(m)(Xte)
        pair_rows.append({"method": name, "params": str(params),
                          "pair_ROC_AUC": roc_auc_score(yte, s), "pair_avg_precision": average_precision_score(yte, s)})
        # Ranking metrics on the FULL candidate pool of every test event
        r, n = rank_events(m, ev_test)
        for ev, rk, sz in zip(ev_test.itertuples(), r, n):
            rows.append({"split": "test", "method": name, "config": str(params), "window_t": ev.window_t,
                         "club_team_id": ev.club_team_id, "departed_id": ev.departed_id,
                         "rank": rk, "pool_size": sz})
        # Feature importance (trees/ensembles) or standardized coefficients (LR), for interpretation
        est = m[-1] if hasattr(m, "steps") else m
        if hasattr(est, "feature_importances_"):
            imp[name] = est.feature_importances_
        elif name == "logistic_regression":
            imp[name] = est.coef_.ravel()           # standardized coefficients
        print(f"  TEST {name:20s} MRR={K.summarize(r, n, name)['MRR']:.4f} "
              f"hit@50={np.mean(r <= 50):.3f} ({time.time() - t0:.0f}s)", flush=True)

        
    # Save results. Step 7 combines ranks_pairwise.csv with step 5's ranks into the main table.
    pd.DataFrame(rows).to_csv(C.PROC_DIR / "ranks_pairwise.csv", index=False)
    pd.DataFrame(pair_rows).round(4).to_csv(C.TAB_DIR / "t14_pair_level_metrics.csv", index=False)
    pd.DataFrame(imp, index=K.PAIR_FEATURE_NAMES).round(4).to_csv(C.TAB_DIR / "t15_feature_importance.csv")
    print("Selected:", selected)


if __name__ == "__main__":
    main()

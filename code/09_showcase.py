"""
Step 9 - Showcase: suggested replacements, checked against what clubs really did.

Part 1 - Forward check (summer 2022, AFTER the data ends). Using only FIFA 22 data,
         rank candidates for 7 real departures and report where the player the club
         actually signed (from public transfer records, e.g. Transfermarkt) lands.
Part 2 - Historical case: Neymar leaving Barcelona (summer 2017). The learned model is
         refit WITHOUT the 2017 window so the case is not in its training data.

For every case three suggestion lists are produced:
  * Style twins    : kNN on standardized style attributes (cosine), no context
  * Most likely    : gradient boosting with all pair features (selected in step 6),
                     refit on all labelled windows 2015-2021 (test evaluation is complete)
  * Most likely external : the same model, players already at the club removed
  * Value pick     : closest style twins with market value <= 50% of the departed
                     player's value and age <= 25

Input : data/processed/players_all.pkl, events.csv, outputs/tables/t13_pairwise_tuning.csv
Output: outputs/tables/t22_showcase_ranks.csv, t23_showcase_suggestions.csv
Run   : python code/09_showcase.py    (~3 min)

AI Acknowledgement: Code written with Claude (Anthropic) based on design decisions I made or approved; I reviewed, ran and reproduced all results. 
The lists and cases were chosen by me as part of the showcase, I created the list from Transfermarket's most expensive summer 2022 transfers and the Neymar case is a well-known historical/personal example. 
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ast
import types
import warnings

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.ensemble import GradientBoostingClassifier

import common as K
import config as C

warnings.filterwarnings("ignore")

# The 7 summer-2022 cases: (label, departed player's sofifa_id, real replacement id(s), position group(s) for the candidate pool).
# Two cases are cross-position (a winger replaced by a striker and vice versa), so their pool combines both groups.
CASES_2022 = [
    ("Mané leaves Liverpool", 208722, [253072], ["W", "ST"]),           # -> Darwin Núñez (striker: pool widened)
    ("Casemiro leaves Real Madrid", 200145, [241637], ["DM"]),         # -> Tchouaméni
    ("De Ligt leaves Juventus", 235243, [239580], ["CB"]),             # -> Bremer
    ("Süle leaves Bayern", 212190, [235243], ["CB"]),                  # -> De Ligt
    ("Haaland leaves Dortmund", 239085, [205693], ["ST"]),             # -> Haller
    ("Rüdiger leaves Chelsea", 205452, [201024, 248695], ["CB"]),      # -> Koulibaly, W. Fofana
    ("Lewandowski leaves Bayern", 188545, [208722], ["ST", "W"]),      # -> Mané (winger: pool widened)
]
NEYMAR = ("Neymar leaves Barcelona (2017)", 190871, [None], ["W"])     # replacement taken from events

# Same data and scaler (fit on training seasons) as before; gradient boosting uses the
# settings selected on validation in step 6 (100 trees, depth 2, learning rate 0.1).
P, E = K.load()
scaler = K.fit_style_scaler(P)
tuning = pd.read_csv(C.TAB_DIR / "t13_pairwise_tuning.csv")
gb_params = ast.literal_eval(tuning[tuning.method == "gradient_boosting"].sort_values("MRR").params.iloc[-1])

# Training pairs: 1 real replacement + 50 random negatives per event (same as step 6).
def sample_pairs(pools, events, seed=C.SEED):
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


def fit_gb(windows):
    pools = K.build_pools(P, windows, scaler)
    ev = K.events_for(E, pools, windows)
    X, y = sample_pairs(pools, ev)
    return GradientBoostingClassifier(random_state=C.SEED, **gb_params).fit(X, y)

# Runs one case: builds the candidate pool, scores every candidate with style kNN and with gradient boosting, records the rank of the real signing(s), and builds the suggestion lists.
def run_case(label, dep_id, repl_ids, groups, pl, gb):
    d = pl.pos[dep_id]
    row = pl.df.iloc[d]
    # A minimal "event" with the fields the pair features need
    ev = types.SimpleNamespace(departed_id=dep_id, club_team_id=row.club_team_id, club_name=row.club_name,
                               league_name=row.league_name, position_group=groups[0])
    # Candidates: everyone listed at the case's position group(s), minus the departed player
    mask = np.zeros(len(pl.df), bool)
    for g in groups:
        mask |= pl.mask[g]
    mask[d] = False
    cand = np.where(mask)[0]
    knn = -cdist(pl.Z[d:d + 1], pl.Z[cand], metric="cosine").ravel()        # higher = more similar
    gbs = gb.predict_proba(K.pair_features(pl, ev, cand))[:, 1]
    out_rank = []
    for rid in repl_ids:
        if rid in pl.pos and pl.pos[rid] in set(cand):
            t = pl.pos[rid]
            out_rank.append({"case": label, "departed": row.short_name, "club": row.club_name,
                             "real_replacement": pl.df.iloc[t].short_name,
                             "replacement_club_t": pl.df.iloc[t].club_name,
                             "rank_style_knn": K.rank_of(knn, cand, t, True),
                             "rank_gradient_boosting": K.rank_of(gbs, cand, t, True),
                             "pool_size": len(cand)})
    # Suggestion lists: top 5 style twins and top 5 most likely (GB)
    sugg = []
    info = pl.df.iloc[cand][["short_name", "club_name", "league_name", "age", "overall", "value_eur"]].reset_index(drop=True)
    for kind, score in [("Style twin", knn), ("Most likely (GB)", gbs)]:
        top = np.argsort(-score)[:5]
        for rnk, j in enumerate(top, 1):
            sugg.append({"case": label, "list": kind, "rank": rnk, **info.iloc[j].to_dict()})
    # Most likely EXTERNAL: GB's list without the club's own players (incl. those on loan), since the "most likely" list is dominated by the club's own squad
    own = (pl.club[cand] == ev.club_team_id) | (pl.loaned_from[cand] == ev.club_name)
    ext_top = [j for j in np.argsort(-gbs) if not own[j]][:5]
    for rnk, j in enumerate(ext_top, 1):
        sugg.append({"case": label, "list": "Most likely external (GB)", "rank": rnk, **info.iloc[j].to_dict()})
    # Value pick: closest style twins worth at most half the departed player, aged 25 or unde
    vmask = (info.value_eur <= 0.5 * row.value_eur) & (info.age <= 25)
    vtop = [j for j in np.argsort(-knn) if vmask.iloc[j]][:3]
    for rnk, j in enumerate(vtop, 1):
        sugg.append({"case": label, "list": "Value pick (<=50% value, age<=25)", "rank": rnk, **info.iloc[j].to_dict()})
    return out_rank, sugg


def main():
    ranks, suggestions = [], []
    # Part 1: forward check with FIFA 22 data 
    gb_all = fit_gb(list(range(15, 22)))
    pl22 = K.Pool(P, 22, scaler)
    for case in CASES_2022:
        r, s = run_case(*case, pl22, gb_all)
        for x in r:
            x["part"] = "Forward check (summer 2022)"
        ranks += r
        suggestions += s

    # Part 2: Neymar 2017, model refit without the 2017 window (Leave one out)
    gb_no17 = fit_gb([w for w in range(15, 22) if w != 17])
    pl17 = K.Pool(P, 17, scaler)
    rep = E[(E.window_t == 17) & (E.departed_id == NEYMAR[1])].replacement_id.iloc[0]
    r, s = run_case(NEYMAR[0], NEYMAR[1], [int(rep)], NEYMAR[3], pl17, gb_no17)
    for x in r:
        x["part"] = "Historical case (leave-2017-out model)"
    ranks += r
    suggestions += s

    R = pd.DataFrame(ranks)
    S = pd.DataFrame(suggestions)
    R.to_csv(C.TAB_DIR / "t22_showcase_ranks.csv", index=False)
    S.to_csv(C.TAB_DIR / "t23_showcase_suggestions.csv", index=False)

    # Console summary used for quick checks: ranks, then each case's suggestion lists (name, club, age, overall rating, market value).
    pd.set_option("display.width", 220)
    print(R.to_string(index=False))
    print()
    for case, g in S.groupby("case", sort=False):
        print(f"\n== {case}")
        for lst, gg in g.groupby("list", sort=False):
            print(f"  {lst:34s}: " + "; ".join(f"{a} ({b}, {int(c)}y, {int(o)}, €{v/1e6:.1f}M)"
                                                for a, b, c, o, v in zip(gg.short_name, gg.club_name, gg.age, gg.overall, gg.value_eur)))


if __name__ == "__main__":
    main()

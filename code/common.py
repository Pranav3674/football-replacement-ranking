"""
Shared machinery for every ranking method, so all methods are evaluated under
identical conditions (same events, same candidate pools, same metrics).

Key objects
-----------
Pool    : for one window t, every OUTFIELD player in a pool league in FIFA t,
          with standardized style attributes and boolean masks per position group.
events  : evaluable outfield events of chosen windows, mapped to pool positions.
rank_of : position (1 = best) of the true replacement inside the candidate set,
          ties counted at their average position.

AI Acknowledgement: Code written with Claude (Anthropic) based on design decisions I made or approved; I reviewed, ran and reproduced all results.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

import config as C

# Reads the outputs of steps 1 and 2.
def load():
    P = pd.read_pickle(C.PROC_DIR / "players_all.pkl")
    E = pd.read_csv(C.PROC_DIR / "events.csv")
    return P, E

# Standardizes the 28 style attributes (mean 0, SD 1) using ONLY training-season players (2015-18)
# No information from the validation or test seasons leaks into the scaling
def fit_style_scaler(P: pd.DataFrame) -> StandardScaler:
    """Scaler fit on TRAINING seasons only (versions of the training windows)."""
    tr = P[P.version.isin(C.TRAIN_WINDOWS) & P.in_pool_league & P.primary_group.ne("GK")]
    return StandardScaler().fit(tr[C.STYLE_ATTRS].dropna())

# One season's candidate pool: every outfield player (no goalkeepers) in a pool league (>= 6 licensed clubs) in FIFA t.
class Pool:
    def __init__(self, P: pd.DataFrame, t: int, scaler: StandardScaler):
        df = P[(P.version == t) & P.in_pool_league & P.primary_group.ne("GK")]
        df = df.dropna(subset=C.STYLE_ATTRS).reset_index(drop=True)
        self.t, self.df = t, df
        self.raw = df[C.STYLE_ATTRS].to_numpy(float)
        self.Z = scaler.transform(df[C.STYLE_ATTRS])
        self.pos = {pid: i for i, pid in enumerate(df.sofifa_id)}
        groups = df.eligible_groups.str.split("|")
        self.mask = {g: groups.apply(lambda s, g=g: g in s).to_numpy() for g in C.GROUP_ORDER}
        self.overall = df.overall.to_numpy(float)
        self.age = df.age.to_numpy(float)
        self.logv = np.log10(df.value_eur.fillna(0).to_numpy(float) + 1e4)
        self.club = df.club_team_id.to_numpy()
        self.loaned_from = df.club_loaned_from.fillna("").to_numpy()
        self.league = df.league_name.fillna("").to_numpy()
        # most valuable starter per club (used for the affordability feature/filter)
        allp = P[P.version == t]
        self.club_max_logv = (np.log10(allp[allp.is_starter].groupby("club_team_id").value_eur.max() + 1e4)).to_dict()

    # Candidates for an event: everyone who can play the position group, minus the departed player.
    def candidates(self, ev) -> np.ndarray:
        m = self.mask[ev.position_group].copy()
        m[self.pos[ev.departed_id]] = False
        return np.where(m)[0]


# Builds one Pool per transfer window.
def build_pools(P, windows, scaler):
    return {t: Pool(P, t, scaler) for t in windows}

# The events a ranker is scored on: evaluable outfield events whose departed player and replacement are in the pool
# and whose replacement is eligible for the position group.
def events_for(E: pd.DataFrame, pools: dict, windows) -> pd.DataFrame:
    """Evaluable outfield events whose departed player and replacement are in the pool
    and whose replacement is eligible for the position group."""
    ev = E[E.window_t.isin(windows) & E.evaluable & E.position_group.ne("GK")].copy()
    keep = []
    for r in ev.itertuples():
        pl = pools[r.window_t]
        ok = (r.departed_id in pl.pos and r.replacement_id in pl.pos
              and pl.mask[r.position_group][pl.pos[r.replacement_id]])
        keep.append(ok)
    return ev[np.array(keep, dtype=bool)].reset_index(drop=True)

# Rank (1 = top of the list) of the real replacement among the candidates.
def rank_of(score: np.ndarray, cand: np.ndarray, target: int, higher_better: bool) -> float:
    s = -score if higher_better else score
    st = s[np.where(cand == target)[0][0]]
    return float((s < st).sum() + ((s == st).sum() + 1) / 2)

# Ranking metrics for one method over a set of events:
#   hit@k           = share of events with the real replacement in the top k (k = 10, 50, 100);
#                     with one correct answer per event this equals recall@k
#   median_rank     = typical position of the real replacement
#   MRR             = mean of 1/rank (rank 1 counts 1, rank 2 counts 0.5, rank 100 counts 0.01);
#                     the selection metric for tuning
#   mean_percentile = average rank / pool size (0 = top of the list, 0.5 = random)
def summarize(ranks, pool_sizes, name) -> dict:
    r = np.asarray(ranks, float)
    n = np.asarray(pool_sizes, float)
    out = {"method": name, "events": len(r)}
    for k in C.K_LIST:
        out[f"hit@{k}"] = np.mean(r <= k)
    out.update({"median_rank": np.median(r), "MRR": np.mean(1 / r),
                "mean_percentile": np.mean(r / n)})
    return out

# Exact expected metrics for a random ranking of a pool of size n
def random_summary(pool_sizes, name="Random (expected)") -> dict:
    n = np.asarray(pool_sizes, float)
    out = {"method": name, "events": len(n)}
    for k in C.K_LIST:
        out[f"hit@{k}"] = np.mean(np.minimum(k / n, 1))
    out.update({"median_rank": np.median((n + 1) / 2),
                "MRR": np.mean([np.log(m) + 0.5772 for m in n] / n),   # harmonic-number approx
                "mean_percentile": 0.5})
    return out

# The 35 features of a (departed player, candidate) pair, all from season t:
#   * 28 absolute differences in standardized style attributes  (style group)
#   * overall difference (signed and absolute), age difference, candidate's age, and the
#     candidate's log value minus the club's top starter's log value  (quality/age/cost group)
#   * same_club: candidate is at, or on loan from, the departing club; same_league  (context group)
# The context group is what step 8's ablation shows drives the learned models.
def pair_features(pl: Pool, ev, cand: np.ndarray) -> np.ndarray:
    """Features of (departed, candidate) pairs, all measured in season t.
    28 |style differences| + quality/age/cost differences + club/league context."""
    d = pl.pos[ev.departed_id]
    style = np.abs(pl.Z[cand] - pl.Z[d])
    od = pl.overall[cand] - pl.overall[d]
    agediff = pl.age[cand] - pl.age[d]
    club_max = pl.club_max_logv.get(ev.club_team_id, pl.logv[d])
    afford = pl.logv[cand] - club_max
    same_club = ((pl.club[cand] == ev.club_team_id) | (pl.loaned_from[cand] == ev.club_name)).astype(float)
    same_league = (pl.league[cand] == ev.league_name).astype(float)
    extra = np.column_stack([od, np.abs(od), agediff, afford, same_club, same_league, pl.age[cand]])
    return np.hstack([style, extra])

# Names of the 35 pair features, in the same order (used for feature-importance tables)
PAIR_FEATURE_NAMES = ([f"absdiff_{a}" for a in C.STYLE_ATTRS] +
                      ["overall_diff", "abs_overall_diff", "age_diff", "value_vs_club_max",
                       "same_club", "same_league", "cand_age"])
STYLE_IDX = list(range(len(C.STYLE_ATTRS)))

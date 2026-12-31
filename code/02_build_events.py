"""
Step 2 - Build replacement events (the project's ground truth).

This step creates a dataset that records "Player X was replaced by Player Y".
Consecutive FIFA versions are compared to identify departures and their replacements.  The output is a table of events, one row per departure.
Every evalutation in the project is based on this table.

Input: data/processed/players_all.pkl  (from Step 1)

Definitions (FIFA version t -> t+1, for t = 15..21):
  * Departure  : a player who is a STARTER (club_position not SUB/RES) at a club in
                 one of the 20 departure leagues in version t, and whose club in
                 version t+1 is different (or who is absent from version t+1).
                 Could be a transfer, loan, retirement or demotion through injury.
  * Unit       : the club's starters in the same POSITION GROUP (e.g. all CBs).
  * Newcomers  : starters in that group at the same club in t+1 who were NOT
                 starters in that group at the club in t (new signings, promoted
                 reserves/subs, players moved from another group, loan returns).
                 Newcomers can be internal (already in the club in t) or external (new to the club in t+1).
  * Replacement: departures are matched one-to-one to newcomers within
                 (club, group): first same lineup slot (e.g. LW -> LW), then the
                 remaining pairs in order of overall rating. A departure with no
                 newcomer left is UNLABELLED (the role was absorbed, e.g. by a
                 formation change); it is kept for analysis but not for evaluation.
                 This choice was made to acknowledge tactical changes in formatons.
  * Internal   : the replacement belonged to the club in version t (as starter,
                 sub or reserve) or was on loan from the club in version t.
  * Pool       : all players in version t in a pool league (>= 6 licensed clubs,
                 any division) who are listed as able to play the position group.

Output: data/processed/events.csv            one row per departure
        outputs/tables/t04_events_by_window.csv
        outputs/tables/t05_event_funnel.csv

Run   : python code/02_build_events.py

AI Assistance Acknowledgement: This code was written with the assistance of Claude (Anthropic), which helped me write the code based on my project design choices.  
I have reviewed and edited the code and comments to get a clear understanding of the dataset labeling process.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

import config as C


# This function builds the events for a single transfer window (FIFA version t -> t+1).  It returns a DataFrame with one row per departure.
def build_window(P: pd.DataFrame, t: int) -> pd.DataFrame:
    a = P[P.version == t]  #season before the transfer window
    b = P[P.version == t + 1] #season after the transfer window

    # Get the club and league of each player in version t+1, and the set of clubs that exist in t+1
    club_next = b.set_index("sofifa_id")["club_team_id"]
    league_next = b.set_index("sofifa_id")["league_name"]
    clubs_next = set(b.club_team_id.dropna())

    #Find depatures of starters in the top 20 leagues
    starters_a = a[a.is_starter & a.in_top20 & a.slot_group.notna()]
    moved = starters_a.sofifa_id.map(club_next) #Club id in t+1 (NaN if the player is absent in t+1, this could be due to retirement, or transfer to a league not in the database)
    dep = starters_a[moved.ne(starters_a.club_team_id) | moved.isna()].copy()
    dep["dest_club_id"] = dep.sofifa_id.map(club_next)
    dep["dest_league"] = dep.sofifa_id.map(league_next)
    dep["club_exists_next"] = dep.club_team_id.isin(clubs_next) #checking if the club still exists in t+1 (some clubs are relegated or dissolved)

    # Count the number of starters in each (club, group) in version t, and the number of newcomers in version t+1
    # Creates a set of (club, group, player) triplets.
    unit_a = set(zip(a[a.is_starter].club_team_id, a[a.is_starter].slot_group, a[a.is_starter].sofifa_id))
    b_st = b[b.is_starter & b.slot_group.notna()]
    a_idx = a.set_index("sofifa_id")


    rows = []
    # One (club, position group) at a time, because a club can lose two players in the same group and gain two new ones; each departure gets at most one replacement.
    for (club, grp), d_grp in dep.groupby(["club_team_id", "slot_group"]):
        newc = b_st[(b_st.club_team_id == club) & (b_st.slot_group == grp)]
        keep = np.array([(club, grp, pid) not in unit_a for pid in newc.sofifa_id], dtype=bool)
        newc = newc.loc[keep]
        d_left = d_grp.sort_values("overall", ascending=False).copy()
        n_left = newc.sort_values("overall", ascending=False).copy()
        match = {}
        # pass 1: same lineup slot
        for i, d in d_left.iterrows():
            same = n_left[n_left.club_position == d.club_position]
            if len(same):
                j = same.index[0]
                match[i] = (n_left.loc[j], "same_slot")
                n_left = n_left.drop(j)
        # pass 2: remaining, by overall rating. This covers small formation changes
        for i, d in d_left.iterrows():
            if i in match or not len(n_left):
                continue
            j = n_left.index[0]
            match[i] = (n_left.loc[j], "same_group")
            n_left = n_left.drop(j)

        # One output row per departure.
        for i, d in d_grp.iterrows():
            r = {"window_t": t, "window": C.window_label(t), "season_t": C.season_label(t),
                 "club_team_id": club, "club_name": d.club_name, "league_name": d.league_name,
                 "position_group": grp, "slot": d.club_position,
                 "departed_id": d.sofifa_id, "departed_name": d.short_name,
                 "departed_overall": d.overall, "departed_age": d.age,
                 "departed_value_eur": d.value_eur,
                 "dest_club_id": d.dest_club_id, "dest_league": d.dest_league,
                 "club_exists_next": d.club_exists_next}
            if i in match:
                rep, how = match[i]
                pid = rep.sofifa_id #replacement details are taken from season t not t+1
                in_t = pid in a_idx.index
                rt = a_idx.loc[pid] if in_t else None
                internal_member = in_t and rt.club_team_id == club #True if the replacement was already a member of the club in version t (starter, sub or reserve)
                internal_loan = in_t and isinstance(rt.club_loaned_from, str) and rt.club_loaned_from == d.club_name
                if internal_member:
                    route = ("starter_other_group" if rt.is_starter else
                             "reserve" if rt.club_position == "RES" else "sub")
                elif internal_loan:
                    route = "loan_return"
                else:
                    # this statement takes care of external players new to the dataset (e.g. from leagues not in the database)
                    route = "external" if in_t else "external_new_to_game"
                r.update({"replacement_id": pid, "replacement_name": rep.short_name,
                          "replacement_slot": rep.club_position, "match_type": how,
                          "internal": bool(internal_member or internal_loan), "route": route,
                          "repl_in_data_t": in_t,
                          "repl_league_t": rt.league_name if in_t else np.nan,
                          "repl_overall_t": rt.overall if in_t else np.nan,
                          "repl_age_t": rt.age if in_t else np.nan,
                          "repl_value_eur_t": rt.value_eur if in_t else np.nan,
                          "repl_in_pool_t": bool(in_t and rt.in_pool_league and
                                                 grp in str(rt.eligible_groups).split("|"))})
            else:
                # No newcomer left (e.g. the club changed formation): unlabelled, not evaluated.
                r.update({"match_type": "none", "internal": np.nan, "route": "unlabelled",
                          "repl_in_data_t": False, "repl_in_pool_t": False})
            rows.append(r)
    return pd.DataFrame(rows)

# Number of candidates per event: every pool player in season t who can play the position group, minus the departed player. 
# Needed for the random baseline (hit@k = k / pool size).
def pool_sizes(P: pd.DataFrame, ev: pd.DataFrame) -> pd.Series:
    """Number of candidates in the pool for each event (excluding the departed player)."""
    sizes = {}
    for t in ev.window_t.unique():
        a = P[(P.version == t) & P.in_pool_league]
        for g in C.GROUP_ORDER:
            sizes[(t, g)] = a.eligible_groups.str.split("|").apply(lambda s: g in s).sum() - 1
    return ev.apply(lambda r: sizes[(r.window_t, r.position_group)], axis=1)


def main():
    # Build events for all 7 windows (FIFA 15->16 ... FIFA 21->22) and save them.
    P = pd.read_pickle(C.PROC_DIR / "players_all.pkl")
    ev = pd.concat([build_window(P, t) for t in C.VERSIONS[:-1]], ignore_index=True)
    ev["pool_size"] = pool_sizes(P, ev)
    ev["labelled"] = ev.match_type.ne("none")
    ev["evaluable"] = ev.labelled & ev.repl_in_pool_t
    ev.to_csv(C.PROC_DIR / "events.csv", index=False)

    #Outputs for the report tables
    # t04: events per transfer window (used to plan the train / validation / test split)

    by_w = ev.groupby(["window_t", "window"]).agg(
        departures=("departed_id", "size"),
        labelled=("labelled", "sum"),
        evaluable=("evaluable", "sum"),
        internal=("internal", lambda s: (s == True).sum()),
    ).reset_index()
    by_w["internal_share_of_labelled"] = (by_w.internal / by_w.labelled).round(3)
    by_w.to_csv(C.TAB_DIR / "t04_events_by_window.csv", index=False)

    # t05: from all departures down to evaluable events (Table 1 in the report)
    lab = ev[ev.labelled]
    funnel = pd.DataFrame({
        "step": ["Starter departures (top-20 leagues)",
                 "  of which the club still exists in t+1",
                 "Labelled (a newcomer took over the role)",
                 "  matched on the same lineup slot",
                 "  matched on the same position group",
                 "Replacement present in version t data",
                 "Replacement in candidate pool (evaluable)",
                 "Internal replacements (of labelled)",
                 "Goalkeeper events (of evaluable)"],
        "count": [len(ev), ev.club_exists_next.sum(), len(lab),
                  (lab.match_type == "same_slot").sum(), (lab.match_type == "same_group").sum(),
                  lab.repl_in_data_t.sum(), ev.evaluable.sum(), (lab.internal == True).sum(),
                  (ev.evaluable & ev.position_group.eq("GK")).sum()]})
    funnel.to_csv(C.TAB_DIR / "t05_event_funnel.csv", index=False)


    # Console summary used for quick checks (expected: 11,348 departures, 7,910 labelled, 5,464 evaluable).

    print(funnel.to_string(index=False))
    print("\n", by_w.to_string(index=False))
    print("\nRoutes (labelled):\n", lab.route.value_counts().to_string())


if __name__ == "__main__":
    main()

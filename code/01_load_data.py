"""
Step 1 - Load the eight FIFA snapshots (FIFA 15-22) into one tidy table.

Input : data/raw/players_15.csv ... players_22.csv  (Kaggle: stefanoleone992,
        "FIFA 22 complete player dataset"; male player files only)
        Note: I chose not to use the female player files given, as the datasets were too small and only contained their national teams. 
        Players cannot depart from national teams, so the data is not useful for my analysis.
Output: data/processed/players_all.pkl   one row per (player, version)
        outputs/tables/t01_dataset_overview.csv     
        outputs/tables/t02_league_coverage.csv
        outputs/tables/t03_missingness.csv
Design Choices: see config.py for the leagues, positions, and other design decisions I made. Will be explained in the report.

Run   : python code/01_load_data.py

AI Acknowledgement: This code was written with the assistance of Claude (Anthropic) and VS Code's inline suggestions based on design decisions I made. 
See the report for my AI and resource acknowledgements.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

# load config here as all design decisions I made about leagues, positions, etc. are in config.py
import config as C

#KEEP stores the columns we want to keep from the raw data.  Some of these are in config.py, some are hard-coded here.
KEEP = (["sofifa_id", "short_name", "long_name", "player_positions", "dob",
         "club_team_id", "club_name", "league_name", "league_level",
         "club_position", "club_loaned_from", "club_joined",
         "club_contract_valid_until", "nationality_name", "preferred_foot",
         "work_rate", "body_type"]
        + C.CONTEXT_COLS + C.PHYSICAL_ATTRS + C.OUTFIELD_ATTRS
        + [a for a in C.GK_ATTRS if a not in C.OUTFIELD_ATTRS] #Goalkeepers in FIFA have some attributes that outfield players don't, so add those here
        + ["pace", "shooting", "passing", "dribbling", "defending", "physic"])


#Helper Functions

# Based on the player's position string, return a string of the position groups they can be listed in.  
# For example, a left winger "LW" or central attacking midfielder "CAM" both belong to the group "W|AM", as defined in config.py. 
def eligible_groups(pos_string) -> str:
    if not isinstance(pos_string, str):
        return ""
    groups = []
    for p in pos_string.split(","):
        g = C.POS_TO_GROUP.get(p.strip())
        if g and g not in groups:
            groups.append(g)
    return "|".join(groups)


# Ratings and Attributes are not consistent across FIFA versions, so only keep the columns that exist in each version.  
# This function loads a single version and returns a DataFrame with only the columns that exist in that version.
def load_version(v: int) -> pd.DataFrame:
    df = pd.read_csv(C.RAW_DIR / f"players_{v}.csv", low_memory=False)
    keep = [c for c in KEEP if c in df.columns]
    missing = sorted(set(KEEP) - set(keep))
    if missing:
        print(f"  FIFA {v}: columns not found and skipped: {missing}")
    df = df[keep].copy()
    df.insert(0, "version", v)
    df.insert(1, "season", C.season_label(v))
    return df



def main():

    #Stack all 8 versions into one DataFrame.
    frames = [load_version(v) for v in C.VERSIONS]
    df = pd.concat(frames, ignore_index=True)

    # Cleaning up whitespace as some of the columns have trailing whitespace in the raw data.  Also drop duplicate rows, keeping the first occurrence.
    df["league_name"] = df["league_name"].str.strip()
    df["club_name"] = df["club_name"].str.strip()
    df["club_loaned_from"] = df["club_loaned_from"].str.strip()
    # I dropped duplicate rows per version, keeping the only first occurrence
    n_dup = df.duplicated(["sofifa_id", "version"]).sum()
    df = df.drop_duplicates(["sofifa_id", "version"])

    # Deriving new columns that I use for the rest of the analysis.  
    # is_starter     : EA's default lineup marks starters by slot (ST, LCB, ...) and
    #                  non-starters as SUB (bench) or RES (reserves). Only starters can
    #                  create a "departure" event (Step 2).
    # slot_group     : the lineup slot mapped to a position group (LCB -> CB).
    # primary_group  : the group of the player's FIRST listed position (used to separate
    #                  goalkeepers from outfield players).
    # eligible_groups: all groups the player can play (Section 2 helper).
    # in_top20       : the player's league is one of the 20 departure leagues (config.py)


    df["is_starter"] = df["club_position"].notna() & ~df["club_position"].isin(C.NON_STARTER_CODES) # True if the player is a starter, False if they are a substitute.
    df["slot_group"] = df["club_position"].map(C.SLOT_TO_GROUP)          # NaN for SUB/RES
    df["primary_group"] = df["player_positions"].str.split(",").str[0].str.strip().map(C.POS_TO_GROUP) 
    df["eligible_groups"] = df["player_positions"].map(eligible_groups)
    df["in_top20"] = df["league_name"].isin(C.TOP20_LEAGUES)

    # Count the number of unique clubs in each league for each version.  
    # Used to determine if a league has enough clubs to be considered a "departure pool" league.

    clubs_per_league = (df.dropna(subset=["league_name"])
                          .groupby(["version", "league_name"])["club_team_id"].nunique()
                          .rename("league_clubs_in_version"))
    df = df.merge(clubs_per_league, on=["version", "league_name"], how="left")
    df["in_pool_league"] = df["league_clubs_in_version"] >= C.POOL_MIN_CLUBS

    #Save the combined table for use in the next steps.  This is a large file, so I save it as a pickle file for speed.

    df.to_pickle(C.PROC_DIR / "players_all.pkl")

    # summary tables for the report 

    #t01: size of each fifa version
    ov = df.groupby("version").agg(
        season=("season", "first"),
        players=("sofifa_id", "nunique"),
        clubs=("club_team_id", "nunique"),
        leagues=("league_name", "nunique"),
        starters=("is_starter", "sum"),
        top20_players=("in_top20", "sum"),
        pool_league_players=("in_pool_league", "sum"),
    ).reset_index()
    ov.to_csv(C.TAB_DIR / "t01_dataset_overview.csv", index=False)

    # t02: league coverage (number of versions, first/last version, mean number of clubs, mean starter overall rating)

    lg = df.dropna(subset=["league_name"])
    cov = lg.groupby(["league_level", "league_name"]).agg(
        versions=("version", "nunique"),
        first_version=("version", "min"),
        last_version=("version", "max"),
        mean_clubs=("league_clubs_in_version", "mean"),
    )
    cov["mean_starter_overall"] = lg[lg.is_starter].groupby(["league_level", "league_name"])["overall"].mean()
    cov["in_top20"] = cov.index.get_level_values("league_name").isin(C.TOP20_LEAGUES)
    cov = cov.round(1).sort_values(["league_level", "mean_starter_overall"], ascending=[True, False])
    cov.to_csv(C.TAB_DIR / "t02_league_coverage.csv")

    # t03: missingness per column

    miss = (df.isna().mean() * 100).round(2).rename("pct_missing").to_frame()
    miss = miss[miss.pct_missing > 0].sort_values("pct_missing", ascending=False)
    miss.to_csv(C.TAB_DIR / "t03_missingness.csv")

    # Console summary used for quick checks.

    print(f"Loaded {len(df):,} player-version rows ({df.sofifa_id.nunique():,} unique players); "
          f"duplicate rows dropped: {n_dup}")
    print(ov.to_string(index=False))
    print(f"\nLeagues in data: {len(cov)} ({(cov.index.get_level_values(0) == 1).sum()} top divisions); "
          f"top-20 leagues found: {cov.in_top20.sum()} of {len(C.TOP20_LEAGUES)}")
    print("\nColumns with missing values (top 12):")
    print(miss.head(12).to_string())


if __name__ == "__main__":
    main()

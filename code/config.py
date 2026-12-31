"""
Project-wide settings: paths, random seed, league selection, position groups and
attribute lists. Every other script imports from here, so a design decision is
changed in one place only.

AI Acknowledgement: The entire config.py file was written by me, based on decisions I made and my idea for the project.
I used AI to verify the config file to make sure it was well structured and readable 
"""
from pathlib import Path

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"            # players_15.csv ... players_22.csv go here
PROC_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "outputs" / "figures"
TAB_DIR = ROOT / "outputs" / "tables"
for _d in (PROC_DIR, FIG_DIR, TAB_DIR):
    _d.mkdir(parents=True, exist_ok=True)

SEED = 6375
VERSIONS = list(range(15, 23))             # FIFA 15 ... FIFA 22


def season_label(v: int) -> str:
    """FIFA 17 covers the 2016-17 season."""
    return f"20{v - 1}-{v}"


def window_label(v: int) -> str:
    """The transition FIFA v -> FIFA v+1 spans the summer 20v transfer window
    (plus the following January window, which a yearly snapshot cannot separate)."""
    return f"summer 20{v}"


# ----------------------------------------------------------------------------
# Leagues
# ----------------------------------------------------------------------------
# Departure leagues: the 20 top divisions covered with full squads in all eight
# versions, ranked by mean starter overall rating (see report, Section 2).
TOP20_LEAGUES = [
    "English Premier League", "Spain Primera Division", "German 1. Bundesliga",
    "Italian Serie A", "French Ligue 1", "Portuguese Liga ZON SAGRES",
    "Turkish Süper Lig", "Mexican Liga MX", "Holland Eredivisie",
    "Belgian Jupiler Pro League", "USA Major League Soccer",
    "Argentina Primera División", "Chilian Campeonato Nacional",
    "Colombian Liga Postobón", "Japanese J. League Division 1",
    "Saudi Abdul L. Jameel League", "Swiss Super League", "Danish Superliga",
    "Korean K League 1", "Austrian Football Bundesliga",
]

# Candidate-pool leagues: every league (any division) in which EA licensed at
# least this many clubs in a given version. Leagues below the threshold contain
# only one or a few big clubs (e.g. Ukraine, Greece) and are partial.
POOL_MIN_CLUBS = 6

# ----------------------------------------------------------------------------
# Positions
# ----------------------------------------------------------------------------
NON_STARTER_CODES = {"SUB", "RES"}

# Lineup slot (club_position) -> position group
SLOT_TO_GROUP = {
    "GK": "GK",
    "LCB": "CB", "CB": "CB", "RCB": "CB",
    "LB": "FB", "RB": "FB", "LWB": "FB", "RWB": "FB",
    "LDM": "DM", "CDM": "DM", "RDM": "DM",
    "LCM": "CM", "CM": "CM", "RCM": "CM",
    "LAM": "AM", "CAM": "AM", "RAM": "AM",
    "LM": "W", "RM": "W", "LW": "W", "RW": "W",
    "LS": "ST", "ST": "ST", "RS": "ST", "LF": "ST", "CF": "ST", "RF": "ST",
}
# Listed playable positions (player_positions) -> position group
POS_TO_GROUP = {
    "GK": "GK", "CB": "CB", "LB": "FB", "RB": "FB", "LWB": "FB", "RWB": "FB",
    "CDM": "DM", "CM": "CM", "CAM": "AM", "LM": "W", "RM": "W", "LW": "W",
    "RW": "W", "ST": "ST", "CF": "ST",
}
GROUP_ORDER = ["GK", "CB", "FB", "DM", "CM", "AM", "W", "ST"]

# ----------------------------------------------------------------------------
# Attributes used to describe a player's style
# ----------------------------------------------------------------------------
OUTFIELD_ATTRS = [
    "attacking_crossing", "attacking_finishing", "attacking_heading_accuracy",
    "attacking_short_passing", "attacking_volleys",
    "skill_dribbling", "skill_curve", "skill_fk_accuracy", "skill_long_passing",
    "skill_ball_control",
    "movement_acceleration", "movement_sprint_speed", "movement_agility",
    "movement_reactions", "movement_balance",
    "power_shot_power", "power_jumping", "power_stamina", "power_strength",
    "power_long_shots",
    "mentality_aggression", "mentality_interceptions", "mentality_positioning",
    "mentality_vision", "mentality_penalties", "mentality_composure",
    "defending_marking_awareness", "defending_standing_tackle",
    "defending_sliding_tackle",
]
# mentality_composure does not exist in FIFA 15-16 (100% missing), so it is
# excluded from the style vector to keep all versions comparable.
STYLE_ATTRS = [a for a in OUTFIELD_ATTRS if a != "mentality_composure"]

GK_ATTRS = [
    "goalkeeping_diving", "goalkeeping_handling", "goalkeeping_kicking",
    "goalkeeping_positioning", "goalkeeping_reflexes",
    "movement_reactions", "power_jumping", "power_strength",
]
PHYSICAL_ATTRS = ["height_cm", "weight_kg", "weak_foot", "skill_moves"]
CONTEXT_COLS = ["overall", "potential", "age", "value_eur", "wage_eur",
                "release_clause_eur", "international_reputation"]

# ----------------------------------------------------------------------------
# Evaluation protocol (chronological, by transfer window t of FIFA t -> t+1)
# ----------------------------------------------------------------------------
TRAIN_WINDOWS = [15, 16, 17, 18]     # summers 2015-2018
VAL_WINDOWS = [19]                   # summer 2019  (hyper-parameter selection)
TEST_WINDOWS = [20, 21]              # summers 2020-2021 (touched once, at the end)
NEG_PER_EVENT = 50                   # sampled negative candidates per training event
K_LIST = [10, 50, 100]               # hit@k cut-offs

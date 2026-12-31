"""Shared matplotlib styling so every report figure looks consistent.
Colors follow a validated colorblind-safe palette (checked with a CVD validator).

AI Acknowledgement: Code written with Claude (Anthropic) as I struggled to create good looking and well structured plots. I reviewed and ran the code myself. 
"""
import matplotlib as mpl

BLUE, ORANGE = "#257de0", "#f47230"          # external, internal
CATEGORICAL = ["#257de0", "#f47230", "#00b894", "#f2a600",
               "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
DIVERGING_NEG, DIVERGING_MID, DIVERGING_POS = "#1757ac", "#efefef", "#dc3c3d"


def apply():
    mpl.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
        "axes.labelsize": 9, "axes.labelcolor": TEXT2, "axes.edgecolor": AXIS,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "xtick.color": TEXT2, "ytick.color": TEXT2,
        "text.color": TEXT, "legend.frameon": False, "legend.fontsize": 8,
        "lines.linewidth": 2,
    })

"""
Step 3 - Exploratory data analysis of players and replacement events.

Looks at feature distributions, label balance (internal vs external), ages and ratings,
correlations between attributes, and a PCA view of playing style. Results are used in the
report's EDA section (Figures 1-2) and to justify later choices (market value on a log
scale; PCA and the autoencoder in step 5, because many attributes are redundant).

Input : data/processed/players_all.pkl, data/processed/events.csv   (steps 1-2)
Output: outputs/figures/fig01 ... fig08 (PNG) and outputs/tables/t06 ... t09 (CSV)


Run   : python code/03_eda.py

#AI Acknowledgement: Code written with Claude's (Anthropic) help based on design decisions from ML Evalulation demos shown in class
#I reviewed, ran and reproduced all results.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# load config here as all design decisions I made about leagues, positions, etc. are in config.py
import config as C
import plot_style as S

S.apply()
P = pd.read_pickle(C.PROC_DIR / "players_all.pkl")
E = pd.read_csv(C.PROC_DIR / "events.csv")
# LAB = departures where a replacement was found (7,910); OUT = outfield players only, since goalkeepers are described by different attributes.
LAB = E[E.labelled].copy()
LAB["internal"] = LAB.internal.astype(bool)
OUT = P[P.primary_group.ne("GK") & P.primary_group.notna()]
# Short league names for figure labels
SHORT = {"English Premier League": "Premier League", "Spain Primera Division": "LaLiga",
         "German 1. Bundesliga": "Bundesliga", "Italian Serie A": "Serie A",
         "French Ligue 1": "Ligue 1", "Portuguese Liga ZON SAGRES": "Portugal",
         "Turkish Süper Lig": "Turkey", "Mexican Liga MX": "Liga MX",
         "Holland Eredivisie": "Eredivisie", "Belgian Jupiler Pro League": "Belgium",
         "USA Major League Soccer": "MLS", "Argentina Primera División": "Argentina",
         "Chilian Campeonato Nacional": "Chile", "Colombian Liga Postobón": "Colombia",
         "Japanese J. League Division 1": "Japan", "Saudi Abdul L. Jameel League": "Saudi Arabia",
         "Swiss Super League": "Switzerland", "Danish Superliga": "Denmark",
         "Korean K League 1": "Korea", "Austrian Football Bundesliga": "Austria"}


def save(fig, name):
    fig.savefig(C.FIG_DIR / name)
    plt.close(fig)


# t06: mean, spread, range, missingness and skew of every attribute (outfield players).
# Shows overall is near-symmetric (mean 65.9, SD 7.0) while market value is very skewed
# (skew 8.4), which is why value is used on a log scale later.
attr_cols = C.STYLE_ATTRS + C.PHYSICAL_ATTRS + ["overall", "age", "value_eur", "wage_eur"]
t6 = OUT[attr_cols].agg(["mean", "std", "var", "min", "max"]).T
t6["pct_missing"] = OUT[attr_cols].isna().mean() * 100
t6["skew"] = OUT[attr_cols].skew()
t6.round(2).to_csv(C.TAB_DIR / "t06_attribute_summary.csv")

# Fig 1 (report Figure 1): share of replacements that came from inside the club, per league.
g = LAB.groupby("league_name").agg(n=("internal", "size"), share=("internal", "mean"))
g = g.sort_values("share")
overall_share = LAB.internal.mean()
fig, ax = plt.subplots(figsize=(6.2, 5.2))
y = np.arange(len(g))
ax.barh(y, g.share * 100, color=S.ORANGE, height=0.62)
ax.axvline(overall_share * 100, color=S.TEXT2, lw=1, ls="--")
ax.text(overall_share * 100 + 0.5, len(g) - 0.4, f"all leagues {overall_share:.0%}", color=S.TEXT2, fontsize=8)
ax.set_yticks(y, [f"{SHORT.get(l, l)}  (n={n})" for l, n in zip(g.index, g.n)])
for yi, s in zip(y, g.share):
    ax.text(s * 100 + 0.6, yi, f"{s:.0%}", va="center", fontsize=7, color=S.TEXT)
ax.set_xlabel("Internal replacements (% of labelled departures)")
ax.set_title("Share of starters replaced from inside the club, by league (FIFA 15-22)", loc="left")
ax.grid(axis="y", visible=False)
save(fig, "fig01_internal_share_by_league.png")
g.assign(share=lambda d: d.share.round(3)).to_csv(C.TAB_DIR / "t07_internal_share_by_league.csv")

# Fig 2: number of internal vs external replacements per position group.
gg = LAB.groupby("position_group").agg(n=("internal", "size"), internal=("internal", "sum"))
gg = gg.reindex(C.GROUP_ORDER)
gg["external"] = gg.n - gg.internal
fig, ax = plt.subplots(figsize=(6.2, 3.0))
x = np.arange(len(gg))
ax.bar(x - 0.2, gg.external, 0.38, color=S.BLUE, label="External")
ax.bar(x + 0.2, gg.internal, 0.38, color=S.ORANGE, label="Internal")
for xi, (i, n) in enumerate(zip(gg.internal, gg.n)):
    ax.text(xi, max(gg.external.iloc[xi], i) + 25, f"{i / n:.0%} int.", ha="center", fontsize=7, color=S.TEXT2)
ax.set_xticks(x, gg.index)
ax.set_ylabel("Labelled departures")
ax.set_title("Replacement events by position group", loc="left")
ax.set_ylim(0, gg[["external", "internal"]].values.max() * 1.25)
ax.legend(loc="upper center", ncol=2)
ax.grid(axis="x", visible=False)
save(fig, "fig02_events_by_position_group.png")

# Fig 3: replacement rating minus departed rating (both from season t).
L3 = LAB.dropna(subset=["repl_overall_t"]).copy()
L3["delta"] = L3.repl_overall_t - L3.departed_overall
bins = np.arange(-35, 21, 1)
fig, ax = plt.subplots(figsize=(6.2, 3.0))
for lab_, col, name in [(False, S.BLUE, "External"), (True, S.ORANGE, "Internal")]:
    d = L3[L3.internal == lab_].delta
    ax.hist(d, bins=bins, histtype="step", color=col, lw=2, density=True,
            label=f"{name} (median {d.median():+.0f}, n={len(d)})")
ax.axvline(0, color=S.AXIS, lw=1)
ax.set_xlabel("Replacement overall − departed overall (both measured in season t)")
ax.set_ylabel("Density")
ax.set_title("Replacements are usually rated lower than the player they replace", loc="left")
ax.legend(loc="upper left")
save(fig, "fig03_rating_change.png")

# Fig 4: ages. Departing starters median 27; internal replacements are younger (24)
fig, ax = plt.subplots(figsize=(6.2, 3.0))
bins = np.arange(15, 41, 1)
ax.hist(LAB.departed_age, bins=bins, histtype="step", color=S.TEXT2, lw=2, density=True,
        label=f"Departed (median {LAB.departed_age.median():.0f})")
for lab_, col, name in [(False, S.BLUE, "External repl."), (True, S.ORANGE, "Internal repl.")]:
    d = LAB[LAB.internal == lab_].repl_age_t.dropna()
    ax.hist(d, bins=bins, histtype="step", color=col, lw=2, density=True,
            label=f"{name} (median {d.median():.0f})")
ax.set_xlabel("Age in season t")
ax.set_ylabel("Density")
ax.set_title("Age of departing starters and their replacements", loc="left")
ax.legend()
save(fig, "fig04_age_distributions.png")

# Fig 5 + t08: correlation between the 28 style attributes. Many are strongly related (standing vs sliding tackle r = 0.96), i.e. the attributes are redundant.
corr = OUT[C.STYLE_ATTRS].corr()
cmap = LinearSegmentedColormap.from_list("div", [S.DIVERGING_NEG, S.DIVERGING_MID, S.DIVERGING_POS])
fig, ax = plt.subplots(figsize=(7.2, 6.4))
im = ax.imshow(corr, cmap=cmap, vmin=-1, vmax=1)
lbl = [a.split("_", 1)[1].replace("_", " ") for a in C.STYLE_ATTRS]
ax.set_xticks(range(len(lbl)), lbl, rotation=90, fontsize=6.5)
ax.set_yticks(range(len(lbl)), lbl, fontsize=6.5)
ax.grid(False)
cb = fig.colorbar(im, ax=ax, shrink=0.75)
cb.set_label("Pearson correlation", color=S.TEXT2)
ax.set_title("Correlation between the 28 style attributes (outfield players)", loc="left")
save(fig, "fig05_attribute_correlation.png")
# t08: the 8 most negative and 8 most positive attribute pairs (upper triangle only, so each pair is counted once)
upper = corr.where(np.triu(np.ones(corr.shape, bool), 1)).stack().dropna().sort_values()
pd.concat([upper.head(8), upper.tail(8)]).round(3).to_csv(C.TAB_DIR / "t08_strongest_correlations.csv")

# Fig 6: market value on a log scale (raw values are heavily right-skewed).
fig, ax = plt.subplots(figsize=(6.2, 3.0))
v = OUT[OUT.value_eur > 0].value_eur
ax.hist(np.log10(v), bins=60, color=S.BLUE)
ax.set_xticks([4, 5, 6, 7, 8], ["€10k", "€100k", "€1M", "€10M", "€100M"])
ax.set_xlabel("Market value (log scale)")
ax.set_ylabel("Player-seasons")
ax.set_title(f"Market value is heavily right-skewed (raw skew {v.skew():.1f})", loc="left")
ax.grid(axis="x", visible=False)
save(fig, "fig06_value_distribution.png")

# Fig 7 + t09 (report Figure 2): PCA of FIFA 22 outfield players. Attributes are standardized first (StandardScaler, as in the KNN demo) so no attribute dominates.
p22 = OUT[(OUT.version == 22) & OUT.in_pool_league].dropna(subset=C.STYLE_ATTRS)
Z = StandardScaler().fit_transform(p22[C.STYLE_ATTRS])
pca = PCA(n_components=10, random_state=C.SEED).fit(Z)
X2 = pca.transform(Z)[:, :2]
groups = [g for g in C.GROUP_ORDER if g != "GK"]
rng = np.random.default_rng(C.SEED)
idx = rng.choice(len(p22), size=min(4000, len(p22)), replace=False)
fig, ax = plt.subplots(figsize=(6.2, 4.6))
for col, grp in zip(S.CATEGORICAL, groups):
    m = (p22.primary_group.values[idx] == grp)
    ax.scatter(X2[idx][m, 0], X2[idx][m, 1], s=8, color=col, alpha=0.6, lw=0, label=grp)
ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.0%} of variance)")
ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.0%} of variance)")
ax.set_title("Style attributes separate positions along two main axes (FIFA 22, 4,000 players)", loc="left")
ax.legend(title="Primary position", markerscale=2, ncol=2, loc="best")
save(fig, "fig07_pca_positions.png")
pd.DataFrame({"component": range(1, 11),
              "explained_variance_ratio": pca.explained_variance_ratio_.round(4),
              "cumulative": pca.explained_variance_ratio_.cumsum().round(4)}
             ).to_csv(C.TAB_DIR / "t09_pca_variance.csv", index=False)

# Fig 8: where replacements come from
routes = LAB.route.value_counts()
names = {"external": "External (player in data in t)", "external_new_to_game": "External (new to dataset)",
         "sub": "Internal: from the bench", "starter_other_group": "Internal: moved from another position",
         "reserve": "Internal: promoted reserve", "loan_return": "Internal: returned from loan"}
fig, ax = plt.subplots(figsize=(6.2, 2.6))
y = np.arange(len(routes))[::-1]
cols = [S.ORANGE if r not in ("external", "external_new_to_game") else S.BLUE for r in routes.index]
ax.barh(y, routes.values, color=cols, height=0.6)
ax.set_yticks(y, [names[r] for r in routes.index])
for yi, n in zip(y, routes.values):
    ax.text(n + 30, yi, f"{n:,} ({n / routes.sum():.0%})", va="center", fontsize=7)
ax.set_xlabel("Labelled departures")
ax.set_title("Where replacements come from", loc="left")
ax.grid(axis="y", visible=False)
ax.set_xlim(0, routes.max() * 1.22)
save(fig, "fig08_replacement_routes.png")

# Console summary used for quick checks.
print(f"Labelled events: {len(LAB):,}; internal share {overall_share:.1%}")
print("Internal share by league:\n", g.round(3).to_string())
print("\nBy group:\n", gg.to_string())
print(f"\nRating change median: internal {L3[L3.internal].delta.median():+.1f}, "
      f"external {L3[~L3.internal].delta.median():+.1f}")
print(f"PCA: first 2 PCs explain {pca.explained_variance_ratio_[:2].sum():.1%}, "
      f"first 5 explain {pca.explained_variance_ratio_[:5].sum():.1%}")
print("\nStrongest correlations:\n", pd.concat([upper.head(4), upper.tail(4)]).round(2).to_string())

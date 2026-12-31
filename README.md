# Finding Stylistic Replacements for Footballers
CS 6375 Machine Learning — Final Project (Type 1: ML problem and solution)

**Question.** When a club loses a starting player, can a model rank every eligible player in the
major leagues so that the player the club actually brings in appears near the top? Rankings are
built from FIFA 15–22 player attributes and evaluated against 7,910 real replacement events.

**Full report:** [Project_Report-CS6375.pdf](Project_Report-CS6375.pdf) (21 pages)

---

## 1. Folder structure

```
project_code/
├── README.md                 this file
├── requirements.txt          Python dependencies
├── Project_Report-CS6375.pdf full written report
├── code/                     all source code (run from the project_code/ folder)
│   ├── config.py             every design decision: paths, seed, leagues, positions, split
│   ├── common.py             shared pools, pair features and ranking metrics
│   ├── plot_style.py         figure styling
│   ├── run_all.py            runs steps 01-10 in order
│   └── 01_ ... 10_*.py       pipeline steps (see section 4)
├── data/
│   ├── raw/                  put the 8 Kaggle CSV files here (not included)
│   └── processed/            created by the pipeline
└── outputs/
    ├── figures/              fig01-fig16 (PNG) used in the report
    └── tables/               t01-t25 (CSV) used in the report
```

## 2. Data access (manual step)

1. Download the **FIFA 22 Complete Player Dataset** by Stefano Leone from Kaggle:
   https://www.kaggle.com/datasets/stefanoleone992/fifa-22-complete-player-dataset
   (a free Kaggle account is required).
2. Unzip it and copy **only** `players_15.csv`, `players_16.csv`, …, `players_22.csv` into `data/raw/`.
   The `female_players_*.csv` files and the Excel workbooks are not used (women's files contain
   national teams only, with no club data).

## 3. Environment

* Python 3.10 or newer; tested with Python 3.13, pandas 2.x, scikit-learn 1.9, matplotlib 3.11.
* No GPU needed. Peak memory is about 3 GB. Total runtime about 40–45 min on a 2-core CPU.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 4. Reproducing every result

From the `project_code/` folder:

```bash
python code/run_all.py
```

or step by step:

| Step | Script | What it does | Main outputs | Time* |
|---|---|---|---|---|
| 01 | `01_load_data.py` | Load and clean FIFA 15–22, derive starter/position/league flags | `players_all.pkl`, t01–t03 | 15 s |
| 02 | `02_build_events.py` | Build departures, replacements, internal/external labels | `events.csv`, t04–t05 | 35 s |
| 03 | `03_eda.py` | Exploratory analysis | fig01–fig08, t06–t09 | 15 s |
| 04 | `04_prelim_knn_check.py` | Early feasibility check (not the final evaluation) | fig09, t10 | 20 s |
| 05 | `05_unsupervised_rankers.py` | kNN, PCA, k-means, GMM, autoencoder; tuned on 2019 | t11–t12, fig10 | 4 min |
| 06 | `06_pairwise_classifiers.py` | 8 pairwise classifiers; tuned on 2019, tested on 2020–21 | t13–t15 | 20 min |
| 07 | `07_compare_results.py` | Main results table with bootstrap CIs | t16, fig11–fig12 | 10 s |
| 08 | `08_ablations_robustness.py` | Feature ablation, rule baseline, breakdowns, restricted pool, error analysis | t17–t21, fig13–fig15 | 10 min |
| 09 | `09_showcase.py` | Summer-2022 forward check and Neymar 2017 case | t22–t23 | 3 min |
| 10 | `10_internal_vs_external.py` | Supporting classification: internal vs external replacement | t24–t25, fig16 | 1 min |

\*Measured on a 2-core cloud CPU.

**Expected headline numbers** (test windows 2020–21, 1,328 outfield departures, see `t16_main_results.csv`):
random hit@50 ≈ 1.4%; best unsupervised (kNN / PCA-kNN) ≈ 4.4%; gradient boosting ≈ 65.7%;
hand-written context rule ≈ 65.1% (`t17`/step 08 output).

## 5. Key design decisions (all in `code/config.py`)

| Decision | Choice |
|---|---|
| Departure leagues | 20 top divisions with full squads in all 8 versions, ranked by mean starter rating |
| Candidate pool | Every outfield player in a league/division with ≥ 6 licensed clubs, listed at the position group |
| Starter | `club_position` not `SUB`/`RES` (EA default lineup) |
| Replacement | Newcomer to the club's starters in the same position group next season; same slot matched first |
| Internal | Replacement was at the club (starter/sub/reserve) or on loan from it the season before |
| Style features | 28 attributes (`mentality_composure` dropped: missing in FIFA 15–16) |
| Split | Chronological by transfer window: train 2015–18, validate 2019, test 2020–21 |
| Negatives | 50 random pool candidates per training event |
| Selection metric | Mean reciprocal rank (MRR) on the validation window |
| Seed | `SEED = 6375` |

## 6. Known limitations

* EA ratings and default lineups are subjective proxies for real ability and selection.
* One snapshot per season: January moves appear in the next summer window.
* Replacements not listed at the position group, or new to the dataset, cannot be scored.
* Ground truth is what clubs did, not the best possible decision.
* The summer-2022 replacements in step 09 come from public transfer records, not the dataset.

## 7. Sources and AI assistance

* Data: Leone, S., *FIFA 22 Complete Player Dataset*, Kaggle (scraped from sofifa.com).
* Libraries: pandas, NumPy, SciPy, scikit-learn, matplotlib.
* Model and tuning choices follow the CS 6375 course demos (kNN, logistic-regression tuning,
  evaluation, random forests, boosting, neural networks, k-means).
* The code was written with the assistance of Claude (Anthropic) and run, reviewed and adapted
  by the author; see the AI-assistance statement in the report.

"""
Run the complete pipeline in order.

    python code/run_all.py

Each step only reads outputs of earlier steps. Random seed: config.SEED (6375).

I Acknowledgement: Code written with Claude (Anthropic) based on design decisions I made or approved.
"""
import subprocess
import sys
import time
from pathlib import Path

STEPS = ["01_load_data", "02_build_events", "03_eda", "04_prelim_knn_check",
         "05_unsupervised_rankers", "06_pairwise_classifiers", "07_compare_results",
         "08_ablations_robustness", "09_showcase", "10_internal_vs_external"]
here = Path(__file__).resolve().parent
for s in STEPS:
    t0 = time.time()
    print(f"=== {s}", flush=True)
    subprocess.run([sys.executable, str(here / f"{s}.py")], check=True)
    print(f"=== {s} finished in {time.time() - t0:.0f}s\n", flush=True)

"""One table of all prompting runs: accuracy mean ± std over folds (and over seeds for few-shot).

Usage (from the project root):
    python src/summarize_prompting.py
"""
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

groups = defaultdict(list)
for path in sorted((ROOT / "results" / "prompting").glob("*/summary.json")):
    s = json.loads(path.read_text())
    groups[re.sub(r"_seed\d+$", "", s["setting"])].append(s)

print(f"{'setting':32} {'seeds':>5} {'folds':>5} {'accuracy':>14} {'pred. positive':>15} {'s / 1k':>7} {'GB':>5}")
for name, runs in groups.items():
    folds = [f for r in runs for f in r["folds"].values()]
    acc = 100 * np.array([f["accuracy"] for f in folds])
    pos = np.mean([f["positive_share"] for f in folds])
    sec = np.mean([f["seconds_per_1k"] for f in folds])
    gb = [f["gpu_memory_gb"] for f in folds if f["gpu_memory_gb"] is not None]
    gb = f"{max(gb):.1f}" if gb else "-"
    print(f"{name:32} {len(runs):>5} {len(folds):>5} {acc.mean():>8.2f} ± {acc.std():.2f} {pos:>15.3f} {sec:>7.1f} {gb:>5}")

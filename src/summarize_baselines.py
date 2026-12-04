"""One table of the retrained baselines (src/baselines.py): accuracy mean ± std over folds and seeds, cost.

Usage (from the project root):
    python src/summarize_baselines.py
"""
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

groups = defaultdict(list)
for path in sorted((ROOT / "results" / "baselines").glob("*/summary.json")):
    s = json.loads(path.read_text())
    groups[re.sub(r"_seed\d+$", "", s["setting"])].append(s)

print(f"{'system':8} {'seeds':>5} {'folds':>5} {'accuracy':>14} {'pred. pos':>9} {'trainable':>10} "
      f"{'best ep.':>8} {'train min':>9} {'s / 1k':>6}")
for name, runs in groups.items():
    f = [x for r in runs for x in r["folds"].values()]
    acc = 100 * np.array([x["accuracy"] for x in f])
    print(f"{name:8} {len(runs):>5} {len(f):>5} {acc.mean():>8.2f} ± {acc.std():.2f} "
          f"{np.mean([x['positive_share'] for x in f]):>9.3f} {f[0]['trainable_params']:>10,} "
          f"{np.mean([x['best_epoch'] for x in f]):>8.1f} {np.mean([x['train_minutes'] for x in f]):>9.1f} "
          f"{np.mean([x['seconds_per_1k'] for x in f]):>6.2f}")

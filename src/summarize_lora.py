"""One table of all LoRA runs: accuracy mean ± std over folds (and seeds), cost per fold.

Usage (from the project root):
    python src/summarize_lora.py
"""
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

groups = defaultdict(list)
for path in sorted((ROOT / "results" / "lora").glob("*/summary.json")):
    s = json.loads(path.read_text())
    groups[re.sub(r"_seed\d+$", "", s["setting"])].append(s)

print(f"{'setting':22} {'seeds':>5} {'folds':>5} {'accuracy':>14} {'pred. pos':>9} {'trainable':>10} "
      f"{'trunc.':>6} {'train min':>9} {'GB':>5} {'s / 1k':>6} {'MB':>5}")
for name, runs in groups.items():
    f = [x for r in runs for x in r["folds"].values()]
    acc = 100 * np.array([x["accuracy"] for x in f])
    gb = [x["train_gpu_memory_gb"] for x in f if x["train_gpu_memory_gb"] is not None]
    print(f"{name:22} {len(runs):>5} {len(f):>5} {acc.mean():>8.2f} ± {acc.std():.2f} "
          f"{np.mean([x['positive_share'] for x in f]):>9.3f} {f[0]['trainable_params']:>10,} "
          f"{np.mean([x['truncated_train'] for x in f]):>6.1%} {np.mean([x['train_minutes'] for x in f]):>9.1f} "
          f"{(max(gb) if gb else float('nan')):>5.1f} {np.mean([x['seconds_per_1k'] for x in f]):>6.1f} "
          f"{f[0]['adapter_mb']:>5.1f}")

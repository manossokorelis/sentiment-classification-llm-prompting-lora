"""The baselines of projects 1-2 on the robustness test sets (slide 4), no retraining.

Uses the models trained by src/baselines.py (results/baselines/<system>_seed<s>/models/fold0.pt):
    MLP    project 1: BPE tokenizer (5,000 tokens), log counts, MLP 1x16
    LSTM   project 2: frozen GloVe 300d, LSTM 64, linear, first 400 words
The fold-0 models were trained on folds 1-4, like the Qwen LoRA adapter of src/robust_llm.py, so none of the
IMDB test texts was seen in training. The LSTM only knows the GloVe vectors of words that occur in IMDB (training
and test reviews, as cached by project 2); other words are skipped, which is part of what domain shift costs it.

Writes results/robust/<system>/<set>.json with p(positive) per text, like src/robust_llm.py (seed 0), or
results/robust/<system>_seed<s>/<set>.json for another seed.

Usage (from the project root, after src/baselines.py):
    python src/robust_baselines.py
    python src/robust_baselines.py --seeds 0 1 2
"""
import argparse
import json
from pathlib import Path

import numpy as np

from baselines import OUT as MODELS, SETTINGS, System, default_device

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "robust"
OUT = ROOT / "results" / "robust"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", nargs="+", default=list(SETTINGS), choices=list(SETTINGS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--fold", type=int, default=0, help="the model of this fold (trained on the other four)")
    ap.add_argument("--sets", nargs="+", default=None, help="default: every file in data/robust")
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--models", default=str(MODELS), help="where src/baselines.py saved its runs")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()

    sets = a.sets or sorted(p.stem for p in DATA.glob("*.json"))
    for name in a.systems:
        system = System(name, a.device)
        for seed in a.seeds:
            path = Path(a.models) / f"{name}_seed{seed}" / "models" / f"fold{a.fold}.pt"
            if not path.exists():
                print(f"missing {path}: run src/baselines.py --system {name} --seed {seed} first")
                continue
            model = system.load(path)
            out = Path(a.out) / (name if seed == 0 else f"{name}_seed{seed}")
            out.mkdir(parents=True, exist_ok=True)
            for set_name in sets:
                rows = json.loads((DATA / f"{set_name}.json").read_text())
                p_pos = system.p_positive(model, system.encode([r["text"] for r in rows]))
                labels = np.array([r["label"] for r in rows])
                pred = (p_pos > 0.5).astype(int)
                (out / f"{set_name}.json").write_text(json.dumps(
                    [{"id": r["id"], "label": int(l), "p_positive": round(float(p), 5), "pred": int(y)}
                     for r, l, p, y in zip(rows, labels, p_pos, pred)]))
                print(f"{out.name:11s} {set_name:13s} accuracy {(pred == labels).mean():.3f}, "
                      f"predicted positive {pred.mean():.2f}", flush=True)


if __name__ == "__main__":
    main()

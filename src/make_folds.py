"""Build data/cross_validation_sets.pkl: the IMDB training set in 5 folds, the same folds as projects 1-2.

Same shuffling and splitting as part1.experiment.cross_validation_split (random.seed(0), np.array_split),
so fold i holds exactly the same 5,000 validation reviews as in projects 1 and 2.
Saved in the layout the course scripts expect: [ {fold: {"training": [(text, label)], "validation": [...]}} ].

Usage (from the project root):
    python src/make_folds.py
"""
import html
import itertools
import pickle
import random
import re
from pathlib import Path

import numpy as np
from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "cross_validation_sets.pkl"
K, SEED = 5, 0


def clean(text):
    """IMDB reviews contain HTML line breaks and entities; the LLM should see plain text."""
    text = re.sub(r"<br\s*/?>", " ", html.unescape(text))
    return re.sub(r"\s+", " ", text).strip()


def cross_validation_split(pairs, k, seed):
    random.seed(seed)
    ids = list(range(len(pairs)))
    random.shuffle(ids)
    parts = np.array_split(np.array(ids, dtype=object), k)
    sets = {}
    for i in range(k):
        train_ids = [int(j) for j in itertools.chain.from_iterable(p for n, p in enumerate(parts) if n != i)]
        val_ids = [int(j) for j in parts[i]]
        sets[i] = {
            "training": [pairs[j] for j in train_ids],
            "validation": [pairs[j] for j in val_ids],
            "training_ids": train_ids,
            "validation_ids": val_ids,
        }
    return sets


if __name__ == "__main__":
    ds = load_dataset("mteb/imdb")["train"]
    pairs = [(clean(t), int(l)) for t, l in zip(ds["text"], ds["label"])]
    sets = cross_validation_split(pairs, K, SEED)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "wb") as f:
        pickle.dump([sets], f)
    for i, s in sets.items():
        pos = sum(l for _, l in s["validation"]) / len(s["validation"])
        print(f"fold {i}: {len(s['training'])} training, {len(s['validation'])} validation, {pos:.1%} positive")
    print("saved", OUT)

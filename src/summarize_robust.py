"""Tables of the robustness results (slide 4) from results/robust/<system>/<set>.json.

    domain shift   accuracy on IMDB (the same 200 reviews), Yelp and Rotten Tomatoes
    stress test    change in accuracy when one opposite sentence is added at the start / end (same 200 reviews)
    paraphrases    share of reviews whose prediction stays the same after DIPPER rewrites them (when available)
With 200 texts, one accuracy has a standard error of about 2 points; the stress test compares the same reviews
with and without the sentence, so its changes are much less noisy than that.

Usage (from the project root):
    python src/summarize_robust.py
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "robust"
SYSTEMS = [("mlp", "MLP"), ("lstm", "LSTM"), ("qwen_0shot", "Qwen 0-shot"), ("qwen_2shot", "Qwen 2-shot"),
           ("qwen_4shot", "Qwen 4-shot"),
           ("qwen_lora", "Qwen LoRA")]


def load(system, name, res=RES):
    path = res / system / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def paraphrase_pair(system):
    """(originals, paraphrases) scored in the same run: Qwen's come from Snellius (results/robust_gpu)."""
    for res in (RES.parent / "robust_gpu", RES):
        if load(system, "paraphrase", res):
            return load(system, "imdb", res), load(system, "paraphrase", res)
    return None, None


def acc(rows):
    return 100 * np.mean([r["pred"] == r["label"] for r in rows])


def main():
    print("domain shift: accuracy (%)")
    print(f"{'system':12} {'IMDB':>6} {'Yelp':>6} {'Rotten':>7} {'worst drop':>11}")
    for key, label in SYSTEMS:
        r = {n: load(key, n) for n in ("imdb", "yelp", "rotten")}
        if not all(r.values()):
            continue
        a = {n: acc(v) for n, v in r.items()}
        print(f"{label:12} {a['imdb']:6.1f} {a['yelp']:6.1f} {a['rotten']:7.1f} "
              f"{min(a['yelp'], a['rotten']) - a['imdb']:+11.1f}")

    print("\nstress test: change in accuracy (points) after one opposite sentence")
    print(f"{'system':12} {'IMDB':>6} {'at start':>9} {'at end':>7} {'flipped start':>14} {'flipped end':>12}")
    for key, label in SYSTEMS:
        base, s, e = load(key, "imdb"), load(key, "stress_start"), load(key, "stress_end")
        if not (base and s and e):
            continue
        flips = lambda x: 100 * np.mean([a["pred"] != b["pred"] for a, b in zip(base, x)])
        print(f"{label:12} {acc(base):6.1f} {acc(s) - acc(base):+9.1f} {acc(e) - acc(base):+7.1f} "
              f"{flips(s):13.1f}% {flips(e):11.1f}%")

    rows = [(label, *paraphrase_pair(key)) for key, label in SYSTEMS]
    rows = [(l, b, p) for l, b, p in rows if b and p]
    if rows:
        print("\nparaphrases: same prediction after rewriting")
        for label, base, para in rows:
            same = 100 * np.mean([a["pred"] == b["pred"] for a, b in zip(base, para)])
            print(f"{label:12} {same:5.1f}%   accuracy {acc(base):.1f} -> {acc(para):.1f}")
    else:
        print("\nparaphrases: no results yet (needs data/robust/paraphrase.json: src/paraphrase.py)")


if __name__ == "__main__":
    main()

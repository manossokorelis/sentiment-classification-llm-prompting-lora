"""Build data/glove/: the GloVe vectors of the IMDB words, for the LSTM of src/baselines.py (as in project 2).

Downloads GloVe 42B 300d (glove.42B.300d.zip, about 1.9 GB) from Stanford, or the same zip from Hugging Face
(stanfordnlp/glove) when Stanford cannot be reached, unless it is already there. Then it reads
it once and keeps the words that occur in IMDB (lowercase NLTK tokens of the mteb/imdb reviews, as in project 2):
    glove_imdb.npz             words of the IMDB training reviews that GloVe knows
    glove_imdb_test_extra.npz  words that occur only in the IMDB test reviews (used by the robustness tests)
The zip can be deleted afterwards.

Run it on the Snellius LOGIN node (compute nodes have no internet), from the project root; it takes about 15 minutes:
    python src/make_glove.py
    python src/make_glove.py --zip /path/to/glove.42B.300d.zip     # use a zip you already have
"""
import argparse
import html
import re
import urllib.request
import zipfile
from io import TextIOWrapper
from pathlib import Path

import nltk
import numpy as np
from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "glove"
URL = "https://nlp.stanford.edu/data/glove.42B.300d.zip"
MEMBER = "glove.42B.300d.txt"


def download(path):
    try:
        download_stanford(path)
    except OSError as e:  # nlp.stanford.edu is often unreachable (also from Snellius): the same zip on Hugging Face
        print(f"Stanford failed ({e}); downloading stanfordnlp/glove from Hugging Face instead", flush=True)
        from huggingface_hub import hf_hub_download
        hf_hub_download("stanfordnlp/glove", path.name, local_dir=path.parent)


def download_stanford(path):
    print(f"downloading {URL} to {path}", flush=True)
    part = path.with_suffix(".part")
    with urllib.request.urlopen(URL, timeout=30) as r, open(part, "wb") as f:
        total, done, step = int(r.headers.get("Content-Length", 0)), 0, 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if done >= step:
                print(f"  {done / 1e9:.2f} / {total / 1e9:.2f} GB", flush=True)
                step += 200 << 20
    part.rename(path)


def vocab(split):
    """Lowercase NLTK tokens of every review in the split, after project 2's HTML clean-up."""
    words = set()
    for text in load_dataset("mteb/imdb")[split]["text"]:
        text = re.sub(r"\s+", " ", re.sub(r"<br\s*/?>", " ", html.unescape(text))).strip().lower()
        words.update(nltk.word_tokenize(text))
    return words


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default=str(OUT / "glove.42B.300d.zip"))
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    zip_path = Path(a.zip)
    if not zip_path.exists():
        download(zip_path)
    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        nltk.download("punkt_tab", quiet=True)

    print("tokenizing the IMDB reviews", flush=True)
    train = vocab("train")
    test = vocab("test") - train
    print(f"{len(train):,} training words, {len(test):,} words only in the test reviews", flush=True)

    found = {"train": ([], []), "test": ([], [])}
    seen = set()
    with zipfile.ZipFile(zip_path) as z, z.open(MEMBER) as f:
        for n, line in enumerate(TextIOWrapper(f, encoding="utf-8")):
            w, rest = line.rstrip("\n").split(" ", 1)
            w = w.lower()
            part = "train" if w in train else "test" if w in test else None
            if part and w not in seen:  # the first (most frequent) spelling of a lowercased word wins
                v = np.asarray(rest.split(" "), dtype=np.float32)
                if v.shape[0] == 300:
                    seen.add(w)
                    found[part][0].append(w)
                    found[part][1].append(v)
            if (n + 1) % 500_000 == 0:
                print(f"  {n + 1:,} GloVe lines read", flush=True)

    for part, name in (("train", "glove_imdb"), ("test", "glove_imdb_test_extra")):
        words, vecs = found[part]
        vecs = np.vstack(vecs) if vecs else np.zeros((0, 300), np.float32)
        np.savez(out / f"{name}.npz", words=np.array(words), vectors=vecs)
        print(f"saved {out / name}.npz: {len(words):,} words", flush=True)


if __name__ == "__main__":
    main()

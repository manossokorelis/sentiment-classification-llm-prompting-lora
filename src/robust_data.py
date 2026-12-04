"""Test sets for the robustness experiments (slide 4, question 4). No model is involved here.

Writes data/robust/<set>.json, each a list of {"id", "text", "label"} (label 0 = negative, 1 = positive):
    yelp.json          domain shift: 200 Yelp restaurant reviews (100 per class, test split)
    rotten.json        domain shift: 200 one-sentence Rotten Tomatoes critic quotes (100 per class, test split)
    imdb.json          200 IMDB reviews from the fold-0 validation set (100 per class), at most 250 words
    stress_start.json  the same 200 with one opposite-polarity side remark put at the START
    stress_end.json    the same 200 with the remark put at the END
The paraphrases of imdb.json (paraphrase.json) need DIPPER (11B) on a GPU: src/paraphrase.py.

Why at most 250 words: the LSTM reads the first 400 words and LoRA was trained on 512 tokens, so a sentence
added at the end of a long review could fall outside what a model reads; short reviews keep the test fair.
The fold-0 models (trained on folds 1-4) never saw these reviews.

Usage (from the project root):
    python src/robust_data.py
"""
import json
import pickle
import random
import re
from pathlib import Path

from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "robust"
N_PER_CLASS = 100
MAX_WORDS = 250
SEED = 0

# one sentence about a side aspect, with the opposite polarity of the review; the verdict stays the same
POSITIVE_ASIDES = [  # put into NEGATIVE reviews
    "The soundtrack is wonderful, though.", "The cinematography is beautiful, I will give it that.",
    "The costumes are gorgeous.", "One of the supporting actors is genuinely excellent.",
    "The opening credits look fantastic.", "The set design is impressive.", "The lead actress has a lovely voice.",
    "Some of the landscape shots are stunning.", "The score is really beautiful.", "The special effects are well done.",
    "The dog in it is adorable.", "The lighting in a few scenes is superb.", "The theme song is catchy and fun.",
    "The period details are lovingly recreated.", "The editing of the first chase scene is great.",
    "The makeup work is excellent.", "I loved the colour palette.", "The cameo near the end made me smile.",
    "The poster is brilliant.", "The locations deserve praise.",
]
NEGATIVE_ASIDES = [  # put into POSITIVE reviews
    "The soundtrack is awful, though.", "The popcorn at my cinema was terrible.", "The subtitles were badly timed.",
    "One supporting actor is really wooden.", "The opening credits are ugly.", "The DVD menu is horrible.",
    "The poster is dreadful.", "The theme song is annoying.", "A few of the special effects look cheap.",
    "The costumes are bland.", "The trailer was misleading and boring.", "The sound mixing is poor in places.",
    "The title is terrible.", "One scene drags badly.", "The makeup in one scene is laughable.",
    "The seats in the theatre were uncomfortable.", "The colour grading is dull.",
    "The cameo near the end is pointless.", "The runtime is a bit too long.", "The sequel bait at the end is irritating.",
]


def clean(text):
    text = re.sub(r"\\n|\n", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def balanced(pairs, n, rng):
    """n texts per class, in a fixed random order."""
    out = []
    for label in (0, 1):
        out += rng.sample([p for p in pairs if p[1] == label], n)
    rng.shuffle(out)
    return out


def save(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(rows, indent=1))
    pos = sum(r["label"] for r in rows)
    words = sum(len(r["text"].split()) for r in rows) / len(rows)
    print(f"{name:13s} {len(rows)} texts, {pos} positive, {words:.0f} words on average")


def main():
    rng = random.Random(SEED)

    ds = load_dataset("fancyzhx/yelp_polarity", split="test")  # label 0 = 1-2 stars, 1 = 4-5 stars
    yelp = balanced([(clean(t), int(l)) for t, l in zip(ds["text"], ds["label"])], N_PER_CLASS, rng)
    save("yelp", [{"id": i, "text": t, "label": l} for i, (t, l) in enumerate(yelp)])

    ds = load_dataset("cornell-movie-review-data/rotten_tomatoes", split="test")
    rotten = balanced([(clean(t), int(l)) for t, l in zip(ds["text"], ds["label"])], N_PER_CLASS, rng)
    save("rotten", [{"id": i, "text": t, "label": l} for i, (t, l) in enumerate(rotten)])

    with open(ROOT / "data" / "cross_validation_sets.pkl", "rb") as f:
        val = pickle.load(f)[0][0]["validation"]
    short = [(t, l) for t, l in val if len(t.split()) <= MAX_WORDS]
    imdb = balanced(short, N_PER_CLASS, rng)
    save("imdb", [{"id": i, "text": t, "label": l} for i, (t, l) in enumerate(imdb)])

    asides = [rng.choice(POSITIVE_ASIDES if l == 0 else NEGATIVE_ASIDES) for _, l in imdb]
    save("stress_start", [{"id": i, "text": f"{a} {t}", "label": l, "aside": a}
                          for i, ((t, l), a) in enumerate(zip(imdb, asides))])
    save("stress_end", [{"id": i, "text": f"{t} {a}", "label": l, "aside": a}
                        for i, ((t, l), a) in enumerate(zip(imdb, asides))])


if __name__ == "__main__":
    main()

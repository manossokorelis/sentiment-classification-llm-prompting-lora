"""Paraphrases for the robustness experiment (slide 4): DIPPER rewrites the 200 IMDB reviews of data/robust/imdb.json.

DIPPER (Krishna et al., 2023; kalpeshk2011/dipper-paraphraser-xxl, T5-XXL, 11B) rewrites a text a few sentences at
a time, given the text it has already written as context. We use lexical diversity 40 and order diversity 20 (some
words and some word order change, the meaning stays) and its own sampling settings (top-p 0.75), as in plan.md.
Reviews are rewritten in windows of 3 sentences; all reviews are done together, one window at a time, so the GPU
works on a batch instead of one review.

Writes data/robust/paraphrase.json: a list of {"id", "text", "label", "original"}, the same ids and labels as
imdb.json. Then src/robust_llm.py and src/robust_baselines.py score it like every other set, and
src/summarize_robust.py reports the share of reviews whose prediction stays the same.

Needs one A100 (11B in bfloat16 is 22 GB) and the model in the Hugging Face cache (download it on the login node,
see docs/snellius.md). Usage (from the project root):
    sbatch jobs/single/dipper.sh
    python src/paraphrase.py --limit 4      # a quick check
"""
import argparse
import json
import time
from pathlib import Path

import nltk
import torch
from transformers import T5ForConditionalGeneration, T5Tokenizer

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "robust"
MODEL = "kalpeshk2011/dipper-paraphraser-xxl"
TOKENIZER = "google/t5-v1_1-xxl"  # DIPPER uses the T5 v1.1 tokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lex", type=int, default=40, choices=[0, 20, 40, 60, 80, 100], help="lexical diversity")
    ap.add_argument("--order", type=int, default=20, choices=[0, 20, 40, 60, 80, 100], help="order diversity")
    ap.add_argument("--window", type=int, default=3, help="sentences rewritten at a time")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None, help="only the first reviews (for a test)")
    ap.add_argument("--src", default=str(DATA / "imdb.json"))
    ap.add_argument("--out", default=str(DATA / "paraphrase.json"))
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    rows = json.loads(Path(a.src).read_text())[: a.limit]
    tok = T5Tokenizer.from_pretrained(TOKENIZER, legacy=True)
    model = T5ForConditionalGeneration.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda").eval()
    codes = f"lexical = {100 - a.lex}, order = {100 - a.order}"  # DIPPER's codes are 100 minus the diversity

    windows = []  # per review: its sentences in windows of a.window
    for r in rows:
        sents = nltk.sent_tokenize(" ".join(r["text"].split()))
        windows.append([" ".join(sents[i:i + a.window]) for i in range(0, len(sents), a.window)])
    written = [""] * len(rows)  # the paraphrase so far, which is also the context for the next window
    start = time.time()
    for w in range(max(map(len, windows))):
        todo = [i for i in range(len(rows)) if w < len(windows[i])]
        todo.sort(key=lambda i: len(written[i]) + len(windows[i][w]))  # similar lengths in one batch: less padding
        for b in range(0, len(todo), a.batch):
            ids = todo[b:b + a.batch]
            inputs = [f"{codes}{' ' + written[i] if written[i] else ''} <sent> {windows[i][w]} </sent>" for i in ids]
            enc = tok(inputs, return_tensors="pt", padding=True).to("cuda")
            with torch.inference_mode():
                out = model.generate(**enc, do_sample=True, top_p=0.75, top_k=0, max_new_tokens=512)
            for i, text in zip(ids, tok.batch_decode(out, skip_special_tokens=True)):
                written[i] = f"{written[i]} {text.strip()}".strip()
        print(f"window {w + 1}: {len(todo)} reviews, {time.time() - start:.0f} s", flush=True)

    result = [{"id": r["id"], "text": p, "label": r["label"], "original": r["text"]} for r, p in zip(rows, written)]
    Path(a.out).write_text(json.dumps(result, indent=1))
    ratio = sum(len(p.split()) for p in written) / sum(len(r["text"].split()) for r in rows)
    print(f"saved {a.out}: {len(result)} reviews, paraphrases are {ratio:.2f}x as long as the originals")
    for r in result[:3]:
        print(f"\nORIGINAL   {r['original'][:400]}\nPARAPHRASE {r['text'][:400]}")


if __name__ == "__main__":
    main()

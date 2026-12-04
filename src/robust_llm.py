"""Qwen on the robustness test sets (slide 4): 0-shot, 4-shot and LoRA, no retraining.

Same decision rule as everywhere else: score "negative" vs "positive" as the next word.
    Qwen 0-shot   plain instruction
    Qwen 2-shot   plain instruction + the 2 interleaved demonstrations of fold 0, seed 0 (as in src/score.py)
    Qwen 4-shot   plain instruction + the 4 interleaved demonstrations of fold 0, seed 0
    Qwen LoRA     the fold-0 adapter of r8_len512_nall_seed0 (trained on folds 1-4)
Texts are not truncated (the longest test text is far below the model's limit).

Reads every data/robust/<set>.json and writes results/robust/<system>/<set>.json with p(positive) per text.

Usage (from the project root; runs on a laptop, uses the Mac GPU when there is one):
    python src/robust_llm.py
    python src/robust_llm.py --systems qwen_0shot --sets yelp rotten
    sbatch jobs/single/robust_llm.sh --sets imdb paraphrase --out results/robust_gpu     # on Snellius
"""
import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from finetune import encode, prompt_parts
from score import INSTRUCTIONS, MODEL, label_token_ids, pick_demos, score_ids, system_prompt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "robust"
OUT = ROOT / "results" / "robust"
ADAPTER = ROOT / "results" / "lora" / "r8_len512_nall_seed0" / "adapters" / "fold0"
SYSTEMS = ["qwen_0shot", "qwen_2shot", "qwen_4shot", "qwen_lora"]


def default_device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", nargs="+", default=SYSTEMS, choices=SYSTEMS)
    ap.add_argument("--sets", nargs="+", default=None, help="default: every file in data/robust")
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--max_tokens", type=int, default=8192, help="padded tokens per batch")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()

    sets = a.sets or sorted(p.stem for p in DATA.glob("*.json"))
    tok = AutoTokenizer.from_pretrained(MODEL)
    label_ids = label_token_ids(tok)
    dtype = torch.bfloat16 if a.device == "cuda" else torch.float32
    with open(ROOT / "data" / "cross_validation_sets.pkl", "rb") as f:
        train0 = pickle.load(f)[0][0]["training"]

    for system in a.systems:
        model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=dtype).to(a.device).eval()
        if system == "qwen_lora":
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, ADAPTER).eval()
            lm = model.get_base_model()  # the LoRA layers live inside it
            before, after = prompt_parts(tok, INSTRUCTIONS["plain"])
            to_ids = lambda texts: encode(tok, texts, before, after, max_length=100_000)[0]
        else:
            lm = model
            k = int(system.split("_")[1][0])  # qwen_0shot -> 0, qwen_2shot -> 2, qwen_4shot -> 4
            demos = pick_demos(train0, k, "interleaved", 0, 0, 120) if k else []
            system_text = system_prompt(INSTRUCTIONS["plain"], demos)

            def to_ids(texts):
                prompts = [tok.apply_chat_template(
                    [{"role": "system", "content": system_text}, {"role": "user", "content": f"Input: {t}\nAnswer:"}],
                    tokenize=False, add_generation_prompt=True) for t in texts]
                return [tok(p, add_special_tokens=False)["input_ids"] for p in prompts]

        for name in sets:
            rows = json.loads((DATA / f"{name}.json").read_text())
            start = time.time()
            p_pos, mass = score_ids(lm, to_ids([r["text"] for r in rows]), label_ids, tok.pad_token_id, a.device,
                                    a.max_tokens, max_batch=32)
            labels = np.array([r["label"] for r in rows])
            pred = (p_pos > 0.5).astype(int)
            out = Path(a.out) / system
            out.mkdir(parents=True, exist_ok=True)
            (out / f"{name}.json").write_text(json.dumps(
                [{"id": r["id"], "label": int(l), "p_positive": round(float(p), 5), "pred": int(y)}
                 for r, l, p, y in zip(rows, labels, p_pos, pred)]))
            print(f"{system:11s} {name:13s} accuracy {(pred == labels).mean():.3f}, predicted positive {pred.mean():.2f}, "
                  f"label mass {mass.mean():.3f}, {time.time() - start:.0f} s", flush=True)
        del model, lm
        if a.device == "mps":
            torch.mps.empty_cache()


if __name__ == "__main__":
    main()

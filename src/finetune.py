"""LoRA fine-tuning of Qwen2.5-0.5B-Instruct on the IMDB folds (slide 2, question 2).

Same prompt as 0-shot prompting (plain instruction, review as user turn). The model is trained to put the
label word ("negative" / "positive") as the next token: cross-entropy on that one token, with the prompt
masked out. Evaluation scores the two words exactly as src/score.py does, so 0-shot and LoRA are compared
with the same decision rule.

One run = one setting (rank r, max length, training reviews, epochs, lr, seed) on all 5 folds. Output in
results/lora/<setting>/:
    fold{i}.json        p(positive), label and prediction per validation review
    summary.json        accuracy, share predicted positive, training time, GPU memory, trainable weights, ...
    adapters/fold{i}/   the LoRA adapter (a few MB), for the robustness tests later

Usage (from the project root):
    python src/finetune.py --r 8 --max_length 512                    # all 19,923 training reviews
    python src/finetune.py --r 8 --max_length 512 --train_size 1000
    python src/finetune.py --folds 0 --train_size 64 --limit 64 --device cpu   # quick local check
"""
import argparse
import json
import math
import pickle
import random
import time
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from score import INSTRUCTIONS, LABELS, MODEL, label_token_ids, last_token_logp, score_ids

ROOT = Path(__file__).resolve().parents[1]
SENTINEL = "<<<REVIEW>>>"


def prompt_parts(tok, instruction):
    """Token ids of the chat prompt before and after the review, so the review alone can be truncated."""
    text = tok.apply_chat_template(
        [{"role": "system", "content": instruction}, {"role": "user", "content": f"Input: {SENTINEL}\nAnswer:"}],
        tokenize=False, add_generation_prompt=True,
    )
    before, after = text.split(SENTINEL)
    return tok(before, add_special_tokens=False)["input_ids"], tok(after, add_special_tokens=False)["input_ids"]


def encode(tok, texts, before, after, max_length):
    """Prompt ids per review; reviews that do not fit lose their END (where the verdict often is)."""
    room = max_length - len(before) - len(after)
    reviews = tok(list(texts), add_special_tokens=False)["input_ids"]
    truncated = np.array([len(r) > room for r in reviews])
    return [before + r[:room] + after for r in reviews], truncated


def train_batches(lengths, batch_size, rng):
    """Shuffled batches; within groups of 32 batches, similar lengths go together to save padding."""
    order = rng.permutation(len(lengths))
    group = batch_size * 32
    out = []
    for g in range(0, len(order), group):
        chunk = sorted(order[g : g + group], key=lambda i: lengths[i])
        out += [chunk[i : i + batch_size] for i in range(0, len(chunk), batch_size)]
    rng.shuffle(out)
    return out


def train_fold(model, tok, encoded, labels, answer_ids, a, device):
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    rng = np.random.default_rng(a.seed)
    lengths = np.array([len(e) for e in encoded])
    steps = [b for _ in range(a.epochs) for b in train_batches(lengths, a.batch_size, rng)]
    warmup = max(1, int(0.03 * len(steps)))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * max(0.0, (len(steps) - s) / max(1, len(steps) - warmup)))
    lm = model.get_base_model()  # the LoRA layers live inside it
    model.train()
    running = []
    for step, b in enumerate(steps):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            logp = last_token_logp(lm, [encoded[i] for i in b], tok.pad_token_id, device)
        target = torch.tensor([answer_ids[labels[i]] for i in b], device=device)
        loss = torch.nn.functional.nll_loss(logp, target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        running.append(loss.item())
        if (step + 1) % 100 == 0 or step + 1 == len(steps):
            print(f"  step {step + 1}/{len(steps)}  loss {np.mean(running[-100:]):.4f}", flush=True)
    model.eval()
    return len(steps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r", type=int, default=8, help="LoRA rank")
    ap.add_argument("--alpha", type=int, default=16, help="LoRA alpha (course default); the update is scaled by alpha / r")
    ap.add_argument("--max_length", type=int, default=512, help="prompt tokens; longer reviews lose their end")
    ap.add_argument("--train_size", type=int, default=None, help="training reviews per fold (default: all), balanced")
    ap.add_argument("--seed", type=int, default=0, help="LoRA initialisation, training subset and order")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--instruction", choices=list(INSTRUCTIONS), default="plain")
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--data", default=str(ROOT / "data" / "cross_validation_sets.pkl"))
    ap.add_argument("--out", default=str(ROOT / "results" / "lora"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--limit", type=int, default=None, help="only the first N validation reviews (for testing)")
    a = ap.parse_args()

    n = "all" if a.train_size is None else str(a.train_size)
    # epochs and lr appear in the name only when they differ from the base (1 epoch, lr 2e-4), so earlier names stay
    extra = (f"_ep{a.epochs}" if a.epochs != 1 else "") + (f"_lr{a.lr:g}" if a.lr != 2e-4 else "")
    name = f"r{a.r}_len{a.max_length}_n{n}{extra}_seed{a.seed}"
    out = Path(a.out) / name
    out.mkdir(parents=True, exist_ok=True)
    print(f"setting {name} on folds {a.folds}, device {a.device}", flush=True)

    with open(a.data, "rb") as f:
        sets = pickle.load(f)[0]
    tok = AutoTokenizer.from_pretrained(MODEL)
    label_ids = label_token_ids(tok)
    # the token the model should produce right after "assistant\n": the label word without a leading space
    answer_ids = [tok.encode(w, add_special_tokens=False)[0] for w in LABELS]
    before, after = prompt_parts(tok, INSTRUCTIONS[a.instruction])
    dtype = torch.bfloat16 if a.device == "cuda" else torch.float32
    lora = LoraConfig(r=a.r, lora_alpha=a.alpha, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])

    summary = {"setting": name, "args": vars(a), "folds": {}}
    for fold in a.folds:
        random.seed(a.seed)
        torch.manual_seed(a.seed)
        train = sets[fold]["training"]
        if a.train_size is not None:  # balanced subset
            rng = random.Random(1000 * a.seed + fold)
            neg = [p for p in train if p[1] == 0]
            pos = [p for p in train if p[1] == 1]
            train = rng.sample(neg, a.train_size // 2) + rng.sample(pos, a.train_size - a.train_size // 2)
        val = sets[fold]["validation"][: a.limit]

        base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=dtype).to(a.device)
        model = get_peft_model(base, lora)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

        enc_train, trunc_train = encode(tok, [t for t, _ in train], before, after, a.max_length)
        labels_train = [l for _, l in train]
        if a.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        start = time.time()
        steps = train_fold(model, tok, enc_train, labels_train, answer_ids, a, a.device)
        train_seconds = time.time() - start
        train_gb = torch.cuda.max_memory_allocated() / 1e9 if a.device == "cuda" else None

        enc_val, trunc_val = encode(tok, [t for t, _ in val], before, after, a.max_length)
        start = time.time()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=a.device == "cuda"):
            p_pos, mass = score_ids(model.get_base_model(), enc_val, label_ids, tok.pad_token_id, a.device,
                                    max_tokens=32768, max_batch=64)
        eval_seconds = time.time() - start

        adapter_dir = out / "adapters" / f"fold{fold}"
        model.save_pretrained(adapter_dir)
        adapter_mb = sum(f.stat().st_size for f in adapter_dir.rglob("*") if f.is_file()) / 1e6

        labels = np.array([l for _, l in val])
        pred = (p_pos > 0.5).astype(int)
        res = {
            "accuracy": float((pred == labels).mean()),
            "positive_share": float(pred.mean()),
            "label_mass": float(mass.mean()),
            "n_train": len(train),
            "n": len(val),
            "steps": steps,
            "trainable_params": trainable,
            "adapter_mb": round(adapter_mb, 2),
            "truncated_train": float(trunc_train.mean()),
            "truncated_val": float(trunc_val.mean()),
            "train_minutes": round(train_seconds / 60, 2),
            "train_gpu_memory_gb": round(train_gb, 2) if train_gb is not None else None,
            "seconds_per_1k": round(1000 * eval_seconds / len(val), 1),
        }
        summary["folds"][fold] = res
        rows = [{"p_positive": round(float(p), 5), "label": int(l), "pred": int(y)} for p, l, y in zip(p_pos, labels, pred)]
        (out / f"fold{fold}.json").write_text(json.dumps(rows))
        print(f"fold {fold}: accuracy {res['accuracy']:.4f}, predicted positive {res['positive_share']:.3f}, "
              f"label mass {res['label_mass']:.3f}, {res['train_minutes']} min training, {res['train_gpu_memory_gb']} GB, "
              f"{trainable:,} trainable, {res['truncated_train']:.1%} truncated", flush=True)
        del model, base
        if a.device == "cuda":
            torch.cuda.empty_cache()

    acc = [r["accuracy"] for r in summary["folds"].values()]
    summary["mean_accuracy"], summary["std_accuracy"] = float(np.mean(acc)), float(np.std(acc))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"{name}: {100 * np.mean(acc):.2f} ± {100 * np.std(acc):.2f} over {len(acc)} folds")


if __name__ == "__main__":
    main()

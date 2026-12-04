"""0-shot and few-shot prompting by scoring the two label words (slide 1, question 1).

No text is generated. For every review we build the chat prompt, run one forward pass and read the
next-token probabilities of "negative" and "positive". The larger one is the prediction, so every review
gets an answer, and p(positive) is kept for calibration and abstention later (slide 5).

One run = one setting (model, instruction, k, order, seed) on all 5 folds. Output in results/prompting/<setting>/:
    fold{i}.json   p(positive), label and prediction per validation review
    summary.json   accuracy, share predicted positive, time and GPU memory per fold

Usage (from the project root):
    python src/score.py --instruction plain --k 0
    python src/score.py --instruction plain --k 4 --order interleaved --seed 1
    python src/score.py --k 4 --folds 0 --limit 64 --device cpu      # quick local check
    python src/score.py --model HuggingFaceTB/SmolLM2-1.7B-Instruct  # another LLM, same 0-shot prompt
"""
import argparse
import json
import pickle
import random
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
LABELS = ("negative", "positive")  # label 0, label 1

MAIN = "Is this movie review negative or positive? Answer with one word."
INSTRUCTIONS = {
    "plain": MAIN,
    "persona": "You are a film critic. " + MAIN,
    "definitions": MAIN + " Negative: did not like the film. Positive: liked it.",
}


def setting_name(a):
    # another model than Qwen2.5-0.5B gets its name in front, e.g. SmolLM2-1.7B-Instruct_plain_k0; Qwen's names stay
    prefix = "" if a.model == MODEL else a.model.split("/")[-1] + "_"
    if a.k == 0:  # no demonstrations, so the order changes nothing; seeds 1, 2 are reruns (as for every other setting)
        return prefix + (f"{a.instruction}_k0" if a.seed == 0 else f"{a.instruction}_k0_seed{a.seed}")
    return prefix + f"{a.instruction}_k{a.k}_{a.order}_seed{a.seed}"


def pick_demos(training, k, order, seed, fold, max_words):
    """k/2 short reviews per class from this fold's training set, in the requested order."""
    rng = random.Random(1000 * seed + fold)
    short = [(t, l) for t, l in training if len(t.split()) <= max_words]
    neg = rng.sample([p for p in short if p[1] == 0], k // 2)
    pos = rng.sample([p for p in short if p[1] == 1], k // 2)
    if order == "neg_first":
        return neg + pos
    if order == "pos_first":
        return pos + neg
    return [d for pair in zip(neg, pos) for d in pair]  # interleaved: neg, pos, neg, pos, ...


def system_prompt(instruction, demos):
    if not demos:
        return instruction
    lines = [instruction, "", "Here are some examples:"]
    for text, label in demos:
        lines += [f"Input: {text}", f"Answer: {LABELS[label]}"]
    return "\n".join(lines)


def label_token_ids(tok):
    """First token of each spelling the model might start its answer with, per label."""
    ids = []
    for word in LABELS:
        variants = {word, word.capitalize(), " " + word, " " + word.capitalize()}
        ids.append(sorted({tok.encode(v, add_special_tokens=False)[0] for v in variants}))
    assert not set(ids[0]) & set(ids[1]), f"label tokens overlap: {ids}"
    return ids


def batches(lengths, max_tokens, max_batch):
    """Longest prompts first; each batch stays under max_tokens after padding."""
    order = np.argsort(lengths)[::-1]
    batch, longest = [], 0
    for i in order:
        longest_new = max(longest, lengths[i])
        if batch and (longest_new * (len(batch) + 1) > max_tokens or len(batch) == max_batch):
            yield batch
            batch, longest_new = [], lengths[i]
        batch.append(int(i))
        longest = longest_new
    if batch:
        yield batch


def last_token_logp(lm, ids_list, pad_id, device):
    """Log-probabilities of the next token after each prompt (a list of token-id lists), in one padded batch.

    `lm` is a causal LM (for a LoRA model: model.get_base_model(), which has the adapters inside).
    Only the last position goes through the output layer, which saves a lot of memory."""
    lengths = torch.tensor([len(x) for x in ids_list])
    ids = torch.full((len(ids_list), int(lengths.max())), pad_id, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for row, x in enumerate(ids_list):  # right padding: real tokens first, so positions need no fixing
        ids[row, : len(x)] = torch.tensor(x)
        mask[row, : len(x)] = 1
    hidden = lm.model(input_ids=ids.to(device), attention_mask=mask.to(device)).last_hidden_state
    last = hidden[torch.arange(len(ids_list)), lengths - 1]
    return torch.log_softmax(lm.get_output_embeddings()(last).float(), dim=-1)


@torch.inference_mode()
def score_ids(lm, encoded, label_ids, pad_id, device, max_tokens, max_batch):
    """p(positive) per prompt, renormalised over the two labels, and the probability mass on the label tokens."""
    lengths = np.array([len(e) for e in encoded])
    p_pos = np.zeros(len(encoded))
    mass = np.zeros(len(encoded))
    for b in batches(lengths, max_tokens, max_batch):
        logp = last_token_logp(lm, [encoded[i] for i in b], pad_id, device)
        neg = torch.logsumexp(logp[:, label_ids[0]], dim=-1)
        pos = torch.logsumexp(logp[:, label_ids[1]], dim=-1)
        p_pos[b] = torch.sigmoid(pos - neg).cpu().numpy()
        mass[b] = (neg.exp() + pos.exp()).cpu().numpy()
    return p_pos, mass


def score(model, tok, prompts, label_ids, device, max_tokens, max_batch):
    encoded = [tok(p, add_special_tokens=False)["input_ids"] for p in prompts]
    return score_ids(model, encoded, label_ids, tok.pad_token_id, device, max_tokens, max_batch)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL, help="Hugging Face id of a chat (instruct) model")
    ap.add_argument("--instruction", choices=list(INSTRUCTIONS), default="plain")
    ap.add_argument("--k", type=int, default=0, help="number of demonstrations, even (half per class)")
    ap.add_argument("--order", choices=["interleaved", "neg_first", "pos_first"], default="interleaved")
    ap.add_argument("--seed", type=int, default=0, help="which demonstrations are drawn")
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--demo_words", type=int, default=120, help="demonstrations are reviews of at most this many words")
    ap.add_argument("--data", default=str(ROOT / "data" / "cross_validation_sets.pkl"))
    ap.add_argument("--out", default=str(ROOT / "results" / "prompting"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--max_tokens", type=int, default=32768, help="padded tokens per batch")
    ap.add_argument("--max_batch", type=int, default=64)
    ap.add_argument("--limit", type=int, default=None, help="only the first N validation reviews (for testing)")
    a = ap.parse_args()
    assert a.k % 2 == 0, "k must be even: half negative, half positive demonstrations"

    name = setting_name(a)
    out = Path(a.out) / name
    out.mkdir(parents=True, exist_ok=True)
    print(f"setting {name} on folds {a.folds}, device {a.device}", flush=True)

    with open(a.data, "rb") as f:
        sets = pickle.load(f)[0]
    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:  # e.g. Llama 3.2: padding is masked out, so any token will do
        tok.pad_token = tok.eos_token
    dtype = torch.bfloat16 if a.device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=dtype).to(a.device).eval()
    label_ids = label_token_ids(tok)
    print("label token ids", {w: [(i, tok.decode([i])) for i in ids] for w, ids in zip(LABELS, label_ids)})

    summary = {"setting": name, "args": vars(a), "folds": {}}
    for fold in a.folds:
        data = sets[fold]
        val = data["validation"][: a.limit]
        demos = pick_demos(data["training"], a.k, a.order, a.seed, fold, a.demo_words) if a.k else []
        system = system_prompt(INSTRUCTIONS[a.instruction], demos)
        prompts = [
            tok.apply_chat_template(
                [{"role": "system", "content": system}, {"role": "user", "content": f"Input: {text}\nAnswer:"}],
                tokenize=False, add_generation_prompt=True,
            )
            for text, _ in val
        ]
        if a.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        start = time.time()
        p_pos, mass = score(model, tok, prompts, label_ids, a.device, a.max_tokens, a.max_batch)
        seconds = time.time() - start

        labels = np.array([l for _, l in val])
        pred = (p_pos > 0.5).astype(int)
        res = {
            "accuracy": float((pred == labels).mean()),
            "positive_share": float(pred.mean()),
            "label_mass": float(mass.mean()),
            "n": len(val),
            "seconds": round(seconds, 1),
            "seconds_per_1k": round(1000 * seconds / len(val), 1),
            "gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if a.device == "cuda" else None,
            "demos": [{"label": LABELS[l], "text": t} for t, l in demos],
        }
        summary["folds"][fold] = res
        rows = [{"p_positive": round(float(p), 5), "label": int(l), "pred": int(y)} for p, l, y in zip(p_pos, labels, pred)]
        (out / f"fold{fold}.json").write_text(json.dumps(rows))
        print(f"fold {fold}: accuracy {res['accuracy']:.4f}, predicted positive {res['positive_share']:.3f}, "
              f"label mass {res['label_mass']:.3f}, {res['seconds']} s, {res['gpu_memory_gb']} GB", flush=True)

    acc = [r["accuracy"] for r in summary["folds"].values()]
    summary["mean_accuracy"], summary["std_accuracy"] = float(np.mean(acc)), float(np.std(acc))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"{name}: {100 * np.mean(acc):.2f} ± {100 * np.std(acc):.2f} over {len(acc)} folds")


if __name__ == "__main__":
    main()

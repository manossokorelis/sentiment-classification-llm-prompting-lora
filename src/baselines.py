"""The baselines of projects 1-2, retrained here on the SAME 5 folds as Qwen, with 3 seeds (question 3).

    mlp    project 1: BPE tokenizer (5,000 tokens, trained in project 1), log counts, MLP 1x16 (ReLU, dropout 0.1),
           AdamW lr 1e-4, weight decay 1e-4, batch 64, 10 epochs                                    (88.2% there)
    lstm   project 2: frozen GloVe 300d, LSTM 64 units, last hidden state, dropout 0.1, linear layer to 2 classes,
           first 400 words, AdamW lr 1e-3, weight decay 1e-4, batch 64, at most 30 epochs, patience 3 (89.2% there)
Both keep the epoch with the lowest validation loss, as in projects 1-2.

Folds: data/cross_validation_sets.pkl, the seed-0 split of projects 1-2 that every Qwen run uses. The seed here
sets the initialisation, batch order and dropout. In projects 1-2 the seed also reshuffled the folds; here the
folds stay fixed so every system is scored on the same 5 x 4,981 reviews and can be compared fold by fold.

One run = one system and one seed on all 5 folds. Output in results/baselines/<system>_seed<s>/:
    fold{i}.json       p(positive), label and prediction per validation review (as src/score.py)
    summary.json       accuracy, share predicted positive, best epoch, training time, time per 1k reviews
    models/fold{i}.pt  the weights (for the robustness tests: src/robust_baselines.py)

Needs:
    data/BPE_tokenizer_vs_5000_mf_2.json                     (copied from project 1)
    data/glove/glove_imdb.npz, data/glove/glove_imdb_test_extra.npz
        GloVe vectors of the IMDB training and test words, built by src/make_glove.py (the same files project 2 cached
        in its data/cache/); a word without a vector is skipped, as in project 2. Locally the project 2 folder next to
        this one is used when data/glove is missing.
    NLTK punkt_tab (python -c "import nltk; nltk.download('punkt_tab')", once, on a machine with internet)

Usage (from the project root):
    python src/baselines.py --system mlp --seed 0
    python src/baselines.py --system lstm --seed 1
    python src/baselines.py --system lstm --folds 0 --train_limit 2000 --limit 500 --epochs 2   # quick local check
"""
import argparse
import html
import json
import pickle
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER = ROOT / "data" / "BPE_tokenizer_vs_5000_mf_2.json"
GLOVE_DIRS = [ROOT / "data" / "glove", ROOT.parent / "sentiment-classification-embeddings-lstm" / "data" / "cache"]
OUT = ROOT / "results" / "baselines"

SETTINGS = {
    "mlp": dict(hidden=16, dropout=0.1, lr=1e-4, weight_decay=1e-4, batch_size=64, epochs=10, patience=None),
    "lstm": dict(hidden=64, dropout=0.1, lr=1e-3, weight_decay=1e-4, batch_size=64, epochs=30, patience=3, maxlen=400),
}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def default_device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


# ---------------------------------------------------------------- project 1: BPE log counts + MLP

class MLPEncoder:
    """Project 1's LogCounts encoder: log(1 + count) of every BPE token, a 5,000-d vector per text."""

    def __init__(self):
        from tokenizers import Tokenizer
        self.tokenizer = Tokenizer.from_file(str(TOKENIZER))
        self.dim = self.tokenizer.get_vocab_size()

    def __call__(self, texts):
        x = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, enc in enumerate(self.tokenizer.encode_batch(list(texts))):
            np.add.at(x[row], enc.ids, 1)
        return torch.from_numpy(np.log1p(x))


class MLP(nn.Module):
    """Project 1's SparseMLP (input -> hidden, ReLU, dropout, -> 2 classes), dense input instead of sparse."""

    def __init__(self, input_dim, s):
        super().__init__()
        self.hidden = nn.Linear(input_dim, s["hidden"])
        nn.init.xavier_uniform_(self.hidden.weight)  # as project 1
        nn.init.zeros_(self.hidden.bias)
        self.out = nn.Sequential(nn.ReLU(), nn.Dropout(s["dropout"]), nn.Linear(s["hidden"], 2))

    def forward(self, x):
        return self.out(self.hidden(x))


# ---------------------------------------------------------------- project 2: GloVe + LSTM

def glove_dir():
    for d in GLOVE_DIRS:
        if (d / "glove_imdb.npz").exists():
            return d
    raise FileNotFoundError(f"glove_imdb.npz not found in {[str(d) for d in GLOVE_DIRS]} (see the docstring)")


class LSTMEncoder:
    """Project 2's preprocessing: HTML clean-up, lowercase, NLTK tokens, GloVe index per token (unknown ones skipped)."""

    def __init__(self):
        import nltk
        try:
            nltk.data.find("tokenizers/punkt_tab")
        except LookupError:
            nltk.download("punkt_tab", quiet=True)  # needs internet: do it once on the login node
        self.tokenize = nltk.word_tokenize
        d = glove_dir()
        words, vectors = [], []
        for name in ("glove_imdb", "glove_imdb_test_extra"):  # IMDB training words, then the extra IMDB test words
            f = np.load(d / f"{name}.npz", allow_pickle=False)
            words += list(f["words"])
            vectors.append(f["vectors"])
        self.vectors = np.vstack(vectors).astype(np.float32)
        self.index = {w: i for i, w in enumerate(words)}

    def __call__(self, texts):
        out = []
        for text in texts:
            text = re.sub(r"\s+", " ", re.sub(r"<br\s*/?>", " ", html.unescape(text))).strip().lower()
            ids = [self.index[t] for t in self.tokenize(text) if t in self.index]
            out.append(ids or [self.index["the"]])  # never leave a review empty
        return out


class LSTMClassifier(nn.Module):
    def __init__(self, vectors, s):
        super().__init__()
        self.emb = nn.Embedding.from_pretrained(torch.tensor(vectors), freeze=True)
        self.lstm = nn.LSTM(vectors.shape[1], s["hidden"], batch_first=True)
        self.out = nn.Sequential(nn.Dropout(s["dropout"]), nn.Linear(s["hidden"], 2))

    def forward(self, x, lengths):
        _, (h, _) = self.lstm(pack_padded_sequence(self.emb(x), lengths, batch_first=True, enforce_sorted=False))
        return self.out(h[-1])


def lstm_batch(ids, idx, maxlen):
    seqs = [torch.tensor(ids[i][:maxlen]) for i in idx]
    return pad_sequence(seqs, batch_first=True), torch.tensor([len(q) for q in seqs])


# ---------------------------------------------------------------- both

class System:
    """Encodes texts once, then runs the model on batches of (encoded) texts."""

    def __init__(self, name, device):
        self.name, self.s, self.device = name, SETTINGS[name], device
        self.encoder = MLPEncoder() if name == "mlp" else LSTMEncoder()

    def encode(self, texts):
        return self.encoder(texts)

    def new_model(self):
        if self.name == "mlp":
            return MLP(self.encoder.dim, self.s).to(self.device)
        return LSTMClassifier(self.encoder.vectors, self.s).to(self.device)

    def logits(self, model, enc, idx):
        if self.name == "mlp":
            return model(enc[idx].to(self.device))
        x, lengths = lstm_batch(enc, idx, self.s["maxlen"])
        return model(x.to(self.device), lengths)

    def state(self, model):  # the frozen embedding is GloVe itself: no need to store it
        return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if not k.startswith("emb.")}

    @torch.no_grad()
    def p_positive(self, model, enc, batch_size=256):
        model.eval()
        n = len(enc)
        out = [torch.softmax(self.logits(model, enc, np.arange(b, min(b + batch_size, n))).float(), -1)[:, 1].cpu()
               for b in range(0, n, batch_size)]
        return torch.cat(out).numpy()

    def load(self, path):
        model = self.new_model()
        model.load_state_dict(torch.load(path, map_location="cpu"), strict=False)  # strict=False: no embedding saved
        return model.eval()


def train(system, enc_train, y_train, enc_val, y_val, seed):
    """One model with the lowest validation loss over the epochs (early stopping for the LSTM)."""
    s = system.s
    set_seed(seed)
    model = system.new_model()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=s["lr"], weight_decay=s["weight_decay"])
    y_train_t, y_val_t = torch.tensor(y_train), torch.tensor(y_val)
    rng = np.random.default_rng(seed)
    history, best, best_state, since = [], None, None, 0
    for epoch in range(1, s["epochs"] + 1):
        model.train()
        total = 0.0
        order = rng.permutation(len(y_train))
        for b in range(0, len(order), s["batch_size"]):
            idx = order[b : b + s["batch_size"]]
            opt.zero_grad()
            loss = nn.functional.cross_entropy(system.logits(model, enc_train, idx), y_train_t[idx].to(system.device))
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        p = system.p_positive(model, enc_val)
        val_loss = float(nn.functional.binary_cross_entropy(torch.tensor(p).clamp(1e-7, 1 - 1e-7), y_val_t.float()))
        h = dict(epoch=epoch, train_loss=total / len(y_train), val_loss=val_loss, val_acc=float(((p > 0.5) == y_val).mean()))
        history.append(h)
        print(f"  epoch {epoch}: train loss {h['train_loss']:.4f}  val loss {val_loss:.4f}  val acc {h['val_acc']:.4f}", flush=True)
        if best is None or val_loss < best["val_loss"]:
            best, best_state, since = h, system.state(model), 0
        else:
            since += 1
            if s["patience"] and since >= s["patience"]:
                break
    model.load_state_dict(best_state, strict=False)
    return model.eval(), best, history


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", choices=list(SETTINGS), required=True)
    ap.add_argument("--seed", type=int, default=0, help="initialisation, batch order and dropout")
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=None, help="override the number of epochs (for testing)")
    ap.add_argument("--data", default=str(ROOT / "data" / "cross_validation_sets.pkl"))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--train_limit", type=int, default=None, help="only the first N training reviews (for testing)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N validation reviews (for testing)")
    a = ap.parse_args()

    name = f"{a.system}_seed{a.seed}"
    out = Path(a.out) / name
    (out / "models").mkdir(parents=True, exist_ok=True)
    print(f"setting {name} on folds {a.folds}, device {a.device}", flush=True)

    with open(a.data, "rb") as f:
        sets = pickle.load(f)[0]
    system = System(a.system, a.device)
    if a.epochs:
        system.s = dict(system.s, epochs=a.epochs)

    # every fold holds the same 24,904 reviews, so encode them once (NLTK tokenizing is the slow part)
    start = time.time()
    texts = sorted({t for t, _ in sets[0]["training"] + sets[0]["validation"]})
    position = {t: i for i, t in enumerate(texts)}
    encoded = system.encode(texts)
    pick = (lambda idx: encoded[torch.tensor(idx)]) if a.system == "mlp" else (lambda idx: [encoded[i] for i in idx])
    print(f"encoded {len(texts)} reviews in {time.time() - start:.0f} s", flush=True)

    summary = {"setting": name, "system": a.system, "hyperparameters": system.s, "args": vars(a), "folds": {}}
    for fold in a.folds:
        train_pairs = sets[fold]["training"][: a.train_limit]
        val = sets[fold]["validation"][: a.limit]
        enc_train = pick([position[t] for t, _ in train_pairs])
        enc_val = pick([position[t] for t, _ in val])
        y_train = np.array([l for _, l in train_pairs])
        labels = np.array([l for _, l in val])

        print(f"fold {fold}: {len(train_pairs)} training, {len(val)} validation reviews", flush=True)
        if a.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        start = time.time()
        model, best, history = train(system, enc_train, y_train, enc_val, labels, a.seed)
        train_seconds = time.time() - start
        start = time.time()
        p_pos = system.p_positive(model, enc_val)
        eval_seconds = time.time() - start
        torch.save(system.state(model), out / "models" / f"fold{fold}.pt")

        pred = (p_pos > 0.5).astype(int)
        res = {
            "accuracy": float((pred == labels).mean()),
            "positive_share": float(pred.mean()),
            "n_train": len(train_pairs),
            "n": len(val),
            "best_epoch": best["epoch"],
            "epochs_run": len(history),
            "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "train_minutes": round(train_seconds / 60, 2),
            "seconds_per_1k": round(1000 * eval_seconds / len(val), 2),
            "gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if a.device == "cuda" else None,
            "history": history,
        }
        summary["folds"][fold] = res
        rows = [{"p_positive": round(float(p), 5), "label": int(l), "pred": int(y)} for p, l, y in zip(p_pos, labels, pred)]
        (out / f"fold{fold}.json").write_text(json.dumps(rows))
        print(f"fold {fold}: accuracy {res['accuracy']:.4f}, predicted positive {res['positive_share']:.3f}, "
              f"best epoch {res['best_epoch']} of {res['epochs_run']}, {res['train_minutes']} min training", flush=True)

    acc = [r["accuracy"] for r in summary["folds"].values()]
    summary["mean_accuracy"], summary["std_accuracy"] = float(np.mean(acc)), float(np.std(acc))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"{name}: {100 * np.mean(acc):.2f} ± {100 * np.std(acc):.2f} over {len(acc)} folds")


if __name__ == "__main__":
    main()

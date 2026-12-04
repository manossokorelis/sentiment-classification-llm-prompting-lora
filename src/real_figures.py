"""Figures for docs/presentation.html from the REAL results in results/ (slide 1: prompting, slide 2: LoRA, slide 4: stress test).

Each dot is one run: one fold with one seed (5 folds x 3 seeds = 15 dots; 0-shot has 5, one per fold). Figures that still use placeholder numbers stay in dummy_figures.py.

Usage (from the project root, after rsync-ing results/ from Snellius):
    python src/real_figures.py      # writes docs/figures/s1_*.png and s2_*.png
"""
import json
import re
from collections import defaultdict

import matplotlib
import numpy as np

from dummy_figures import GREY, INK, LSTM, MUTED, OUT, QUIET, QUIET_D, QUIET_L, ROOT, TEAL, TEAL_L, save, setup

PROMPTING = ROOT / "results" / "prompting"
LORA = ROOT / "results" / "lora"
BASELINES = ROOT / "results" / "baselines"


def load_prompting(folder=PROMPTING):
    """{setting without seed: [accuracy in % of every run]}: one value per fold and seed (5 folds x 3 seeds = 15;
    0-shot has nothing random in it, so it has one run per fold = 5)."""
    runs = defaultdict(list)
    for path in sorted(folder.glob("*/summary.json")):
        s = json.loads(path.read_text())
        name = re.sub(r"_seed\d+$", "", s["setting"])
        runs[name] += [100 * r["accuracy"] for _, r in sorted(s["folds"].items())]
    return dict(runs)


def fold_boxes(name, items, xlabel, mark, ylim, size=(5.2, 4.2), step=1, ref=True):
    """items = [(tick, accuracies per fold, colour)]; `mark` = index drawn as the chosen setting."""
    fig, ax = setup(size)
    rng = np.random.default_rng(0)
    for i, (label, acc, c) in enumerate(items):
        acc = np.asarray(acc)
        strong = i == mark
        ax.boxplot([acc], positions=[i], widths=0.55, showfliers=False, patch_artist=True,
                   boxprops=dict(facecolor=c + "26", edgecolor="#b9bcc2", linewidth=1.2),  # every box alike
                   medianprops=dict(color=INK, linewidth=2.4), whiskerprops=dict(color=MUTED, linewidth=1.2),
                   capprops=dict(color=MUTED, linewidth=1.2))
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(acc)), acc, s=34, color=c, edgecolors="white", linewidths=0.6,
                   zorder=3)
        ax.annotate(f"{acc.mean():.1f}%", (i, acc.max()), xytext=(0, 8), textcoords="offset points", ha="center",
                    va="bottom", fontsize=14, color=INK, weight="bold" if strong else "normal")
    ax.set_xticks(range(len(items)))
    ax.set_xticklabels([it[0] for it in items], fontsize=15, color=INK)
    ax.set_xlim(-0.6, len(items) - 0.4)
    ax.set_ylim(*ylim)
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(step))
    ax.set_ylabel("validation accuracy", color=MUTED, fontsize=16, labelpad=8)
    if xlabel:  # None when the card title already names the axis
        ax.set_xlabel(xlabel, color=INK, fontsize=16, weight="bold", labelpad=10)
    if ref:
        ax.axhline(LSTM, color=GREY, linestyle=(0, (1.5, 2.5)), linewidth=1.8, zorder=1)
        ax.annotate(f"LSTM {LSTM:.1f}%", (len(items) - 0.4, LSTM), xytext=(0, 5), textcoords="offset points",
                    ha="right", va="bottom", fontsize=13, color=GREY)
    save(fig, name)


ROBUST = ROOT / "results" / "robust"
ROBUST_GPU = ROOT / "results" / "robust_gpu"  # src/robust_llm.py on Snellius: originals and paraphrases
ROBUST_SYSTEMS = [("mlp", "MLP", QUIET), ("lstm", "LSTM", QUIET), ("qwen_0shot", "Qwen\n0-shot", QUIET),
                  ("qwen_2shot", "Qwen\n2-shot", QUIET), ("qwen_4shot", "Qwen\n4-shot", QUIET), ("qwen_lora", "Qwen\nLoRA", TEAL)]


def robust_acc(system, name):
    rows = json.loads((ROBUST / system / f"{name}.json").read_text())
    return 100 * np.mean([r["pred"] == r["label"] for r in rows])


def hbar_setup(size, n):
    """Horizontal bars, one row per system (top to bottom in ROBUST_SYSTEMS order), recessive x grid."""
    fig, ax = setup(size)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color="#eceef1", linewidth=1.1)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=10, labelsize=15, colors=INK)
    ax.tick_params(axis="x", colors=MUTED, labelsize=14)
    ax.set_yticks(range(n))
    ax.set_yticklabels([l.replace("\n", " ") for _, l, _ in ROBUST_SYSTEMS], fontsize=15, color=INK)
    ax.set_ylim(n - 0.45, -0.55)
    return fig, ax


def distractor(name="s4_distractor.png", size=(5.2, 4.1)):
    """Drop in accuracy on the same 200 IMDB reviews when one opposite sentence is added at the start / end."""
    from dummy_figures import Line2D
    n = len(ROBUST_SYSTEMS)
    base = [robust_acc(k, "imdb") for k, _, _ in ROBUST_SYSTEMS]
    start = [b - robust_acc(k, "stress_start") for (k, _, _), b in zip(ROBUST_SYSTEMS, base)]
    end = [b - robust_acc(k, "stress_end") for (k, _, _), b in zip(ROBUST_SYSTEMS, base)]
    fig, ax = hbar_setup(size, n)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}"))
    y = np.arange(n)
    h = 0.36
    lora = [k == "qwen_lora" for k, _, _ in ROBUST_SYSTEMS]
    for off, vals, dark in ((-h / 2 - 0.02, start, True), (h / 2 + 0.02, end, False)):
        colours = [(TEAL if dark else TEAL_L) if l else (QUIET_D if dark else QUIET_L) for l in lora]
        ax.barh(y + off, vals, height=h, color=colours, zorder=2)
        for yy, v in zip(y + off, vals):
            ax.annotate(f"{v:.1f}".replace(".0", ""), (v, yy), xytext=(5, 0), textcoords="offset points",
                        ha="left", va="center", fontsize=13, color=INK)
    ax.set_xlim(0, 29)
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(5))
    ax.set_xlabel("drop in accuracy (points)", color=MUTED, fontsize=15, labelpad=8)
    handles = [Line2D([], [], marker="s", linestyle="", markersize=12, color=c) for c in (QUIET_D, QUIET_L)]
    ax.legend(handles, ["sentence at the start", "sentence at the end"], loc="upper right", frameon=False,
              fontsize=14, handletextpad=0.3, borderaxespad=0.1)
    save(fig, name)


def paraphrase(name="s4_paraphrase.png", size=(5.2, 4.1)):
    """Share of the 200 IMDB reviews whose prediction changes after DIPPER rewrites them (data/robust/paraphrase.json)."""
    flipped = []
    for k, l, c in ROBUST_SYSTEMS:
        # Qwen scored the paraphrases on Snellius (results/robust_gpu) together with the originals: compare those two
        folder = next((d for d in (ROBUST_GPU, ROBUST) if (d / k / "paraphrase.json").exists()), None)
        if folder is None:
            return
        base = json.loads((folder / k / "imdb.json").read_text())
        para = {r["id"]: r["pred"] for r in json.loads((folder / k / "paraphrase.json").read_text())}
        flipped.append(100 * np.mean([para[r["id"]] != r["pred"] for r in base]))
    n = len(ROBUST_SYSTEMS)
    fig, ax = hbar_setup(size, n)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.barh(range(n), flipped, height=0.62, color=[c for _, _, c in ROBUST_SYSTEMS], zorder=2)
    best = int(np.argmin(flipped))
    for i, v in enumerate(flipped):
        ax.annotate(f"{v:.1f}%", (v, i), xytext=(6, 0), textcoords="offset points", ha="left", va="center",
                    fontsize=14, color=INK, weight="bold" if i == best else "normal")
    ax.set_xlim(0, 14.5)
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(4))
    ax.set_xlabel("predictions that change", color=MUTED, fontsize=15, labelpad=8)
    save(fig, name)


def data_size(name, lora, size=(5.2, 3.3)):
    """LoRA accuracy against the number of training reviews (reviews cut at 512 tokens)."""
    fig, ax = setup(size)
    rng = np.random.default_rng(2)
    keys = ["r8_len512_n1000", "r8_len512_n5000", "r8_len512_nall"]
    means = [np.mean(lora[k]) for k in keys]
    ax.plot(range(3), means, color=TEAL, linewidth=2, zorder=2)
    for i, k in enumerate(keys):
        ax.scatter(i + rng.uniform(-0.1, 0.1, len(lora[k])), lora[k], s=30, color=TEAL, edgecolors="white", linewidths=0.6,
                   zorder=3)
        ax.annotate(f"{means[i]:.1f}%", (i, max(lora[k])), xytext=(0, 7), textcoords="offset points", ha="center",
                    va="bottom", fontsize=13, color=INK, weight="bold" if i == 2 else "normal")
    ax.set_xticks(range(3))
    ax.set_xticklabels(["1k", "5k", "all (20k)"], fontsize=15, color=INK)
    ax.set_xlim(-0.35, 2.35)
    ax.set_ylim(90.5, 96)
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(2))
    ax.set_ylabel("validation accuracy", color=MUTED, fontsize=16, labelpad=8)
    # no x label: the card title on the slide is "Training reviews"
    save(fig, name)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    r = load_prompting()
    fold_boxes("s1_k.png",
               [("0", r["plain_k0"], TEAL), ("2", r["plain_k2_interleaved"], QUIET),
                ("4", r["plain_k4_interleaved"], QUIET), ("8", r["plain_k8_interleaved"], QUIET)],
               "demonstrations k", mark=0, ylim=(90.5, 93), ref=False)
    fold_boxes("s1_order.png",
               [("neg→pos", r["plain_k4_neg_first"], QUIET), ("pos→neg", r["plain_k4_pos_first"], QUIET),
                ("mixed", r["plain_k4_interleaved"], TEAL)],
               "order (k = 4)", mark=2, ylim=(90.5, 93), ref=False)
    lora = load_prompting(LORA)
    if lora:
        fold_boxes("s2_rank.png",
                   [("4", lora["r4_len512_nall"], QUIET), ("8", lora["r8_len512_nall"], TEAL),
                    ("16", lora["r16_len512_nall"], QUIET)],
                   None, mark=1, ylim=(93, 96.5), size=(5.2, 3.3), ref=False)  # card title: "Inner dimension r"
        data_size("s2_data.png", lora)
    if (ROBUST / "qwen_lora" / "stress_end.json").exists():
        distractor()
    if (ROBUST_GPU / "qwen_lora" / "paraphrase.json").exists() or (ROBUST / "qwen_lora" / "paraphrase.json").exists():
        paraphrase()

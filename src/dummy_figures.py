"""Figures for docs/presentation.html with PLACEHOLDER numbers, for the experiments not run yet.
Slide 1 comes from real results (real_figures.py); on slide 3 the Qwen prompting boxes are real too.

Every setting gets 5 per-fold accuracies with exactly the mean and std written below, so the slides
and the dots in the figures agree. Replace the numbers with real results as runs finish.

Usage (from the project root):
    python src/dummy_figures.py     # writes docs/figures/*.png
"""
import json
import zlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures"
INK, MUTED, FAINT, GRID = "#14161a", "#5b6168", "#8a8f98", "#eceef1"
# slides: one accent (deep teal) for what the title is about, quiet greys for the rest
TEAL, TEAL_L, QUIET, QUIET_D, QUIET_L = "#0b5d63", "#86b9bc", "#8d939a", "#5f656c", "#c4c8cd"
PINK, PURPLE, GOLD, BLUE, GREY = "#c8467a", "#5b52c4", "#c9962a", "#2a8fbd", "#6b7280"
FONT = "Helvetica Neue"
LSTM = 89.1          # project 2's LSTM retrained on these folds (results/baselines/lstm_*): mean of 15 runs
P1 = 88.2            # project 1's MLP retrained on these folds (results/baselines/mlp_*)


def folds(mean, std, seed):
    """5 fold accuracies with exactly this mean and (population) std."""
    z = np.random.default_rng(seed).standard_normal(5)
    z = (z - z.mean()) / z.std()
    return mean + std * z


def setup(size):
    plt.rcParams.update({"font.family": [FONT, "DejaVu Sans"], "font.size": 15})
    fig, ax = plt.subplots(figsize=size, dpi=200)
    ax.grid(axis="y", color=GRID, linewidth=1.1)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c3c6cc")
    ax.tick_params(axis="y", colors=MUTED, length=0, labelsize=15)
    ax.tick_params(axis="x", length=0, pad=8)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    return fig, ax


def save(fig, name):
    fig.patch.set_alpha(0)
    fig.savefig(OUT / name, transparent=True, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("saved", name)


def boxes(name, items, xlabel, mark, ylim, ref=True, size=(5.4, 4.6), step=1):
    """items = [(tick, mean, std, colour)]; `mark` = index of the base/best setting."""
    fig, ax = setup(size)
    rng = np.random.default_rng(0)
    for i, (label, m, s, c) in enumerate(items):
        acc = folds(m, s, seed=zlib.crc32(f"{name}{i}".encode()))
        strong = i == mark
        ax.boxplot([acc], positions=[i], widths=0.55, showfliers=False, patch_artist=True,
                   boxprops=dict(facecolor=c + "26", edgecolor="#b9bcc2", linewidth=1.2),  # every box alike
                   medianprops=dict(color=INK, linewidth=2.4), whiskerprops=dict(color=MUTED, linewidth=1.2),
                   capprops=dict(color=MUTED, linewidth=1.2))
        ax.scatter(i + rng.uniform(-0.12, 0.12, 5), acc, s=34, color=c, edgecolors="white", linewidths=0.6, zorder=3)
        ax.annotate(f"{m:.1f}%", (i, acc.max()), xytext=(0, 8), textcoords="offset points", ha="center",
                    va="bottom", fontsize=14, color=INK, weight="bold" if strong else "normal")
    ax.set_xticks(range(len(items)))
    ax.set_xticklabels([it[0] for it in items], fontsize=15, color=INK)
    ax.set_xlim(-0.6, len(items) - 0.4)
    ax.set_ylim(*ylim)
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(step))
    ax.set_ylabel("validation accuracy", color=MUTED, fontsize=16, labelpad=8)
    ax.set_xlabel(xlabel, color=INK, fontsize=16, weight="bold", labelpad=10)
    if ref:
        ax.axhline(LSTM, color=GREY, linestyle=(0, (1.5, 2.5)), linewidth=1.8, zorder=1)
        ax.annotate("LSTM", (len(items) - 0.4, LSTM), xytext=(0, -6), textcoords="offset points",
                    ha="right", va="top", fontsize=13, color=GREY)
    save(fig, name)


C3 = (PURPLE, PINK, GOLD)
C4 = (PURPLE, PINK, GOLD, BLUE)

# slide 1 (prompting) uses real results: see real_figures.py

# ---------------------------------------------------------------- slide 2: LoRA
S2 = {
    "s2_rank.png": ([("4", 94.7, 0.3), ("8", 95.0, 0.2), ("16", 95.1, 0.3)], "rank r", 1),
}


def data_size_figure(name="s2_data.png", size=(11.0, 2.8)):
    """LoRA accuracy as training data grows."""
    fig, ax = setup(size)
    rng = np.random.default_rng(2)
    xs = np.arange(3)
    series = [("Qwen + LoRA", PURPLE, [(90.2, 0.6), (92.8, 0.4), (95.0, 0.2)])]
    for k, (label, c, pts) in enumerate(series):
        means = [m for m, _ in pts]
        ax.plot(xs, means, color=c, linewidth=2, zorder=2)
        for i, (m, s) in enumerate(pts):
            acc = folds(m, s, seed=100 * k + i)
            ax.scatter(i + rng.uniform(-0.08, 0.08, 5), acc, s=30, color=c, edgecolors="white", linewidths=0.6,
                       zorder=3)
        pos, off, ha = ((1, means[1]), (0, 22), "center") if k == 0 else ((0, means[0]), (14, -6), "left")
        ax.annotate(label, pos, xytext=off, textcoords="offset points", ha=ha, va="center", fontsize=13,
                    color=INK, weight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels(["1k", "5k", "all (20k)"], fontsize=15, color=INK)
    ax.set_xlim(-0.35, 2.35)
    ax.set_ylim(88, 97)
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(2))
    ax.set_ylabel("validation accuracy", color=MUTED, fontsize=16, labelpad=8)
    ax.set_xlabel("training reviews", color=INK, fontsize=16, weight="bold", labelpad=10)
    save(fig, name)


# ---------------------------------------------------------------- slide 3: comparison
SYSTEMS = [("MLP", P1, 0.3, QUIET), ("LSTM", LSTM, 0.5, QUIET),
           ("Qwen\n0-shot", 88.3, 0.4, QUIET), ("Qwen\n2-shot", 89.4, 0.6, QUIET), ("Qwen\n4-shot", 90.1, 0.5, QUIET), ("Qwen\nLoRA", 95.0, 0.2, TEAL)]
# real per-fold accuracies replace the placeholders above where results exist (all Qwen systems)
REAL = {"Qwen\n0-shot": "plain_k0", "Qwen\n2-shot": "plain_k2_interleaved", "Qwen\n4-shot": "plain_k4_interleaved",
        "Qwen\nLoRA": "r8_len512_nall"}


def real_folds():
    """{label: accuracy in % of every run (fold x seed)}: Qwen from results/prompting and results/lora, the MLP
    and LSTM of projects 1-2 retrained on the same folds (src/baselines.py, results/baselines)."""
    from real_figures import BASELINES, LORA, load_prompting
    r = {**load_prompting(), **load_prompting(LORA), **load_prompting(BASELINES)}
    names = {"MLP": "mlp", "LSTM": "lstm", **REAL}
    return {label: np.array(r[name]) for label, name in names.items() if name in r}


def systems_figure(name="s3_systems.png", size=(10.8, 3.6)):
    fig, ax = setup(size)
    rng = np.random.default_rng(3)
    real = real_folds()
    for i, (label, m, s, c) in enumerate(SYSTEMS):
        acc = real[label] if label in real else folds(m, s, seed=200 + i)
        m = acc.mean()
        strong = i == len(SYSTEMS) - 1
        ax.boxplot([acc], positions=[i], widths=0.55, showfliers=False, patch_artist=True,
                   boxprops=dict(facecolor=c + "26", edgecolor="#b9bcc2", linewidth=1.2),  # every box alike
                   medianprops=dict(color=INK, linewidth=2.4), whiskerprops=dict(color=MUTED, linewidth=1.2),
                   capprops=dict(color=MUTED, linewidth=1.2))
        ax.scatter(i + rng.uniform(-0.15, 0.15, len(acc)), acc, s=36, color=c, edgecolors="white", linewidths=0.6, zorder=3)
        ax.annotate(f"{m:.1f}%", (i, acc.max()), xytext=(0, 8), textcoords="offset points", ha="center",
                    va="bottom", fontsize=15, color=INK, weight="bold" if strong else "normal")
    ax.axvline(1.5, color=GRID, linewidth=2)
    ax.annotate("baselines", (0.5, 1), xycoords=("data", "axes fraction"), ha="center", va="top", fontsize=14,
                color=FAINT)
    ax.annotate("LLMs", (3.5, 1), xycoords=("data", "axes fraction"), ha="center", va="top",
                fontsize=14, color=FAINT)
    ax.set_xticks(range(len(SYSTEMS)))
    ax.set_xticklabels([s[0] for s in SYSTEMS], fontsize=14, color=INK, linespacing=1.15)
    ax.set_xlim(-0.6, len(SYSTEMS) - 0.4)
    ax.set_ylim(86, 97)
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(2))
    ax.set_ylabel("validation accuracy", color=MUTED, fontsize=16, labelpad=8)
    save(fig, name)


# ---------------------------------------------------------------- slide 4: distractor
def distractor_figure(name="s4_distractor.png", size=(6.6, 4.6)):
    systems = ["MLP", "LSTM", "Qwen\n0-shot", "Qwen\nLoRA"]
    start = [-5.8, -1.2, -0.9, -0.4]
    end = [-5.8, -7.9, -3.4, -1.6]
    fig, ax = setup(size)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:+.0f}" if v else "0"))
    x = np.arange(len(systems))
    w = 0.36
    for off, vals, c in ((-w / 2 - 0.01, start, PURPLE), (w / 2 + 0.01, end, PINK)):
        bars = ax.bar(x + off, vals, width=w, color=c, zorder=2)
        for b, v in zip(bars, vals):
            ax.annotate(f"{v:+.1f}", (b.get_x() + b.get_width() / 2, v), xytext=(0, -6), textcoords="offset points",
                        ha="center", va="top", fontsize=13, color=INK)
    ax.axhline(0, color="#c3c6cc", linewidth=1.2)
    ax.set_xticks(x)
    ax.set_xticklabels(systems, fontsize=14, color=INK, linespacing=1.15)
    ax.set_ylim(-11, 0.5)
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(2))
    ax.set_ylabel("change in accuracy (points)", color=MUTED, fontsize=15, labelpad=8)
    ax.spines["bottom"].set_visible(False)
    handles = [Line2D([], [], marker="s", linestyle="", markersize=11, color=c) for c in (PURPLE, PINK)]
    ax.legend(handles, ["sentence at the start", "sentence at the end"], loc="lower right", frameon=False,
              fontsize=13, handletextpad=0.3, borderaxespad=0.2)
    save(fig, name)


# ---------------------------------------------------------------- slide 4: paraphrases
def paraphrase_figure(name="s4_paraphrase.png", size=(6.6, 4.6)):
    systems = ["MLP", "LSTM", "Qwen\n0-shot", "Qwen\nLoRA"]
    same = [92.5, 90.0, 94.0, 97.0]
    colours = [GREY, GREY, PURPLE, GOLD]
    fig, ax = setup(size)
    x = np.arange(len(systems))
    bars = ax.bar(x, same, width=0.62, color=colours, zorder=2)
    for i, (b, v) in enumerate(zip(bars, same)):
        ax.annotate(f"{v:.1f}%", (b.get_x() + b.get_width() / 2, v), xytext=(0, 5), textcoords="offset points",
                    ha="center", va="bottom", fontsize=14, color=INK, weight="bold" if i == 3 else "normal")
    ax.set_xticks(x)
    ax.set_xticklabels(systems, fontsize=14, color=INK, linespacing=1.15)
    ax.set_ylim(0, 108)
    ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([0, 25, 50, 75, 100]))
    ax.set_ylabel("same prediction after rewriting", color=MUTED, fontsize=15, labelpad=8)
    save(fig, name)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    systems_figure()
    if not any((ROOT / "results" / d / "qwen_lora" / "paraphrase.json").exists() for d in ("robust", "robust_gpu")):
        # else real_figures.py draws it
        paraphrase_figure()

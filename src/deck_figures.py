"""Dot-and-box figures for the Slides deck, drawn at the exact pixel size they take on a 1920x1080 slide.

Each dot is one run (5 folds x 3 seeds). Text is >= 24 px on the slide (18 pt at 100 px per inch).
The bar charts of the robustness slide are drawn in the slide itself, not here.

Usage (from the project root):
    python src/deck_figures.py      # writes docs/figures/deck/*.png
"""
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from real_figures import BASELINES, LORA, load_prompting
from dummy_figures import ROOT

OUT = ROOT / "docs" / "figures" / "deck"
INK, BODY, MUTED, RULE = "#16212b", "#4a5560", "#5f6872", "#e3e1db"
TEAL, DOT, BOX = "#0b5d63", "#9aa1a8", "#b9bcc2"
PT = 18  # 18 pt = 25 px on the slide


def figure(w_px, h_px):
    plt.rcParams.update({"font.family": ["Helvetica Neue", "DejaVu Sans"], "font.size": PT})
    fig, ax = plt.subplots(figsize=(w_px / 100, h_px / 100), layout="constrained")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(RULE)
    ax.spines["bottom"].set_color(RULE)
    ax.tick_params(colors=MUTED, length=0, pad=8, labelsize=PT)
    ax.grid(axis="y", color=RULE, linewidth=1)
    ax.set_axisbelow(True)
    return fig, ax


def boxes(name, items, ylim, step, w_px, h_px, groups=None):
    """items = [(tick, accuracies, highlighted)]: one box and one dot per run, mean printed above."""
    fig, ax = figure(w_px, h_px)
    rng = np.random.default_rng(0)
    for i, (label, acc, hi) in enumerate(items):
        acc = np.asarray(acc)
        c = TEAL if hi else DOT
        ax.boxplot([acc], positions=[i], widths=0.5, showfliers=False, patch_artist=True,
                   boxprops=dict(facecolor=c + "22", edgecolor=BOX, linewidth=1.2),
                   medianprops=dict(color=INK, linewidth=2.2), whiskerprops=dict(color=BOX, linewidth=1.2),
                   capprops=dict(color=BOX, linewidth=1.2))
        ax.scatter(i + rng.uniform(-0.11, 0.11, len(acc)), acc, s=42, color=c, edgecolors="white", linewidths=0.7,
                   zorder=3)
        ax.annotate(f"{acc.mean():.1f}%", (i, acc.max()), xytext=(0, 10), textcoords="offset points", ha="center",
                    va="bottom", fontsize=PT, color=TEAL if hi else INK, weight="bold" if hi else "normal")
    ax.set_xticks(range(len(items)))
    ax.set_xticklabels([it[0] for it in items], fontsize=PT, color=INK)
    ax.set_xlim(-0.6, len(items) - 0.4)
    ax.set_ylim(*ylim)
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(step))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    if groups:  # vertical divider after this index
        ax.axvline(groups - 0.5, color=RULE, linewidth=1.5)
    fig.savefig(OUT / name, dpi=200, transparent=True)
    plt.close(fig)


def data_size(name, lora, w_px, h_px):
    fig, ax = figure(w_px, h_px)
    rng = np.random.default_rng(2)
    keys = ["r8_len512_n1000", "r8_len512_n5000", "r8_len512_nall"]
    means = [np.mean(lora[k]) for k in keys]
    ax.plot(range(3), means, color=TEAL, linewidth=2.2, zorder=2)
    for i, k in enumerate(keys):
        ax.scatter(i + rng.uniform(-0.08, 0.08, len(lora[k])), lora[k], s=36, color=TEAL, edgecolors="white",
                   linewidths=0.6, zorder=3)
        ax.annotate(f"{means[i]:.1f}%", (i, max(lora[k])), xytext=(0, 10), textcoords="offset points", ha="center",
                    va="bottom", fontsize=PT, color=TEAL if i == 2 else INK, weight="bold" if i == 2 else "normal")
    ax.set_xticks(range(3))
    ax.set_xticklabels(["1k", "5k", "20k (all)"], fontsize=PT, color=INK)
    ax.set_xlim(-0.4, 2.4)
    ax.set_ylim(90.5, 96.5)
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(2))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    fig.savefig(OUT / name, dpi=200, transparent=True)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    p, lora, base = load_prompting(), load_prompting(LORA), load_prompting(BASELINES)
    boxes("k.png", [("0", p["plain_k0"], True), ("2", p["plain_k2_interleaved"], False),
                    ("4", p["plain_k4_interleaved"], False), ("8", p["plain_k8_interleaved"], False)],
          (90.5, 93), 1, 900, 430)
    boxes("rank.png", [("r = 4", lora["r4_len512_nall"], False), ("r = 8", lora["r8_len512_nall"], True),
                       ("r = 16", lora["r16_len512_nall"], False)], (93.5, 96), 1, 760, 300)
    data_size("data.png", lora, 748, 215)  # drawn at the size it takes on slide 2
    PT = 22 * 72 / 100  # slide 3: same 22 px as the table beside it
    boxes("systems.png", [("MLP", base["mlp"], False), ("LSTM", base["lstm"], False),
                          ("Qwen\n0-shot", p["plain_k0"], False), ("Qwen\n2-shot", p["plain_k2_interleaved"], False),
                          ("Qwen\n4-shot", p["plain_k4_interleaved"], False), ("Qwen\nLoRA", lora["r8_len512_nall"], True)],
          (87, 96), 2, 800, 554, groups=2)  # drawn at the size it takes on slide 3
    print("saved", sorted(f.name for f in OUT.glob("*.png")))

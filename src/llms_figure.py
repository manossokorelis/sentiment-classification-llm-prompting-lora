"""Slide 1: 0-shot accuracy of different LLMs with the same prompt (plain instruction, k = 0).

Qwen2.5-0.5B is results/prompting/plain_k0; the others come from jobs/submit_llms.sh
(results/prompting/<model>_plain_k0). One dot per fold: 0-shot has nothing random in it, so one seed.

Usage (from the project root):
    python src/llms_figure.py      # writes docs/figures/deck/llms.png
"""
from deck_figures import OUT, boxes
from real_figures import load_prompting

p = load_prompting()
models = [  # (tick, setting in results/prompting)
    ("Qwen2.5\n0.5B", "plain_k0"),
    ("Qwen2.5\n1.5B", "Qwen2.5-1.5B-Instruct_plain_k0"),
    ("Llama-3.2\n1B", "Llama-3.2-1B-Instruct_plain_k0"),
    ("SmolLM2\n1.7B", "SmolLM2-1.7B-Instruct_plain_k0"),
]
items = [(tick, p[setting][:5], i == 0) for i, (tick, setting) in enumerate(models)]  # seed 0 only for every model
OUT.mkdir(parents=True, exist_ok=True)
boxes("llms.png", items, (82, 95), 2, 900, 430)
print("saved", OUT / "llms.png")

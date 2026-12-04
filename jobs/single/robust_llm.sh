#!/bin/bash
#SBATCH --job-name=robust_llm
#SBATCH --partition=gpu_mig
#SBATCH --gpus=1
#SBATCH --cpus-per-task=9
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out

# Qwen 0-, 2-, 4-shot and LoRA (fold-0 adapter of r8_len512_nall_seed0) on the test sets in data/robust (slide 4).
# Every argument goes to src/robust_llm.py, e.g.
#   sbatch jobs/single/robust_llm.sh --sets imdb paraphrase --out results/robust_gpu
# Submit from the project root (sbatch keeps the directory you submit from).

module purge
module load 2023
module load Python/3.11.3-GCCcore-12.3.0
source "$HOME/venvs/nlp1/bin/activate"
export HF_HUB_OFFLINE=1

date
python src/robust_llm.py "$@"
date

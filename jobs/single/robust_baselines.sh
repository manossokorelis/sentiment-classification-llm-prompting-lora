#!/bin/bash
#SBATCH --job-name=robust_baselines
#SBATCH --partition=gpu_mig
#SBATCH --gpus=1
#SBATCH --cpus-per-task=9
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x_%j.out

# The MLP and LSTM of src/baselines.py (fold-0 models) on every test set in data/robust (slide 4).
# Run after jobs/submit_baselines.sh has finished. Every argument goes to src/robust_baselines.py, e.g.
#   sbatch jobs/single/robust_baselines.sh                # seed 0 -> results/robust/mlp, results/robust/lstm
#   sbatch jobs/single/robust_baselines.sh --seeds 0 1 2  # also results/robust/mlp_seed1, ...
# Submit from the project root.

module purge
module load 2023
module load Python/3.11.3-GCCcore-12.3.0
source "$HOME/venvs/nlp1/bin/activate"

date
python src/robust_baselines.py "$@"
date

#!/bin/bash
# The baselines of projects 1-2, retrained on the same 5 folds as Qwen with seeds 0, 1, 2 (question 3).
# Run from the project root on Snellius:
#   bash jobs/submit_baselines.sh             # half A100s (default: these models are small)
#   bash jobs/submit_baselines.sh gpu_a100    # full A100s
#
#   mlp    project 1: BPE log counts, MLP 1x16, 10 epochs                  3 jobs (seeds 0, 1, 2), minutes each
#   lstm   project 2: frozen GloVe, LSTM 64, first 400 words, early stop   3 jobs (seeds 0, 1, 2)
# A run whose results/baselines/<system>_seed<s>/summary.json already exists is skipped.
# Afterwards: sbatch jobs/single/robust_baselines.sh   (the fold-0 models on the robustness test sets)

set -e
mkdir -p logs

PARTITION="${1:-gpu_mig}"
case "$PARTITION" in
  gpu_a100) RES=(--partition=gpu_a100 --cpus-per-task=18 --time=01:00:00) ;;
  gpu_h100) RES=(--partition=gpu_h100 --cpus-per-task=16 --time=01:00:00) ;;
  gpu_mig)  RES=(--partition=gpu_mig --cpus-per-task=9 --time=02:00:00) ;;  # a MIG slice comes with 9 CPUs
  *) echo "unknown partition $PARTITION (use gpu_a100, gpu_h100 or gpu_mig)"; exit 1 ;;
esac

submitted=0
for system in mlp lstm; do
  for seed in 0 1 2; do
    if [ -f "results/baselines/${system}_seed${seed}/summary.json" ]; then
      echo "skip ${system}_seed${seed} (done)"
      continue
    fi
    sbatch "${RES[@]}" --job-name="b_${system}_s${seed}" jobs/single/baselines.sh --system "$system" --seed "$seed"
    submitted=$((submitted + 1))
  done
done

echo "submitted $submitted jobs to $PARTITION"
squeue -u "$USER"

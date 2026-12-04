#!/bin/bash
# Other LLMs with the same 0-shot prompt as Qwen2.5-0.5B (plain instruction, k = 0), for slide 1.
# Run from the project root on Snellius, after downloading the models on the login node (docs/snellius.md, step 3):
#   bash jobs/submit_llms.sh             # full A100s (default)
#   bash jobs/submit_llms.sh gpu_mig     # half A100s: about twice as slow, often a shorter queue
#
# 0-shot has nothing random in it (no demonstrations, no sampling, no training), so one job per model (seed 0) on
# all 5 folds is enough: 5 runs per model. Qwen2.5-0.5B itself is results/prompting/plain_k0 (already done).
# A model whose results/prompting/<model>_plain_k0/summary.json already exists is skipped.

set -e
mkdir -p logs

MODELS=(
  Qwen/Qwen2.5-1.5B-Instruct            # same family, 3x larger
  meta-llama/Llama-3.2-1B-Instruct      # gated: accept the licence on Hugging Face and `huggingface-cli login` first
  HuggingFaceTB/SmolLM2-1.7B-Instruct
)

PARTITION="${1:-gpu_a100}"
case "$PARTITION" in
  gpu_a100) RES=(--partition=gpu_a100 --cpus-per-task=18 --time=01:00:00) ;;
  gpu_h100) RES=(--partition=gpu_h100 --cpus-per-task=16 --time=01:00:00) ;;
  gpu_mig)  RES=(--partition=gpu_mig --cpus-per-task=9 --time=02:00:00) ;;  # a MIG slice comes with 9 CPUs
  *) echo "unknown partition $PARTITION (use gpu_a100, gpu_h100 or gpu_mig)"; exit 1 ;;
esac

submitted=0
for model in "${MODELS[@]}"; do
  setting="${model##*/}_plain_k0"   # as src/score.py names it
  if [ -f "results/prompting/$setting/summary.json" ]; then
    echo "skip $setting (done)"
    continue
  fi
  sbatch "${RES[@]}" --job-name="p_${model##*/}" jobs/single/prompting.sh --model "$model" --instruction plain --k 0
  submitted=$((submitted + 1))
done

echo "submitted $submitted jobs to $PARTITION"
squeue -u "$USER"

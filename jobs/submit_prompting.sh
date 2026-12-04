#!/bin/bash
# All prompting experiments of question 1: one SLURM job per setting and seed, each on all 5 folds.
# Run from the project root on Snellius:
#   bash jobs/submit_prompting.sh             # full A100s (default)
#   bash jobs/submit_prompting.sh gpu_mig     # half A100s: about twice as slow, often a shorter queue
#
# One factor at a time from the base (plain instruction, 0-shot):
#   A. instruction wording, k = 0          plain · persona · definitions          9 jobs (3 seeds each)
#   B. number of demonstrations            k = 2 · 4 · 8, interleaved             9 jobs (3 seeds each)
#   C. order of demonstrations, k = 4      neg_first · pos_first                  6 jobs (3 seeds each)
# Every setting runs with seeds 0, 1, 2 (mean ± std over 5 folds x 3 seeds). With demonstrations the seed picks which
# reviews are shown. k = 0 has nothing random in it (no demonstrations, no sampling, no training), so seeds 1 and 2
# repeat seed 0; they still run, so every setting has the same 15 runs.
# A setting whose results/prompting/<setting>/summary.json already exists is skipped.

set -e
mkdir -p logs

PARTITION="${1:-gpu_a100}"
case "$PARTITION" in
  gpu_a100) RES=(--partition=gpu_a100 --cpus-per-task=18 --time=01:00:00) ;;
  gpu_h100) RES=(--partition=gpu_h100 --cpus-per-task=16 --time=01:00:00) ;;
  gpu_mig)  RES=(--partition=gpu_mig --cpus-per-task=9 --time=01:30:00) ;;  # a MIG slice comes with 9 CPUs
  *) echo "unknown partition $PARTITION (use gpu_a100, gpu_h100 or gpu_mig)"; exit 1 ;;
esac

submitted=0
submit() {  # submit <job name> <setting name, as src/score.py saves it> <arguments for src/score.py>
  local name="$1" setting="$2"; shift 2
  if [ -f "results/prompting/$setting/summary.json" ]; then
    echo "skip $setting (done)"
    return
  fi
  sbatch "${RES[@]}" --job-name="$name" jobs/single/prompting.sh "$@"
  submitted=$((submitted + 1))
}

# A. instruction wording
for instruction in plain persona definitions; do
  submit "p_${instruction}_k0" "${instruction}_k0" --instruction "$instruction" --k 0
  for seed in 1 2; do
    submit "p_${instruction}_k0_s${seed}" "${instruction}_k0_seed${seed}" --instruction "$instruction" --k 0 --seed "$seed"
  done
done

# B. number of demonstrations (k = 4 interleaved is also the "mixed" bar of the order experiment)
for k in 2 4 8; do
  for seed in 0 1 2; do
    submit "p_k${k}_s${seed}" "plain_k${k}_interleaved_seed${seed}" --instruction plain --k "$k" --order interleaved --seed "$seed"
  done
done

# C. order of demonstrations
for order in neg_first pos_first; do
  for seed in 0 1 2; do
    submit "p_k4_${order}_s${seed}" "plain_k4_${order}_seed${seed}" --instruction plain --k 4 --order "$order" --seed "$seed"
  done
done

echo "submitted $submitted jobs to $PARTITION"
squeue -u "$USER"

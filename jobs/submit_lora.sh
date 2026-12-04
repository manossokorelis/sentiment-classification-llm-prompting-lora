#!/bin/bash
# All LoRA experiments of question 2: one SLURM job per setting and seed, each trains and evaluates on all 5 folds.
# Run from the project root on Snellius:
#   bash jobs/submit_lora.sh             # full A100s (default)
#   bash jobs/submit_lora.sh gpu_mig     # half A100s: about twice as slow, often a shorter queue
#
# One factor at a time from the base: r = 8, max length 512, all 19,923 training reviews, 1 epoch.
#   base                      r 8,  512, all
#   A. rank r                 r 4 · 16
#   B. max length (tokens)    256            (512 is the base)
#   C. training reviews       1,000 · 5,000  (all is the base)
#   D. epochs                 2 · 3          (1 is the base; 3 epochs take about 3x as long per fold)
#   E. learning rate          1e-4 · 5e-4    (2e-4 is the base)
# Every setting runs with seeds 0, 1, 2 (LoRA initialisation, training subset and order): 10 settings x 3 seeds = 30 jobs,
# so every result is mean ± std over 5 folds x 3 seeds, as in projects 1-2.
# A setting whose results/lora/<setting>/summary.json already exists is skipped (copy earlier results back to reuse them).

set -e
mkdir -p logs

PARTITION="${1:-gpu_a100}"
case "$PARTITION" in
  gpu_a100) RES=(--partition=gpu_a100 --cpus-per-task=18 --time=01:30:00) ;;
  gpu_h100) RES=(--partition=gpu_h100 --cpus-per-task=16 --time=01:30:00) ;;
  gpu_mig)  RES=(--partition=gpu_mig --cpus-per-task=9 --time=03:00:00) ;;  # a MIG slice comes with 9 CPUs
  *) echo "unknown partition $PARTITION (use gpu_a100, gpu_h100 or gpu_mig)"; exit 1 ;;
esac
# 3 epochs: about 3 x 3 min of training per fold, 5 folds: ~50 min on an A100, ~100 min on a MIG slice
case "$PARTITION" in
  gpu_mig) LONG=(--time=05:00:00) ;;
  *)       LONG=(--time=02:30:00) ;;
esac

submitted=0
submit() {  # submit <job name> <setting name, as src/finetune.py saves it> <arguments for src/finetune.py>
  local name="$1" setting="$2"; shift 2
  if [ -f "results/lora/$setting/summary.json" ]; then
    echo "skip $setting (done)"
    return
  fi
  local extra=()
  case "$name" in l_ep*) extra=("${LONG[@]}") ;; esac  # a later --time overrides the one in RES
  sbatch "${RES[@]}" "${extra[@]}" --job-name="$name" jobs/single/lora.sh "$@"
  submitted=$((submitted + 1))
}

for seed in 0 1 2; do
  submit "l_base_s${seed}" "r8_len512_nall_seed${seed}" --r 8 --max_length 512 --seed "$seed"
  for r in 4 16; do
    submit "l_r${r}_s${seed}" "r${r}_len512_nall_seed${seed}" --r "$r" --max_length 512 --seed "$seed"
  done
  submit "l_len256_s${seed}" "r8_len256_nall_seed${seed}" --r 8 --max_length 256 --seed "$seed"
  for n in 1000 5000; do
    submit "l_n${n}_s${seed}" "r8_len512_n${n}_seed${seed}" --r 8 --max_length 512 --train_size "$n" --seed "$seed"
  done
  for ep in 2 3; do
    submit "l_ep${ep}_s${seed}" "r8_len512_nall_ep${ep}_seed${seed}" --r 8 --max_length 512 --epochs "$ep" --seed "$seed"
  done
  for lr in 1e-4 5e-4; do
    lrname=$(python3 -c "print(f'{float(\"$lr\"):g}')")
    submit "l_lr${lr}_s${seed}" "r8_len512_nall_lr${lrname}_seed${seed}" --r 8 --max_length 512 --lr "$lr" --seed "$seed"
  done
done

echo "submitted $submitted jobs to $PARTITION"
squeue -u "$USER"

#!/bin/bash
#SBATCH --job-name=prompting
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=18
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out

# One prompting setting on all 5 folds. Every argument goes straight to src/score.py, e.g.
#   sbatch jobs/single/prompting.sh --instruction plain --k 4 --order interleaved --seed 0
# Submit from the project root (sbatch keeps the directory you submit from).

module purge
module load 2023
module load Python/3.11.3-GCCcore-12.3.0
source "$HOME/venvs/nlp1/bin/activate"

date
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
# stop here instead of silently running on the CPU if this torch build cannot use the GPU driver
python -c "import torch; assert torch.cuda.is_available(), 'torch cannot see the GPU'; print('torch', torch.__version__, 'cuda', torch.version.cuda)" || exit 1
python src/score.py "$@"
date

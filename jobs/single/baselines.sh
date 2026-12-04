#!/bin/bash
#SBATCH --job-name=baselines
#SBATCH --partition=gpu_mig
#SBATCH --gpus=1
#SBATCH --cpus-per-task=9
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out

# One baseline of projects 1-2 (MLP or LSTM) and one seed, trained and evaluated on all 5 folds.
# Every argument goes straight to src/baselines.py, e.g.
#   sbatch jobs/single/baselines.sh --system lstm --seed 0
# Submit from the project root (sbatch keeps the directory you submit from).

module purge
module load 2023
module load Python/3.11.3-GCCcore-12.3.0
source "$HOME/venvs/nlp1/bin/activate"

date
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python -c "import torch; assert torch.cuda.is_available(), 'torch cannot see the GPU'; print('torch', torch.__version__, 'cuda', torch.version.cuda)" || exit 1
python src/baselines.py "$@"
date

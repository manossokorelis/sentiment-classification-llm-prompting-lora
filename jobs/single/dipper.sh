#!/bin/bash
#SBATCH --job-name=dipper
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=18
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x_%j.out

# DIPPER (11B) rewrites the 200 IMDB reviews of data/robust/imdb.json -> data/robust/paraphrase.json (slide 4).
# The model (45 GB) must be in the Hugging Face cache first: download it on the login node (docs/snellius.md).
# Every argument goes straight to src/paraphrase.py, e.g. a quick test:
#   sbatch --time=00:20:00 jobs/single/dipper.sh --limit 4 --out results/test/paraphrase.json
# Submit from the project root (sbatch keeps the directory you submit from).

module purge
module load 2023
module load Python/3.11.3-GCCcore-12.3.0
source "$HOME/venvs/nlp1/bin/activate"
export HF_HUB_OFFLINE=1  # compute nodes have no internet: use the cache only

date
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python -c "import torch; assert torch.cuda.is_available(), 'torch cannot see the GPU'; print('torch', torch.__version__, 'cuda', torch.version.cuda)" || exit 1
python src/paraphrase.py "$@"
date

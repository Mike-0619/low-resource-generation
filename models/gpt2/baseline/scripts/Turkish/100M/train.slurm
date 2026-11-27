#!/bin/bash

#SBATCH --job-name=gpt2-baseline-100m-tr
#SBATCH --output=models/gpt2/baseline/logs/Turkish/100M/train/%j.out
#SBATCH --error=models/gpt2/baseline/logs/Turkish/100M/train/%j.err

#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00

set -e

if [[ $# -ne 1 ]]; then
  echo "Usage: $0 {42|43|44}" >&2
  exit 2
fi

source .env
source .venv/bin/activate

cd models/gpt2/baseline
export OMP_NUM_THREADS=8

uv run --active --no-sync python -u -m src.training.train \
  --config configs/Turkish/100M.yaml \
  --seed "$1"

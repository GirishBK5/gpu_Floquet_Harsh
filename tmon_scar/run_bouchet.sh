#!/bin/bash
#SBATCH --job-name=tmon_scar
#SBATCH --partition=gpu_h200,gpu_b200,gpu_h100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=girish.kumbhar@yale.edu
#
# Usage (from this folder):  mkdir -p logs && sbatch run_bouchet.sh
# Parameters are in run_bouchet.py. Quick test: sbatch --partition=gpu_devel --time=00:30:00 run_bouchet.sh
# (H100/H200/B200 only: the solver runs in float64.)
set -euo pipefail

module reset
module load miniconda
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate gbk_conda_env

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
nvidia-smi --query-gpu=name,memory.total --format=csv
python run_bouchet.py

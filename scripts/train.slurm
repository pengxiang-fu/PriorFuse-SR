#!/bin/bash
#SBATCH --job-name=priorfuse_train
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --mem=20G
#SBATCH --time=4-23:00:00
#SBATCH --output=logs/train-%j.out
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2
export MPLCONFIGDIR="${TMPDIR:-/tmp}/priorfuse_mpl"
cd "${PRIORFUSE_ROOT:-${SLURM_SUBMIT_DIR:?Submit from the project root}}"
exec "${PRIORFUSE_PYTHON:-python}" -u scripts/train.py "$@"

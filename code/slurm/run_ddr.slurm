#!/bin/bash
#SBATCH --job-name=ddr_nsxai_v2
#SBATCH --partition=gpu06
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=slurm_ddr_%j.log
cd "${PROJECT_DIR:-$PWD}"
export JUPYTER_PATH=$PWD/.venv/share/jupyter
export PYDEVD_DISABLE_FILE_VALIDATION=1
nvidia-smi
.venv/bin/python -m jupyter nbconvert --to notebook --execute DDR_run.ipynb \
  --output DDR_run_executed_v2.ipynb --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=ddr-venv

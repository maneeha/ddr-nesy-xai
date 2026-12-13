#!/bin/bash
#SBATCH --job-name=ddr_vlm
#SBATCH --partition=gpu06
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=20:00:00
#SBATCH --output=slurm_vlm_%j.log
# Runs both VLMs (Qwen3-VL-8B, InternVL3.5-8B) then builds all paper tables/figures.
# Resumable: re-submitting continues from results/vlm/<model>/predictions.jsonl.
cd "${PROJECT_DIR:-$PWD}"
export PYDEVD_DISABLE_FILE_VALIDATION=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
nvidia-smi --query-gpu=name,memory.total --format=csv
.venv/bin/python -m jupyter nbconvert --to notebook --execute DDR_VLM_Evaluation.ipynb \
  --output DDR_VLM_Evaluation_executed.ipynb --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=qwen3vl_env
